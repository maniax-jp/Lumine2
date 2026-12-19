"""One managed loopback llama-server per control plane."""
import atexit
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import logging
import math
from urllib.parse import urlsplit
import ctypes
from dataclasses import dataclass, replace
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib import request

from sash import config
from .presets import VLMSettings, _NoRedirect

ROOT = Path.home() / ".local/share/lumine2"
WSL = "/usr/lib/wsl/lib"
MUSE = "Muse-Glimmer-1.5-30B"
MIB = 1 << 20
_WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class Hardware:
    vram_total_mib: int
    vram_free_mib: int
    sysram_total_mib: int
    sysram_avail_mib: int


def _gpu():
    try:
        env = dict(os.environ, PATH=os.pathsep.join([*os.get_exec_path(), WSL]))
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            env=env, text=True, timeout=4, stderr=subprocess.DEVNULL)
        total, free = map(int, out.splitlines()[0].split(","))
        return total, free
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        torch = sys.modules.get("torch")
        if torch:
            try:
                free, total = torch.cuda.mem_get_info()
                return total // MIB, free // MIB
            except (RuntimeError, AssertionError, AttributeError, ValueError, TypeError, OSError):
                pass
        return 0, 0


def _ram():
    if _WINDOWS:
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("avail", ctypes.c_uint64),
                        ("rest", ctypes.c_uint64 * 5)]
        info = Memory()
        info.length = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            return info.total // MIB, info.avail // MIB
    else:
        try:
            values = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+)", Path("/proc/meminfo").read_text(), re.M))
            return int(values["MemTotal"]) // 1024, int(values["MemAvailable"]) // 1024
        except (OSError, KeyError):
            pass
    return 0, 0


def probe_hardware():
    return Hardware(*_gpu(), *_ram())


def find_binary():
    override = config.get_str("NEXTGEN_LLAMA_SERVER_BIN")
    base = ROOT / "llama-b13501"
    candidates = [override] if override else [
        base / "llama-b13501/llama-server", base / "llama-server",
        shutil.which("llama-server")]
    for name in candidates:
        if name:
            path = Path(name).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                return path.resolve()
    raise FileNotFoundError(2, "Missing executable", override or "llama-server")


@dataclass(frozen=True)
class Artifacts:
    model: Path
    mmproj: Path
    dflash: Path | None = None
    size_mib: int = 0
    layers: int = 0
    stamps: tuple = ()


def _stamp(path):
    stat = path.stat()
    return path, stat.st_size, stat.st_mtime_ns


def discover(preset):
    root = Path(config.get_str("NEXTGEN_MODELS_DIR") or ROOT / "models").expanduser()
    files = _discover(root, preset)
    try:
        if all(_stamp(stamp[0]) == stamp for stamp in files.stamps):
            return files
    except FileNotFoundError:
        pass
    _discover.cache_clear()
    return _discover(root, preset)


@lru_cache(maxsize=8)
def _discover(root, preset):
    qwen = preset == "qwen4"
    folder = root / (("Qwen4-35B-A3B" if qwen else MUSE) + "-GGUF")
    files = sorted(p for p in folder.rglob("*.gguf") if p.is_file())

    def pick(*patterns):
        return next((p for pattern in patterns for p in files if p.match(pattern)), None)

    if qwen:
        main = pick("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                    "UD-Q4_K_XL/*-00001-of-00002.gguf")
        vision = pick("mmproj-F16.gguf", "mmproj-BF16.gguf", "*mmproj*.gguf")
        draft = None
    else:
        main = pick(f"{MUSE}-INT4-Q4_K.gguf", f"{MUSE}-UD-Q4_K_XL.gguf")
        vision = pick(f"mmproj-{MUSE}-INT4.gguf", "*mmproj*.gguf")
        draft = pick(f"dflash-{MUSE}-INT4-Q4_K.gguf", "*dflash*.gguf")
    main = main or next((p for p in files if not re.search(
        r"mmproj|dflash|mtp|-(?!00001)\d{5}-of-", str(p.relative_to(folder)), re.I)), None)
    if not main or not vision:
        raise FileNotFoundError(f"Missing {'model' if not main else 'mmproj'} GGUF in {folder}")
    weights = [main, vision]
    split = re.search(r"00001-of-(\d{5})\.gguf$", main.name)
    if split:
        for i in range(2, int(split[1]) + 1):
            shard = main.with_name(main.name.replace("00001-of-", f"{i:05}-of-"))
            weights.append(shard)
    stamps = tuple(map(_stamp, weights))
    size = sum(item[1] for item in stamps)
    layers = 0
    if qwen:
        # GGUF stores architecture.block_count as a little-endian UINT32.
        with main.open("rb") as stream:
            match = re.search(rb"\.block_count\x04\x00\x00\x00(.{4})", stream.read(1 << 20), re.S)
        if match:
            layers = int.from_bytes(match[1], "little")
    return Artifacts(main, vision, draft, math.ceil(size / MIB), layers, stamps)


class GPUProbeError(OSError):
    pass


class InsufficientVRAMError(OSError):
    pass


def build_llama_server_command(binary, files, settings, hw):
    reserve = settings.game_vram_reserve_mib
    ctx = min(settings.ctx_len, 131072)
    if not hw.vram_total_mib:
        raise GPUProbeError("GPU memory probe failed")
    budget = hw.vram_free_mib - reserve - max(256, math.ceil(ctx * .05))
    if budget < 2048:
        raise InsufficientVRAMError("Less than 2048 MiB VRAM available after game reserve and context buffers")
    tb = max(4, min(os.cpu_count() or 8, 16))
    t = max(4, tb // 2)
    args = [str(binary), "--host", "127.0.0.1", "--port", str(config.get_int("NEXTGEN_LOCAL_PORT")),
            "-t", str(t), "-tb", str(tb),
            "--model", str(files.model), "--mmproj", str(files.mmproj), "-c", str(ctx),
            "-np", "1", "-fa", "on", "--reasoning-format", "deepseek",
            "--reasoning-budget", str(config.get_int("NEXTGEN_REASONING_BUDGET")),
            "--fit", "on", "--fit-target", str(max(1024, reserve)), "--temp", "1.0", "--top-p", "0.95"]
    spec = "none"
    if settings.preset == "qwen4":
        args += ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
                 "--moe-cache-fit", "--top-k", "20", "--min-p", "0.0"]
        hybrid = budget < max(22528, files.size_mib)
        if hybrid:
            # Include all shards. Leave slack for non-repeating tensors.
            cap = files.layers * (budget - 1536) // max(1, files.size_mib)
            args += ["-ngl", str(min(files.layers, cap)), "--image-max-tokens", "512"]
        if budget >= 16384:
            spec = "draft-mtp"
            args += ["--spec-type", spec, "--spec-draft-n-max", "2"]
    else:
        hybrid = budget < max(16800, files.size_mib)
        if budget >= 18500 and files.dflash and files.dflash.is_file():
            draft = math.ceil(files.dflash.stat().st_size / MIB)
            if budget - draft < 2048:
                raise InsufficientVRAMError("Insufficient VRAM for DFlash")
            spec = "draft-dflash"
            index = args.index("--fit-target") + 1
            args[index] = str(int(args[index]) + draft)
            budget -= draft
            hybrid = budget < max(20500, files.size_mib)
            args += ["--model-draft", str(files.dflash), "--spec-type", spec,
                     "--spec-draft-n-max", "15", "-ngld", "999"]
        args += ["--image-max-tokens", "512" if hybrid else "1024", "-ngl", "auto", "--top-k", "64"]
    strategy = "gpu_resident_speculative" if spec != "none" else "gpu_resident"
    if hybrid:
        strategy = "hybrid_vram_sysram_offload"
        args += ["--no-mmproj-offload", "-b", "512", "-ub", "256"]
    if hybrid or settings.preset == "qwen4":
        # Lower bound for host-resident weights. llama.cpp chooses the actual layer split.
        required = max(8192, files.size_mib - budget)
        if min(hw.sysram_avail_mib, config.get_int("NEXTGEN_MAX_SYSRAM_MIB")) < required:
            raise OSError(f"Hybrid offload requires at least {required} MiB available system RAM and budget")
    return args, dict(vram_budget_mib=budget, speculative=spec, fit_strategy=strategy)


def _wsl_fit_target(binary, env, hw, budget):
    # Under WSL a new CUDA context can report almost the entire card free
    # even while SASH is resident. Translate the physical budget into the
    # child process's units before it allocates weights.
    if not hw.vram_total_mib or not Path(WSL).is_dir():
        return None
    try:
        devices = subprocess.check_output([str(binary), "--list-devices"], env=env,
                                          stderr=subprocess.STDOUT, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"CUDA0:.*?, (\d+) MiB free", devices)
    if match and int(match[1]) > hw.vram_free_mib + 512:
        return int(match[1]) - budget + 512
    return None


def _status(s):
    return dict(mode=s.runtime, active_mode="external", state="stopped", preset=s.preset,
                pid=None, listen_url=None, model_file=None, mmproj_file=None, speculative="none",
                ctx_len=s.ctx_len, vram_total_mib=0, vram_free_before_mib=0,
                game_vram_reserve_mib=s.game_vram_reserve_mib, vram_budget_mib=0,
                sysram_total_mib=0, sysram_avail_mib=0, fit_strategy="external", last_error=None)


_LOG = logging.getLogger(__name__)
# PDEATHSIG follows the creating thread, which must outlive short-lived warmup jobs.
_LAUNCHER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama-launch")
if sys.platform.startswith("linux"):
    _prctl = ctypes.CDLL(None).prctl


def _parent_death_signal(parent):
    if _prctl(1, 15, 0, 0, 0) or os.getppid() != parent:
        os._exit(1)


def _healthy(url, managed=False):
    try:
        parsed = urlsplit(url)
        health = parsed._replace(path="/health", query="", fragment="").geturl()
        handlers = [request.ProxyHandler({})] if managed or parsed.hostname in {"localhost", "127.0.0.1", "::1"} else []
        opener = request.build_opener(_NoRedirect, *handlers)
        with opener.open(health, timeout=1) as response:
            return response.status == 200 and (not managed or json.load(response).get("status") == "ok")
    except (OSError, HTTPException, ValueError, AttributeError):
        return False


def _public_error(exc):
    name = getattr(exc, "filename", None)
    return type(exc).__name__ + (": " + re.split(r"[\\/]", str(name))[-1] if name else "")


def _reap_windows(pidfile, binary, port):
    import psutil

    if not pidfile.exists():
        return
    try:
        pid, created, owner, started = json.loads(pidfile.read_text())
        try:
            if psutil.Process(owner).create_time() == started:
                return
        except psutil.NoSuchProcess:
            pass
        child = psutil.Process(pid)
        if child.create_time() != created or Path(child.exe()) != binary:
            return
        args = child.cmdline()
        if (args[1:5] == ["--host", "127.0.0.1", "--port", str(port)] and
                any(c.status == psutil.CONN_LISTEN and c.laddr.port == port for c in child.net_connections())):
            child.terminate()
            child.wait(timeout=10)
    except (ValueError, TypeError, psutil.NoSuchProcess):
        pass
    except psutil.Error as exc:
        raise OSError("Cannot verify previous llama-server") from exc


class LocalLlamaRuntimeManager:
    def __init__(self, settings=None, timeout=180):
        self.timeout = timeout
        self.settings = settings or VLMSettings(config.get_str("NEXTGEN_PRESET"))
        self._status = _status(self.settings)
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._child = self._pidfile = None
        self._epoch = 0
        self.closed = False
        self.retry_after = self._failures = 0
        self._warming = False
        if self._external(self.settings):
            self._status.update(state="external")
        atexit.register(self.stop)

    @property
    def epoch(self):
        return self._epoch

    def status_snapshot(self):
        status = self._status.copy()
        child = self._child
        if child and status["state"] == "ready" and child.poll() is not None:
            status.update(state="error", pid=None, last_error="ChildProcessError")
        return status

    def _terminate(self):
        child = self._child
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if child and self._pidfile:
            try:
                self._pidfile.unlink(missing_ok=True)
            except OSError:
                _LOG.exception("Could not remove llama-server pidfile")
        self._child = None

    def _reset(self):
        self._epoch += 1
        self._terminate()
        self.retry_after = self._failures = 0
        self._status = _status(self.settings)
        self._changed.notify_all()

    def stop(self):
        with self._lock:
            self.closed = True
            self._reset()

    def configure(self, settings, disable=False):
        with self._lock:
            old = self.settings
            self.settings = settings
            if disable or any(getattr(old, k) != getattr(settings, k) for k in
                              ("preset", "runtime", "api_url", "game_vram_reserve_mib", "ctx_len")):
                self._reset()
            if self._external(settings):
                self._status.update(state="external", active_mode="external")

    @staticmethod
    def _url():
        return f"http://127.0.0.1:{config.get_int('NEXTGEN_LOCAL_PORT')}/v1/chat/completions"

    def _external(self, s):
        return s.runtime == "external" or s.preset == "generic_vlm"

    def start_or_ensure(self, preset, game_vram_reserve_mib, ctx_len):
        settings = replace(self.settings, preset=preset, game_vram_reserve_mib=game_vram_reserve_mib,
                           ctx_len=ctx_len)
        self.configure(settings)
        return self.ensure_ready(settings)

    def _managed(self, settings):
        return replace(settings, api_url=self._url(), api_key=None, managed=True)

    def direct_settings(self, settings):
        # Never queue a game turn behind startup, refitting or process teardown.
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if self.closed or settings != self.settings:
                return None
            state = self._status["state"]
            if state == "external":
                return settings
            if state == "ready" and self._child.poll() is None:
                return self._managed(settings)
            if state != "starting" and not self._warming and time.monotonic() >= self.retry_after:
                self._warming = True
                threading.Thread(target=self._warm, args=(settings, self._epoch), daemon=True).start()
            return None
        finally:
            self._lock.release()

    def _warm(self, settings, epoch):
        try:
            self.ensure_ready(settings, epoch)
        except OSError:
            pass
        finally:
            with self._lock:
                self._warming = False

    def _failed(self, exc):
        _LOG.warning("llama-server startup failed: %s", exc)
        self._terminate()
        self.retry_after = time.monotonic() + min(60, 2 ** min(self._failures, 6))
        self._failures += 1
        self._status.update(state="error", pid=None, last_error=_public_error(exc))
        self._changed.notify_all()

    def ensure_ready(self, settings, epoch=None):
        with self._changed:
            if epoch is None:
                epoch = self._epoch
            while self._status["state"] == "starting" and epoch == self._epoch:
                self._changed.wait()
            if self.closed or settings != self.settings or epoch != self._epoch:
                raise OSError("Runtime stopped or settings changed")
            if self._status["state"] == "external":
                return settings
            if time.monotonic() < self.retry_after:
                raise OSError(self._status["last_error"])
            if self._child:
                if self._child.poll() is None:
                    return self._managed(settings)
                self._failed(ChildProcessError("llama-server exited"))
                raise ChildProcessError("llama-server exited")
            self._status = dict(_status(settings), state="starting", active_mode="local_llamacpp")
            try:
                if _WINDOWS:
                    port = config.get_int("NEXTGEN_LOCAL_PORT")
                    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "lumine2"
                    cache.mkdir(parents=True, exist_ok=True)
                    self._pidfile = cache / f"llama-server-{port}.pid"
                    if self._pidfile.exists():
                        try:
                            _reap_windows(self._pidfile, find_binary(), port)
                        except FileNotFoundError:
                            pass
                if settings.runtime == "auto" and _healthy(settings.api_url):
                    self._status = dict(_status(settings), state="external")
                    self._changed.notify_all()
                    return settings
                try:
                    files, binary = discover(settings.preset), find_binary()
                except FileNotFoundError as exc:
                    if settings.runtime != "auto":
                        raise
                    self._status = dict(_status(settings), state="external", last_error=_public_error(exc))
                    self._changed.notify_all()
                    return settings
                self._spawn(binary, files, settings)
            except Exception as exc:
                self._failed(exc)
                raise
        try:
            self._wait_ready(epoch)
        except Exception as exc:
            with self._lock:
                if epoch == self._epoch:
                    self._failed(exc)
            raise
        return self._managed(settings)

    def _spawn(self, binary, files, settings):
        hw = probe_hardware()
        args, plan = build_llama_server_command(binary, files, settings, hw)
        port = config.get_int("NEXTGEN_LOCAL_PORT")
        with socket.socket() as check:
            if not _WINDOWS:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", port))
        env = os.environ.copy()
        env.pop("NEXTGEN_API_KEY", None)
        if sys.platform.startswith("linux"):
            # The release ships libcudart separately. An older system library
            # can silently disable the CUDA backend.
            bundles = sorted(binary.parent.parent.glob("cudart-llama-*-bin-ubuntu-cuda-*-x64"))
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [
                str(binary.parent), WSL, *map(str, bundles),
                env.get("LD_LIBRARY_PATH")]))
        if plan["fit_strategy"] == "hybrid_vram_sysram_offload":
            target = _wsl_fit_target(binary, env, hw, plan["vram_budget_mib"])
            if target:
                index = args.index("--fit-target") + 1
                args[index] = str(max(int(args[index]), target))
        group = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if _WINDOWS
                 else dict(start_new_session=True))
        if not _WINDOWS and sys.platform.startswith("linux"):
            parent = os.getpid()
            group["preexec_fn"] = lambda: _parent_death_signal(parent)
        self._launch(args, env, group)
        self._status.update(listen_url=self._url(), model_file=files.model.name,
                            mmproj_file=files.mmproj.name, vram_total_mib=hw.vram_total_mib,
                            vram_free_before_mib=hw.vram_free_mib, sysram_total_mib=hw.sysram_total_mib,
                            sysram_avail_mib=hw.sysram_avail_mib, **plan)

    def _launch(self, args, env, group):
        with tempfile.NamedTemporaryFile(prefix="llama-server-", suffix=".log", delete=False) as log:
            self._log = Path(log.name)
            self._child = _LAUNCHER.submit(subprocess.Popen, args, stdout=log, stderr=subprocess.STDOUT,
                                           env=env, **group).result()
        if self._pidfile:
            import psutil
            try:
                child = psutil.Process(self._child.pid)
                owner = psutil.Process()
                self._pidfile.write_text(json.dumps([child.pid, child.create_time(), owner.pid, owner.create_time()]))
            except psutil.Error as exc:
                raise OSError("Could not record llama-server process") from exc
        self._status.update(pid=self._child.pid)
        self._launch_params = args, env, group
        self._deadline = time.monotonic() + self.timeout

    def _wait_ready(self, epoch):
        # Only the startup owner probes and refits. Other callers wait on _changed.
        refits = 0
        while True:
            with self._lock:
                if epoch != self._epoch:
                    raise OSError("Runtime stopped during startup")
                child = self._child
                if child.poll() is not None:
                    raise ChildProcessError(f"llama-server exited ({child.returncode}), see {self._log}")
                if time.monotonic() >= self._deadline:
                    raise TimeoutError("Timed out waiting for llama-server")
            if not _healthy(self._url(), managed=True):
                time.sleep(.25)
                continue
            free = probe_hardware().vram_free_mib
            with self._lock:
                if epoch != self._epoch or child.poll() is not None:
                    continue
                reserve = self.settings.game_vram_reserve_mib
                if 0 < free < reserve:
                    if refits >= 2:
                        raise InsufficientVRAMError(
                            f"Only {free} MiB VRAM free after {refits} refits, game reserve is {reserve} MiB"
                        )
                    refits += 1
                    args, env, group = self._launch_params
                    args = args.copy()
                    index = args.index("--fit-target") + 1
                    args[index] = str(int(args[index]) + reserve - free + 512)
                    self._terminate()
                    self._launch(args, env, group)
                    continue
                self.retry_after = self._failures = 0
                self._status.update(state="ready")
                self._changed.notify_all()
                return
