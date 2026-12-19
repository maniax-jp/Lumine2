"""One managed loopback llama-server per control plane."""
import atexit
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
from .presets import VLMSettings

ROOT = Path.home() / ".local/share/lumine2"
WSL = "/usr/lib/wsl/lib"
MUSE = "Muse-Glimmer-1.5-30B"
MIB = 1 << 20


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
    if os.name == "nt":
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
        shutil.which("llama-server"), r"E:\Lumine2\llama\llama-server.exe"]
    for name in candidates:
        if name:
            path = Path(name).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                return path.resolve()
    raise FileNotFoundError(f"Missing executable llama-server: {override or 'set NEXTGEN_LLAMA_SERVER_BIN'}")


@dataclass(frozen=True)
class Artifacts:
    model: Path
    mmproj: Path
    dflash: Path | None = None
    size_mib: int = 0


def discover(preset):
    root = Path(config.get_str("NEXTGEN_MODELS_DIR") or ROOT / "models").expanduser()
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
    size = main.stat().st_size + vision.stat().st_size
    split = re.search(r"00001-of-(\d{5})\.gguf$", main.name)
    if split:
        for i in range(2, int(split[1]) + 1):
            shard = main.with_name(main.name.replace("00001-of-", f"{i:05}-of-"))
            size += shard.stat().st_size
    return Artifacts(main, vision, draft, (size + MIB - 1) // MIB)


def build_llama_server_command(binary, files, settings, hw):
    reserve = settings.game_vram_reserve_mib
    budget = max(2048, hw.vram_free_mib - reserve)
    args = [str(binary), "--host", "127.0.0.1", "--port", str(config.get_int("NEXTGEN_LOCAL_PORT")),
            "--model", str(files.model), "--mmproj", str(files.mmproj), "-c", str(settings.ctx_len),
            "-np", "1", "-fa", "on", "--reasoning-format", "deepseek",
            "--reasoning-budget", str(config.get_int("NEXTGEN_REASONING_BUDGET")),
            "--fit", "on", "--fit-target", str(max(1024, reserve)), "--temp", "1.0", "--top-p", "0.95"]
    spec = "none"
    if settings.preset == "qwen4":
        args += ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
                 "--moe-cache-fit", "--top-k", "20", "--min-p", "0.0"]
        hybrid = budget < 16384
        if hybrid:
            # b13501's generic fit cannot override -ot. Cap GPU layers even
            # when the MoE cache fitter declines to allocate a cache.
            args += ["-ngl", str(max(0, (budget - 1536) // 512))]
        else:
            spec = "draft-mtp"
            if budget < 22528:
                args += ["-ngl", str((budget - 2048) // 512), "--no-mmproj-offload"]
            args += ["--spec-type", spec, "--spec-draft-n-max", "2"]
    else:
        args += ["--image-max-tokens", "2048", "-ngl", "auto", "--top-k", "64"]
        hybrid = budget < 16800
        if budget >= 18500 and files.dflash and files.dflash.is_file():
            spec = "draft-dflash"
            # b13501 fitting excludes the DFlash model. Leave room for its weights.
            if budget < 20500:
                args += ["--no-mmproj-offload"]
            args += ["--model-draft", str(files.dflash), "--spec-type", spec,
                     "--spec-draft-n-max", "15", "-ngld", "999"]
    strategy = "gpu_resident_speculative" if spec != "none" else "gpu_resident"
    if hybrid:
        strategy = "hybrid_vram_sysram_offload"
        args += ["--no-mmproj-offload", "-b", "256", "-ub", "128"]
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


class LocalLlamaRuntimeManager:
    def __init__(self, settings=None, timeout=180):
        self.timeout = timeout
        self.settings = settings or VLMSettings(config.get_str("NEXTGEN_PRESET"))
        self._status = _status(self.settings)
        self._lock = threading.RLock()
        self._child = None
        self._log = None
        self._epoch = 0
        if self._external(self.settings):
            self._status.update(state="external")
        atexit.register(self.stop)

    @property
    def epoch(self):
        return self._epoch

    def status_snapshot(self):
        # Readers never wait on process startup or termination.
        status = self._status.copy()
        child = self._child
        if child and status["state"] == "ready" and child.poll() is not None:
            status.update(state="error", pid=None, last_error=self._exit_error(child))
        return status

    def _exit_error(self, child):
        tail = ""
        try:
            with self._log.open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 2048))
                tail = log.read().decode(errors="replace")
        except OSError:
            pass
        return f"llama-server exited ({child.returncode}): {tail}"

    def stop(self):
        with self._lock:
            self._epoch += 1
            child = self._child
            if child and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            self._child = None
            self._status = _status(self.settings)

    def configure(self, settings, disable=False):
        with self._lock:
            old = self.settings
            self.settings = settings
            if disable or any(getattr(old, k) != getattr(settings, k) for k in
                              ("preset", "runtime", "api_url", "game_vram_reserve_mib", "ctx_len")):
                self.stop()
            if self._external(settings):
                self._status.update(state="external", active_mode="external")

    @staticmethod
    def _url():
        return f"http://127.0.0.1:{config.get_int('NEXTGEN_LOCAL_PORT')}/v1/chat/completions"

    def _external(self, s):
        return (s.runtime == "external" or s.preset == "generic_vlm" or
                (s.runtime == "auto" and s.api_url not in
                 (config.BY_NAME["NEXTGEN_API_URL"].default, self._url())))

    def start_or_ensure(self, preset, game_vram_reserve_mib, ctx_len):
        settings = replace(self.settings, preset=preset, game_vram_reserve_mib=game_vram_reserve_mib,
                           ctx_len=ctx_len)
        self.configure(settings)
        return self.ensure_ready(settings)

    def ensure_ready(self, settings, epoch=None):
        with self._lock:
            if settings != self.settings or (epoch is not None and epoch != self._epoch):
                raise OSError("Runtime settings changed")
            if self._external(settings):
                self._status.update(state="external")
                return settings
            if self._child and self._child.poll() is not None:
                self.stop()
            if not self._child:
                self._status = dict(_status(settings), state="starting", active_mode="local_llamacpp")
                try:
                    try:
                        binary, files = find_binary(), discover(settings.preset)
                    except FileNotFoundError:
                        if settings.runtime != "auto":
                            raise
                        self._status = dict(_status(settings), state="external")
                        return settings
                    self._spawn(binary, files, settings)
                except OSError as exc:
                    self._status.update(state="error", last_error=str(exc))
                    raise
            child = self._child
            url = self._url()
            ready = self._status["state"] == "ready"
        if not ready:
            self._wait_ready(child, url)
        return replace(settings, api_url=url, api_key=None, managed=True)

    def _spawn(self, binary, files, settings):
        hw = probe_hardware()
        args, plan = build_llama_server_command(binary, files, settings, hw)
        port = config.get_int("NEXTGEN_LOCAL_PORT")
        with socket.socket() as check:
            if os.name != "nt":
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", port))
        env = os.environ.copy()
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
                args[args.index("--fit-target") + 1] = str(max(1024, target))
        group = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt"
                 else dict(start_new_session=True))
        self._log = Path(tempfile.gettempdir()) / f"llama_server_{port}.log"
        self._launch(args, env, group)
        self._status.update(listen_url=self._url(), model_file=files.model.name,
                            mmproj_file=files.mmproj.name, vram_total_mib=hw.vram_total_mib,
                            vram_free_before_mib=hw.vram_free_mib, sysram_total_mib=hw.sysram_total_mib,
                            sysram_avail_mib=hw.sysram_avail_mib, **plan)

    def _launch(self, args, env, group):
        with self._log.open("wb") as log:
            self._child = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, **group)
        self._status.update(pid=self._child.pid)
        self._launch_params = args, env, group

    def _wait_ready(self, child, url):
        deadline = time.monotonic() + self.timeout
        health = url.split("/v1/")[0] + "/health"
        adjusted = False
        while True:
            with self._lock:
                if child is not self._child:
                    raise OSError("Runtime stopped during startup")
                if child.poll() is not None:
                    error = self._exit_error(child)
                elif time.monotonic() >= deadline:
                    error = f"Timed out waiting for {health}"
                else:
                    error = None
                if error:
                    self.stop()
                    self._status.update(state="error", active_mode="local_llamacpp", last_error=error)
                    raise OSError(error)
            try:
                with request.urlopen(health, timeout=1) as response:
                    ready = response.status == 200 and json.load(response).get("status") == "ok"
            except (OSError, HTTPException, ValueError, AttributeError):
                ready = False
            if not ready:
                time.sleep(.25)
                continue
            free = probe_hardware().vram_free_mib
            with self._lock:
                if child is not self._child or child.poll() is not None:
                    continue
                reserve = self.settings.game_vram_reserve_mib
                # WSL CUDA free memory can exceed nvidia-smi's figure. Refit once
                # using the measured deficit and room for the first image.
                if not adjusted and 0 < free < reserve < self._status["vram_free_before_mib"]:
                    adjusted = True
                    status = self._status
                    args, env, group = self._launch_params
                    args = args.copy()
                    index = args.index("--fit-target") + 1
                    args[index] = str(int(args[index]) + reserve - free + 512)
                    self.stop()
                    self._status = dict(status, pid=None)
                    try:
                        self._launch(args, env, group)
                    except OSError as exc:
                        self._status.update(state="error", last_error=str(exc))
                        raise
                    child = self._child
                    continue
                self._status.update(state="ready")
                return
