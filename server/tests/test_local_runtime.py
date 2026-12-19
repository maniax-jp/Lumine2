import io
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import threading
import sys
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from sash import config
from sash.nextgen import local_runtime as rt, presets
from sash.nextgen.direct_engine import DirectEngine, IDLE
from sash.control import ControlPlane
from sash.nextgen.planner import AsyncNextGenPlanner
from tests.test_control_plane import direct_server

MUSE = "muse_glimmer_1_5"


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, NEXTGEN_MODELS_DIR=str(self.root),
                                     NEXTGEN_RUNTIME="auto", NEXTGEN_LOCAL_PORT="18089"))
        self.q = self.root / "Qwen4-35B-A3B-GGUF"
        self.m = self.root / (rt.MUSE + "-GGUF")
        (self.q / "UD-IQ4_XS").mkdir(parents=True)
        self.m.mkdir()
        for i in (1, 2):
            self.shard = self.q / "UD-IQ4_XS" / f"Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
            self.shard.write_bytes(b"qwen.block_count\x04\0\0\0\x29\0\0\0")
        for name in ("mmproj-F16", "mmproj-BF16", "mtp", "other"):
            (self.q / (name + ".gguf")).touch()
        for prefix in ("", "dflash-", "mmproj-"):
            (self.m / f"{prefix}{rt.MUSE}-INT4-Q4_K.gguf").touch()
        self.s = presets.VLMSettings("qwen4", api_key="secret")
        self.hw = rt.Hardware(32607, 30720, 65536, 49000)

    def command(self, preset, budget):
        files = rt.discover(preset)
        if preset == "qwen4":
            files = replace(files, size_mib=20000)
        return rt.build_llama_server_command("bin", files, replace(self.s, preset=preset),
                                             replace(self.hw, vram_free_mib=budget + 10240 + 820))

    def test_wsl_budget(self):
        with patch.object(Path, "is_dir", return_value=True), patch.object(
                subprocess, "check_output", return_value="CUDA0: RTX 5090 (32579 MiB, 30927 MiB free)"):
            hw = replace(self.hw, vram_free_mib=14650)
            self.assertEqual(rt._wsl_fit_target("bin", {}, hw, 4410), 30927 - 4410 + 512)
            self.assertIsNone(rt._wsl_fit_target("bin", {}, self.hw, 20480))
        with patch.object(subprocess, "check_output", return_value="32607, 14650\n"), patch.object(
                rt, "_ram", return_value=(51200, 48900)):
            self.assertEqual(rt.probe_hardware(), rt.Hardware(32607, 14650, 51200, 48900))

    def test_cpu_threads(self):
        for count, t, tb in ((None, 4, 8), (2, 4, 4), (12, 6, 12), (16, 8, 16), (32, 8, 16)):
            with self.subTest(count=count), patch.object(os, "cpu_count", return_value=count):
                args, _ = self.command(MUSE, 4608)
                self.assertEqual(args[args.index("-t") + 1], str(t))
                self.assertEqual(args[args.index("-tb") + 1], str(tb))

    def test_plans(self):
        for preset, spec, k, n in (("qwen4", "draft-mtp", "20", "2"), (MUSE, "draft-dflash", "64", "15")):
            args, plan = self.command(preset, 22528)
            self.assertEqual(plan, dict(vram_budget_mib=22528, fit_strategy="gpu_resident_speculative",
                                        speculative=spec))
            flags = {"--spec-type": spec, "--spec-draft-n-max": n, "--top-k": k, "--fit-target": "10240",
                     "-fa": "on", "-np": "1", "-c": "16384", "--reasoning-budget": "512"}
            if preset == MUSE:
                self.assertNotIn("-ot", args)
                flags.update({"-ngld": "999", "--image-max-tokens": "1024", "-ngl": "auto"})
            else:
                self.assertNotIn("--image-max-tokens", args)
                self.assertIn("--moe-cache-fit", args)
                flags.update({"-ot": "per_layer_token_embd=CPU", "--load-mode": "mmap", "--lazy-mode": "on"})
            for flag, value in flags.items():
                self.assertEqual(args[args.index(flag) + 1], value)
            args, plan = self.command(preset, 4608)
            self.assertEqual(plan["fit_strategy"], "hybrid_vram_sysram_offload")
            self.assertIn("--no-mmproj-offload", args)
            if preset == MUSE:
                self.assertNotIn("-ot", args)
            else:
                self.assertEqual(args[args.index("-ot") + 1], "per_layer_token_embd=CPU")
            for flag, value in (("--image-max-tokens", "512"), ("-b", "512"), ("-ub", "256")):
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertEqual(args[args.index("-ngl") + 1], "6" if preset == "qwen4" else "auto")
            self.assertEqual(plan["speculative"], "none")
            self.assertFalse({"--spec-type", "--model-draft", "-ngld"}.intersection(args))
        self.assertEqual(self.command(MUSE, 16800)[1]["fit_strategy"], "gpu_resident")
        self.assertEqual(self.command("qwen4", 16384)[1]["speculative"], "draft-mtp")
        rt.discover(MUSE).dflash.unlink()
        self.assertEqual(self.command(MUSE, 20480)[1]["speculative"], "none")
        self.hw = replace(self.hw, sysram_avail_mib=8191)
        with self.assertRaisesRegex(OSError, "8192"):
            self.command(MUSE, 4500)

    def test_missing_shard_and_resolution(self):
        files = rt.discover("qwen4")
        self.assertIn("00001-of-00002", files.model.name)
        self.assertEqual(files.mmproj.name, "mmproj-F16.gguf")
        self.shard.unlink()
        manager = rt.LocalLlamaRuntimeManager(self.s)
        self.enterContext(patch.object(rt, "_healthy", return_value=False))
        with patch.object(rt, "find_binary", return_value=Path("bin")):
            self.assertIs(manager.ensure_ready(self.s), self.s)
            self.assertEqual(manager.status_snapshot()["state"], "external")
            self.assertEqual(manager.status_snapshot()["last_error"], "FileNotFoundError: " + self.shard.name)
            local = replace(self.s, runtime="local_llamacpp")
            manager.configure(local)
            with self.assertRaises(FileNotFoundError):
                manager.ensure_ready(local)
            status = manager.status_snapshot()
            self.assertEqual(status["state"], "error")
            self.assertIn(self.shard.name, status["last_error"])
        for settings in (replace(self.s, api_url="https://example.org"), replace(local, preset="generic_vlm"),
                         replace(self.s, runtime="external")):
            manager.configure(settings)
            self.assertIs(manager.ensure_ready(settings), settings)

    def fake_runtime(self):
        self.enterContext(patch.object(rt, "_WINDOWS", False))
        self.s = replace(self.s, runtime="local_llamacpp")
        manager = rt.LocalLlamaRuntimeManager(self.s)
        for name, value in (("find_binary", self.root / "bin"), ("probe_hardware", self.hw)):
            self.enterContext(patch.object(rt, name, return_value=value))
        self.enterContext(patch.object(rt.tempfile, "gettempdir", return_value=str(self.root)))
        self.enterContext(patch.object(rt.socket, "socket"))
        self.enterContext(patch.object(rt, "_wsl_fit_target", return_value=None))
        self.spawn = self.enterContext(patch.object(subprocess, "Popen"))
        self.health = self.enterContext(patch.object(rt, "_healthy", return_value=True))
        self.addCleanup(manager.stop)
        return manager

    def test_switch(self):
        manager = self.fake_runtime()
        events = []

        def spawn(*args, **kwargs):
            events.append("spawn")
            child = Mock(pid=42)
            child.poll.return_value = None
            child.terminate.side_effect = lambda: events.append("terminate")
            child.wait.side_effect = lambda **kw: events.append("wait")
            return child

        def health(*args, **kwargs):
            self.assertEqual(manager.status_snapshot()["state"], "starting")
            return True

        self.spawn.side_effect = spawn
        self.health.side_effect = health
        local = manager.ensure_ready(self.s)
        self.assertIsNone(local.api_key)
        self.assertIn("127.0.0.1:18089/", local.api_url)
        manager.ensure_ready(self.s)
        manager.start_or_ensure(MUSE, 10240, 16384)
        manager.start_or_ensure(MUSE, 8192, 8192)
        manager.configure(manager.settings, disable=True)
        self.assertEqual(events, ["spawn", "terminate", "wait"] * 3)
        self.assertEqual(manager.status_snapshot()["state"], "stopped")

    def test_early_exit(self):
        manager = self.fake_runtime()

        def exit_now(*args, stdout, **kwargs):
            stdout.write(b"failed loading projector")
            child = Mock(returncode=2)
            child.poll.return_value = 2
            return child

        self.spawn.side_effect = exit_now
        with self.assertRaises(ChildProcessError):
            manager.ensure_ready(self.s)
        self.assertEqual(manager.status_snapshot()["last_error"], "ChildProcessError")
        self.assertIn("failed loading projector", manager._log.read_text())

    def test_reasoning(self):
        for key in ("reasoning_content", "reasoning"):
            message = {key: 'look {"dx":0}', "content": '{"dx":42}'}
            with patch("urllib.request.build_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(json.dumps(
                    dict(choices=[dict(message=message)])).encode())
                reply = DirectEngine("qwen4").turn("", {}, "", False, False, 64)
                self.assertIn('<|thought_start|>look {"dx":0}<|thought_end|><|action_start|>42', reply)
        q = presets.build_payload("qwen4", "", [], managed=True, strength="medium")
        self.assertEqual(q["chat_template_kwargs"], dict(preserve_thinking=True, reasoning_effort="high"))
        m = presets.build_payload(MUSE, "", [], managed=True, strength="xhigh")
        self.assertEqual((m["top_k"], m["reasoning_effort"]), (64, "xhigh"))
        self.assertEqual(m["chat_template_kwargs"], dict(reasoning_effort="xhigh", reasoning_strength="xhigh"))

    def test_control(self):
        server = direct_server()
        remote = TestClient(server.app, client=("192.0.2.5", 1234))
        path = "/v1/control/planner"
        body = dict(runtime="external", ctx_len=8192, game_vram_reserve_mib=0)
        for key, value in dict(body, preset=MUSE, enabled=False).items():
            self.assertEqual(remote.post(path, json={key: value}).status_code, 403)
        with patch.dict(os.environ, CONTROL_API_KEY="key"):
            self.assertEqual(remote.post(path, json=body).status_code, 401)
            response = remote.post(path, json=body, headers={"Authorization": "Bearer key"})
            plan = response.json()["planner"]
            self.assertEqual({key: plan[key] for key in body}, body)
            self.assertEqual(plan["runtime_status"], remote.get("/health").json()["nextgen_runtime"])
            self.assertEqual(plan["runtime_status"]["state"], "external")
        client = TestClient(server.app)
        for invalid in (dict(runtime="bad"), dict(ctx_len=1048577), dict(game_vram_reserve_mib=True)):
            self.assertEqual(client.post(path, json=invalid).status_code, 400)

    def test_worker_warmup_and_disable(self):
        control = ControlPlane(enabled=True, interval=1)
        worker = AsyncNextGenPlanner(control)
        self.addCleanup(worker.pool.shutdown)
        self.addCleanup(worker.motion_pool.shutdown)
        started, release = threading.Event(), threading.Event()
        caller = threading.get_ident()

        def warming(*args):
            self.assertNotEqual(threading.get_ident(), caller)
            started.set()
            release.wait(3)
            raise OSError("cancelled")

        with patch.object(control.runtime, "ensure_ready", side_effect=warming):
            worker.observe(dict(content=[dict(type="image_url", image_url="frame")]), "")
            self.assertTrue(started.wait(1))
            self.assertTrue(control.snapshot()["planner"]["running"])
            release.set()
            worker.future.result(timeout=2)

    def test_fit_correction(self):
        manager = self.fake_runtime()
        child = self.spawn.return_value
        child.pid = 12
        child.poll.return_value = None
        with patch.object(rt.json, "load", return_value={"status": "ok"}), patch.object(
                rt, "probe_hardware", side_effect=[self.hw, replace(self.hw, vram_free_mib=9400), self.hw]):
            manager.ensure_ready(self.s)
        child.wait.assert_called_once_with(timeout=10)
        self.assertEqual(self.spawn.call_count, 2)
        args = self.spawn.call_args.args[0]
        self.assertGreater(int(args[args.index("--fit-target") + 1]), 10240)

    def test_timeout_kills_unresponsive_child(self):
        manager = self.fake_runtime()
        manager.timeout = 0
        child = self.spawn.return_value
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 10), 0]
        with self.assertRaisesRegex(OSError, "Timed out"):
            manager.ensure_ready(self.s)
        child.kill.assert_called_once()
        self.assertEqual(manager.status_snapshot()["state"], "error")

    def test_config(self):
        for key, value in (("LOCAL_PORT", 65536), ("REASONING_BUDGET", -2), ("CTX_LEN", 2047), ("CTX_LEN", 131073),
                           ("GAME_VRAM_RESERVE_MIB", 28673), ("MAX_SYSRAM_MIB", 4095)):
            with self.assertRaisesRegex(ValueError, key):
                config.validate({"NEXTGEN_" + key: str(value)})

    def test_context_and_reserve(self):
        files = rt.discover("qwen4")
        args, plan = rt.build_llama_server_command("bin", files, replace(self.s, ctx_len=999999), self.hw)
        self.assertEqual(args[args.index("-c") + 1], "131072")
        self.assertEqual(plan["vram_budget_mib"], 20480 - 6554)
        for total, free, error in [(0, 0, rt.GPUProbeError), (32768, 12287, rt.InsufficientVRAMError)]:
            manager = self.fake_runtime()
            with patch.object(rt, "probe_hardware", return_value=rt.Hardware(total, free, 65536, 50000)):
                with self.assertRaises(error):
                    manager.ensure_ready(self.s)
            self.assertEqual(manager.status_snapshot()["last_error"], error.__name__)
            self.spawn.assert_not_called()

    def test_fit_draft_and_host_costs(self):
        with rt.discover(MUSE).dflash.open("wb") as draft:
            draft.truncate(500 * rt.MIB + 1)
        args, plan = self.command(MUSE, 21000)
        self.assertEqual(args[args.index("--fit-target") + 1], str(10240 + 501))
        self.assertEqual(plan["vram_budget_mib"], 20499)
        self.assertEqual(args[args.index("--image-max-tokens") + 1], "512")
        self.assertNotIn("-ot", args)
        args, plan = self.command("qwen4", 18000)
        self.assertEqual(plan["fit_strategy"], "hybrid_vram_sysram_offload")
        self.assertIn("--no-mmproj-offload", args)
        self.assertEqual(int(args[args.index("-ngl") + 1]), (18000 - 1536) * 41 // 20000)
        self.hw = replace(self.hw, sysram_avail_mib=8000)
        with self.assertRaises(OSError):
            self.command("qwen4", 18000)

    def test_auto_and_discovery_cache(self):
        self.assertIs(rt.discover("qwen4"), rt.discover("qwen4"))
        for url in (self.s.api_url, "http://127.0.0.1:18089/v1/chat/completions"):
            settings = replace(self.s, api_url=url)
            manager = rt.LocalLlamaRuntimeManager(settings)
            with patch.object(rt, "_healthy", return_value=True) as health, patch.object(rt, "discover") as scan:
                self.assertIs(manager.ensure_ready(settings), settings)
                health.assert_called_once_with(url)
                scan.assert_not_called()
        with patch.object(rt.shutil, "which", return_value=None), patch.object(Path, "is_file", return_value=False) as check:
            with self.assertRaises(FileNotFoundError):
                rt.find_binary()
            self.assertEqual(check.call_count, 2)

    def test_managed_transport(self):
        for preset in ("qwen4", MUSE):
            for managed in (False, True):
                settings = replace(self.s, preset=preset, managed=managed, reasoning_strength="medium")
                with patch.object(rt.request, "build_opener") as opener:
                    opener.return_value.open.return_value = io.BytesIO(b'{"choices":[{"message":{"content":null}}]}')
                    self.assertEqual(settings.request("", [], 32), "")
                    req = opener.return_value.open.call_args.args[0]
                    payload = json.loads(req.data)
                    self.assertEqual(payload["max_tokens"], 1280 if managed else 32)
                    for key in ("reasoning_budget", "reasoning_effort", "chat_template_kwargs", "top_k"):
                        self.assertEqual(key in payload, managed)
                    self.assertEqual(bool(req.get_header("Authorization")), not managed)
                    if managed:
                        self.assertEqual(opener.call_args.args[1].proxies, {})
        with patch.object(rt.request, "build_opener") as opener:
            response = io.BytesIO(b'{"status":"ok"}')
            response.status = 200
            opener.return_value.open.return_value = response
            self.assertTrue(rt._healthy(self.s.api_url, managed=True))
            self.assertEqual(opener.call_args.args[1].proxies, {})
            self.assertEqual(opener.return_value.open.call_args.args[0], "http://127.0.0.1:8080/health")

    def test_shared_disable_gate_and_strength(self):
        server = direct_server()
        client = TestClient(server.app)
        path = "/v1/control/planner"
        manager = server._control.runtime
        with patch.object(manager, "_terminate") as terminate:
            client.post(path, json=dict(enabled=False, reasoning_strength="off")).raise_for_status()
            terminate.assert_not_called()
            client.post(path, json=dict(preset=MUSE)).raise_for_status()
            self.assertEqual(server._control.settings().reasoning_strength, "low")
            server._control.backend = "hybrid"
            client.post(path, json=dict(enabled=False)).raise_for_status()
            self.assertEqual(terminate.call_count, 2)
        manager._status.update(last_error=rt._public_error(FileNotFoundError(2, "secret", "/private/a.gguf")))
        for data in (client.get("/health").json()["nextgen_runtime"], client.get(path).json()["runtime_status"]):
            self.assertEqual(data["last_error"], "FileNotFoundError: a.gguf")

    def test_closed_and_backoff(self):
        manager = self.fake_runtime()
        engine = DirectEngine("qwen4", manager)
        self.spawn.side_effect = OSError("secret /private/file")
        with patch.object(rt.time, "monotonic", return_value=100) as clock:
            for i, delay in enumerate((1, 2, 4, 8, 16, 32, 60, 60)):
                with self.assertRaises(OSError):
                    manager.ensure_ready(self.s)
                self.assertEqual(manager.retry_after, clock.return_value + delay)
                with self.assertRaises(OSError):
                    manager.ensure_ready(self.s)
                self.assertEqual(engine.turn("", {}, "", False, False, 32, self.s), IDLE)
                self.assertEqual(self.spawn.call_count, i + 1)
                clock.return_value += delay
        self.assertEqual(manager.status_snapshot()["last_error"], "OSError")
        manager.stop()
        manager.configure(self.s)
        with self.assertRaises(OSError):
            manager.ensure_ready(self.s)
        self.assertIsNone(manager.direct_settings(self.s))
        self.assertEqual(self.spawn.call_count, 8)

    def test_single_warmup_and_refit(self):
        manager = self.fake_runtime()
        self.spawn.return_value.poll.return_value = None
        entered, release = threading.Event(), threading.Event()
        def health(*args, **kwargs):
            entered.set()
            release.wait(3)
            return True
        self.health.side_effect = health
        engine = DirectEngine("qwen4", manager)
        low = replace(self.hw, vram_free_mib=9000)
        with patch.object(rt, "probe_hardware", side_effect=[self.hw, low, self.hw]), ThreadPoolExecutor(2) as pool:
            self.assertEqual(engine.turn("", {}, "", False, False, 32, self.s), IDLE)
            self.assertTrue(entered.wait(2))
            original = manager._deadline
            waiters = [pool.submit(manager.ensure_ready, self.s) for _ in range(2)]
            self.assertEqual(engine.turn("", {}, "", False, False, 32, self.s), IDLE)
            release.set()
            self.assertTrue(all(f.result(timeout=3).managed for f in waiters))
            self.assertGreater(manager._deadline, original)
        self.assertEqual(self.spawn.call_count, 2)

    def muse_refit_runtime(self, final_free):
        self.s = replace(self.s, preset=MUSE)
        manager = self.fake_runtime()
        self.spawn.return_value.poll.return_value = None
        probes = [replace(self.hw, vram_free_mib=free) for free in (16000, 572, 9984, final_free)]
        self.enterContext(patch.object(rt, "probe_hardware", side_effect=probes))
        return manager

    def test_reserve_shortfall_after_two_refits(self):
        manager = self.muse_refit_runtime(10239)
        with self.assertRaises(rt.InsufficientVRAMError):
            manager.ensure_ready(self.s)
        self.assertEqual(self.spawn.call_count, 3)
        status = manager.status_snapshot()
        self.assertEqual(status["state"], "error")
        self.assertIn("InsufficientVRAMError", status["last_error"])

    def test_second_refit_meets_reserve(self):
        manager = self.muse_refit_runtime(10240)
        manager.ensure_ready(self.s)
        self.assertEqual(manager.status_snapshot()["state"], "ready")
        commands = [call.args[0] for call in self.spawn.call_args_list]
        targets = [int(args[args.index("--fit-target") + 1]) for args in commands]
        self.assertEqual(targets, [10240, 20420, 21188])

    def test_reserve_log_and_parent_signal(self):
        manager = self.fake_runtime()
        self.spawn.return_value.poll.return_value = None
        with patch.object(rt, "probe_hardware", side_effect=[self.hw, replace(self.hw, vram_free_mib=10240)]):
            manager.ensure_ready(self.s)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertNotIn("NEXTGEN_API_KEY", self.spawn.call_args.kwargs["env"])
        if sys.platform.startswith("linux"):
            self.assertEqual(manager._log.stat().st_mode & 0o077, 0)
            with patch.object(rt, "_prctl", return_value=0) as prctl, patch.object(os, "getppid", return_value=os.getpid()):
                self.spawn.call_args.kwargs["preexec_fn"]()
                prctl.assert_called_once_with(1, 15, 0, 0, 0)

    def test_windows_reap_requires_matching_orphan(self):
        pidfile = self.root / "server.pid"
        pidfile.write_text("[42, 123, 43, 456]")
        psutil = Mock(NoSuchProcess=ProcessLookupError, Error=OSError, CONN_LISTEN="LISTEN")
        owner, child = Mock(), Mock()
        psutil.Process.side_effect = lambda pid: owner if pid == 43 else child
        child.exe.return_value = "llama-server.exe"
        child.cmdline.return_value = ["bin", "--host", "127.0.0.1", "--port", "8081"]
        child.net_connections.return_value = [Mock(status="LISTEN", laddr=Mock(port=8081))]
        with patch.dict(sys.modules, psutil=psutil):
            for started, created in [(456, 123), (999, 999), (999, 123)]:
                owner.create_time.return_value = started
                child.create_time.return_value = created
                rt._reap_windows(pidfile, Path("llama-server.exe"), 8081)
            child.terminate.assert_called_once()
            child.wait.assert_called_once()

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux PDEATHSIG")
    def test_launcher_parent_death(self):
        # The child inherits stdout. communicate sees EOF only once both processes exit.
        script = """
import os, subprocess, signal
from sash.nextgen.local_runtime import _LAUNCHER, _parent_death_signal
parent = os.getpid()
child = _LAUNCHER.submit(subprocess.Popen, ["sleep", "10"], start_new_session=True,
                         preexec_fn=lambda: _parent_death_signal(parent)).result()
assert child.poll() is None
os.kill(parent, signal.SIGKILL)
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=5,
                                cwd=Path(__file__).parents[1])
        self.assertEqual(result.returncode, -9, result.stderr)

    def test_windows_launch_records_process_identity(self):
        manager = self.fake_runtime()
        self.spawn.return_value.pid = 42
        self.spawn.return_value.poll.return_value = None
        child, owner = Mock(pid=42), Mock(pid=43)
        child.create_time.return_value = 123
        owner.create_time.return_value = 456
        psutil = Mock()
        psutil.Process.side_effect = [child, owner]
        with patch.dict(sys.modules, psutil=psutil), patch.object(rt, "_WINDOWS", True), \
                patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)), \
                patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True):
            manager.ensure_ready(self.s)
            self.assertEqual(self.spawn.call_args.kwargs["creationflags"], 512)
            self.assertEqual(manager._pidfile.parent, self.root / "lumine2")
            self.assertEqual(json.loads(manager._pidfile.read_text()), [42, 123, 43, 456])
            manager.stop()
            self.assertFalse(manager._pidfile.exists())
