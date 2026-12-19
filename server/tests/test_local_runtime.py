import io
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from sash import config
from sash.nextgen import local_runtime as rt, presets
from sash.nextgen.direct_engine import DirectEngine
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
            self.shard.touch()
        for name in ("mmproj-F16", "mmproj-BF16", "mtp", "other"):
            (self.q / (name + ".gguf")).touch()
        for prefix in ("", "dflash-", "mmproj-"):
            (self.m / f"{prefix}{rt.MUSE}-INT4-Q4_K.gguf").touch()
        self.s = presets.VLMSettings("qwen4", api_key="secret")
        self.hw = rt.Hardware(32607, 30720, 65536, 49000)

    def command(self, preset, budget):
        return rt.build_llama_server_command("bin", rt.discover(preset), replace(self.s, preset=preset),
                                             replace(self.hw, vram_free_mib=budget + 10240))

    def test_wsl_budget(self):
        with patch.object(Path, "is_dir", return_value=True), patch.object(
                subprocess, "check_output", return_value="CUDA0: RTX 5090 (32579 MiB, 30927 MiB free)"):
            hw = replace(self.hw, vram_free_mib=14650)
            self.assertEqual(rt._wsl_fit_target("bin", {}, hw, 4410), 30927 - 4410 + 512)
            self.assertIsNone(rt._wsl_fit_target("bin", {}, self.hw, 20480))
        with patch.object(subprocess, "check_output", return_value="32607, 14650\n"), patch.object(
                rt, "_ram", return_value=(51200, 48900)):
            self.assertEqual(rt.probe_hardware(), rt.Hardware(32607, 14650, 51200, 48900))

    def test_plans(self):
        for preset, spec, k, n in (("qwen4", "draft-mtp", "20", "2"), (MUSE, "draft-dflash", "64", "15")):
            args, plan = self.command(preset, 20480)
            self.assertEqual(plan, dict(vram_budget_mib=20480, fit_strategy="gpu_resident_speculative",
                                        speculative=spec))
            flags = {"--spec-type": spec, "--spec-draft-n-max": n, "--top-k": k, "--fit-target": "10240",
                     "-fa": "on", "-np": "1", "-c": "16384", "--reasoning-budget": "512"}
            if preset == MUSE:
                flags.update({"-ngld": "999", "--image-max-tokens": "2048", "-ngl": "auto"})
            else:
                self.assertIn("--moe-cache-fit", args)
                flags.update({"-ot": "per_layer_token_embd=CPU", "--load-mode": "mmap", "--lazy-mode": "on"})
            for flag, value in flags.items():
                self.assertEqual(args[args.index(flag) + 1], value)
            args, plan = self.command(preset, 4608)
            self.assertEqual(plan["fit_strategy"], "hybrid_vram_sysram_offload")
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
        with patch.object(rt, "find_binary", return_value=Path("bin")):
            self.assertIs(manager.ensure_ready(self.s), self.s)
            self.assertEqual(manager.status_snapshot()["state"], "external")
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
        manager = rt.LocalLlamaRuntimeManager(self.s)
        for name, value in (("find_binary", self.root / "bin"), ("probe_hardware", self.hw)):
            self.enterContext(patch.object(rt, name, return_value=value))
        self.enterContext(patch.object(rt.tempfile, "gettempdir", return_value=str(self.root)))
        self.enterContext(patch.object(rt.socket, "socket"))
        self.spawn = self.enterContext(patch.object(subprocess, "Popen"))
        self.health = self.enterContext(patch.object(rt.request, "urlopen"))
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
            response = io.BytesIO(b'{"status":"ok"}')
            response.status = 200
            return response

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
        with self.assertRaisesRegex(OSError, "failed loading projector"):
            manager.ensure_ready(self.s)
        self.assertEqual(manager.status_snapshot()["state"], "error")

    def test_reasoning(self):
        for key in ("reasoning_content", "reasoning"):
            message = {key: 'look {"dx":0}', "content": '{"dx":42}'}
            with patch("urllib.request.build_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(json.dumps(
                    dict(choices=[dict(message=message)])).encode())
                reply = DirectEngine("qwen4").turn("", {}, "", False, False, 64)
                self.assertIn('<|thought_start|>look {"dx":0}<|thought_end|><|action_start|>42', reply)
        q = presets.build_payload("qwen4", "", [], strength="medium")
        self.assertEqual(q["chat_template_kwargs"], dict(preserve_thinking=True, reasoning_effort="high"))
        m = presets.build_payload(MUSE, "", [], strength="xhigh")
        self.assertEqual((m["top_k"], m["reasoning_effort"]), (64, "xhigh"))
        self.assertEqual(m["chat_template_kwargs"], dict(reasoning_effort="xhigh", reasoning_strength="xhigh"))

    def test_control(self):
        server = direct_server()
        remote = TestClient(server.app, client=("192.0.2.5", 1234))
        path = "/v1/control/planner"
        body = dict(runtime="external", ctx_len=8192, game_vram_reserve_mib=0)
        for key, value in body.items():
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
        self.health.return_value.__enter__.return_value.status = 200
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
        for key, value in (("LOCAL_PORT", 65536), ("REASONING_BUDGET", -2), ("CTX_LEN", 2047),
                           ("GAME_VRAM_RESERVE_MIB", 28673), ("MAX_SYSRAM_MIB", 4095)):
            with self.assertRaisesRegex(ValueError, key):
                config.validate({"NEXTGEN_" + key: str(value)})
