"""lumine2-steer: the external steering command line."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from control_server_fixture import RUNTIME_STATUS, ControlServer
from lumine2_client import steer_cli
from lumine2_client.steering import InstructionFileWatcher

JAPANESE = "右の建物に入ってアイテムを回収して"
CHINESE = "进入右边的商店购买弹药"


class SteerCliTests(unittest.TestCase):
    def setUp(self):
        # No proxy, key or address from the developer's own environment.
        environment = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"})
        dotenv = patch("lumine2_client.steer_cli._load_dotenv")
        client_dotenv = patch("lumine2_client.model.client._load_dotenv")
        for item in (environment, dotenv, client_dotenv):
            item.start()
            self.addCleanup(item.stop)
        for name in list(os.environ):
            if (name.startswith("MODEL_") or name == "LUMINE_CONTROL_API_KEY"
                    or name.lower() in ("http_proxy", "https_proxy", "all_proxy")):
                del os.environ[name]

    def serve(self, **options):
        server = ControlServer(**options)
        self.addCleanup(server.close)
        return server

    def steer(self, server, *arguments):
        """Run one command; return (exit code, standard output, standard error)."""
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = steer_cli.main(["--server-url", server.url, *arguments])
        return code, out.getvalue(), err.getvalue()

    def test_the_server_address_comes_from_the_option_then_the_environment(self):
        self.assertEqual(steer_cli.parse_args(["status"]).server_url, "http://127.0.0.1:8000/v1/chat/completions")
        with patch.dict(os.environ, {"MODEL_BASE_URL": "http://10.0.0.5:8000/v1"}):
            self.assertEqual(steer_cli.parse_args(["status"]).server_url,
                             "http://10.0.0.5:8000/v1/chat/completions")
            with patch.dict(os.environ, {"MODEL_API_URL": "http://10.0.0.6:9000"}):
                self.assertEqual(steer_cli.parse_args(["status"]).server_url,
                                 "http://10.0.0.6:9000/v1/chat/completions")
                # The option works before and after the command.
                for argv in (["--server-url", "http://h:1", "status"], ["status", "--server-url", "http://h:1"]):
                    self.assertEqual(steer_cli.parse_args(argv).server_url, "http://h:1/v1/chat/completions")
        self.assertIs(steer_cli.parse_args(["--json", "pause"]).json, True)
        self.assertIs(steer_cli.parse_args(["pause", "--json"]).json, True)
        self.assertIs(steer_cli.parse_args(["pause"]).json, False)

    def test_invalid_command_lines_are_refused(self):
        for argv in ([], ["set"], ["set", "  "], ["set", "x" * 4097], ["status", "--server-url", "ftp://host"],
                     ["planner", "--enable", "--disable"], ["planner", "--preset", "gpt"],
                     ["planner", "--reasoning-strength", "max"], ["planner", "--interval-steps", "0"],
                     ["planner", "--runtime", "cloud"], ["planner", "--runtime"],
                     ["planner", "--game-vram-reserve-mib", "-1"], ["planner", "--game-vram-reserve-mib", "28673"],
                     ["planner", "--game-vram-reserve-mib", "10GiB"], ["planner", "--game-vram-reserve-mib", "1.5"],
                     ["planner", "--ctx-len", "2047"], ["planner", "--ctx-len", "1048577"],
                     ["planner", "--ctx-len", "16k"], ["status", "--runtime", "auto"],
                     ["set", "go <|action_start|>"], ["hud", "--hud-port", "0"], ["hud", "--hud-port", "65536"],
                     ["hud", "--hud-host", " "], ["hud", "--hud-host", "http://0.0.0.0/"], ["explode"]):
            with self.subTest(argv=[item[:12] for item in argv]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    steer_cli.parse_args(argv)
                self.assertEqual(raised.exception.code, 2)

    def test_status_shows_engine_instruction_pause_planner_and_stuck_detector(self):
        server = self.serve(engine_backend="hybrid")
        server.state.update(active_instruction=JAPANESE, instruction_version=3, instruction_source="external",
                            paused=True)
        server.state["planner"].update(enabled=True, preset="muse_glimmer_1_5",
                                       model="meta-models/Muse-Glimmer-1.5-30B", reasoning_strength="high",
                                       active_subgoal="Turn right toward the shop", subgoal_version=4)
        server.state["stuck_detector"].update(is_stuck=True, stagnant_steps=9, repeat_ratio=0.8)
        code, out, err = self.steer(server, "status")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), [
            f"Server:          {server.url}/v1/chat/completions",
            "Engine backend:  hybrid",
            f"Instruction:     v3 [external] {JAPANESE}",
            "Paused:          yes",
            "Planner:         enabled, preset=muse_glimmer_1_5, model=meta-models/Muse-Glimmer-1.5-30B, "
            "reasoning_strength=high, interval_steps=15",
            "Sub-goal:        v4 Turn right toward the shop",
            "Stuck detector:  STUCK (stagnant_steps=9, repeat_ratio=0.8)",
        ])
        self.assertEqual(server.paths(), [("GET", "/v1/control/state")])

    def test_status_shows_the_local_runtime_and_its_memory_budget(self):
        server = self.serve(engine_backend="hybrid", local_runtime=True)
        server.state["planner"].update(enabled=True, preset="muse_glimmer_1_5",
                                       model="meta-models/Muse-Glimmer-1.5-30B")
        code, out, err = self.steer(server, "status")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), [
            f"Server:          {server.url}/v1/chat/completions",
            "Engine backend:  hybrid",
            "Instruction:     v0 -",
            "Paused:          no",
            "Planner:         enabled, preset=muse_glimmer_1_5, model=meta-models/Muse-Glimmer-1.5-30B, "
            "reasoning_strength=medium, interval_steps=15",
            "Sub-goal:        -",
            "Local runtime:   ready, runtime=auto, active_mode=local_llamacpp, "
            "model_file=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, fit_strategy=hybrid_vram_sysram_offload, "
            "speculative=none",
            "VRAM budget:     model 4410 MiB, game reserve 10240 MiB, GPU total 32607 MiB, ctx_len=16384",
            "Stuck detector:  ok (stagnant_steps=0, repeat_ratio=0.12)",
        ])
        # Direct mode: the model is resident on the GPU with its speculative decoder.
        server.state["planner"]["runtime_status"].update(
            preset="qwen4", model_file="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", speculative="draft-mtp",
            fit_strategy="gpu_resident_speculative", vram_budget_mib=21560)
        _, out, _ = self.steer(server, "status")
        self.assertIn("model_file=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf, "
                      "fit_strategy=gpu_resident_speculative, speculative=draft-mtp\n", out)
        self.assertIn("VRAM budget:     model 21560 MiB, game reserve 10240 MiB", out)
        self.assertNotIn("Runtime error:", out)
        code, out, _ = self.steer(server, "status", "--json")
        self.assertEqual(json.loads(out)["planner"]["runtime_status"], server.state["planner"]["runtime_status"])

    def test_status_shows_a_runtime_that_is_starting_stopped_or_failed(self):
        server = self.serve(local_runtime=True)
        status = server.state["planner"]["runtime_status"]
        status.update(state="starting", model_file=None, fit_strategy=None, speculative=None, vram_budget_mib=None)
        _, out, _ = self.steer(server, "status")
        self.assertIn("Local runtime:   starting, runtime=auto, active_mode=local_llamacpp, model_file=-, "
                      "fit_strategy=-, speculative=-\n", out)
        self.assertIn("VRAM budget:     model -, game reserve 10240 MiB, GPU total 32607 MiB, ctx_len=16384\n", out)
        status.update(state="error", last_error="llama-server exited with code 1: CUDA out of memory")
        _, out, _ = self.steer(server, "status")
        self.assertIn("Local runtime:   error, ", out)
        self.assertIn("Runtime error:   llama-server exited with code 1: CUDA out of memory\n", out)
        status.update(state="stopped", last_error=None)
        _, out, _ = self.steer(server, "status")
        self.assertIn("Local runtime:   stopped, ", out)
        self.assertNotIn("Runtime error:", out)

    def test_a_server_without_a_local_runtime_shows_no_runtime_lines(self):
        for options in ({}, {"legacy": True}):
            with self.subTest(options=options):
                code, out, err = self.steer(self.serve(**options), "status")
                self.assertEqual((code, err), (0, ""))
                for line in ("Local runtime:", "VRAM budget:", "Runtime error:"):
                    self.assertNotIn(line, out)
        # /health of a server that has one carries it, for the case that only /health can be read.
        server = self.serve(local_runtime=True)
        summary = steer_cli.summarize_state({"engine_backend": "hybrid", "nextgen_runtime": RUNTIME_STATUS})
        out = steer_cli.format_status(summary, server_url=server.url, control_plane=False)
        self.assertIn("Local runtime:   ready, runtime=auto, active_mode=local_llamacpp", out)
        self.assertIn("game reserve 10240 MiB", out)
        # The settings without a status: what is known is shown.
        self.assertEqual(steer_cli.format_runtime({"runtime": "external", "game_vram_reserve_mib": 8192,
                                                   "ctx_len": None, "runtime_status": None}), [
            "Local runtime:   -, runtime=external, active_mode=-, model_file=-, fit_strategy=-, speculative=-",
            "VRAM budget:     model -, game reserve 8192 MiB, GPU total -, ctx_len=-"])
        self.assertEqual(steer_cli.format_runtime({"runtime_status": None}), [])

    def test_status_of_a_fresh_server_and_as_json(self):
        server = self.serve()
        code, out, _ = self.steer(server, "status")
        self.assertEqual(code, 0)
        self.assertIn("Instruction:     v0 -\n", out)
        self.assertIn("Paused:          no\n", out)
        self.assertIn("Planner:         disabled, preset=qwen4", out)
        self.assertIn("Sub-goal:        -\n", out)
        self.assertIn("Stuck detector:  ok (stagnant_steps=0, repeat_ratio=0.12)", out)
        code, out, _ = self.steer(server, "status", "--json")
        self.assertEqual(json.loads(out), server.state)

    def test_set_updates_the_instruction_in_japanese_chinese_and_english(self):
        server = self.serve()
        for version, text in enumerate((JAPANESE, CHINESE, "Enter the shop on the right and buy ammo"), 1):
            code, out, err = self.steer(server, "set", text)
            self.assertEqual((code, err), (0, ""))
            self.assertIn(f"Instruction:     v{version} [external] {text}", out)
        self.assertEqual(server.bodies("/v1/control/instruction")[0],
                         {"instruction": JAPANESE, "source": "external", "force_thinking": True,
                          "reset_session": False})
        # Unquoted words are joined; the options map onto the request body.
        code, _, _ = self.steer(server, "set", "open", "the", "map", "--no-force-thinking", "--reset-session",
                                "--source", "hermes")
        self.assertEqual(code, 0)
        self.assertEqual(server.bodies("/v1/control/instruction")[-1],
                         {"instruction": "open the map", "source": "hermes", "force_thinking": False,
                          "reset_session": True})

    def test_set_write_file_updates_a_watched_file_without_calling_the_server(self):
        server = self.serve()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "instruction.txt"
            watcher = InstructionFileWatcher(path, interval=0)
            code, out, err = self.steer(server, "set", JAPANESE, "--write-file", str(path))
            self.assertEqual((code, err), (0, ""))
            self.assertIn("Wrote instruction to", out)
            self.assertEqual(path.read_text(encoding="utf-8"), JAPANESE + "\n")
            self.assertEqual(watcher.poll(), JAPANESE)
            code, _, err = self.steer(server, "set", "go", "--write-file", directory)
            self.assertEqual(code, 1)
            self.assertIn("cannot write", err)
        self.assertEqual(server.requests, [])

    def test_pause_and_resume(self):
        server = self.serve()
        code, out, _ = self.steer(server, "pause")
        self.assertEqual(code, 0)
        self.assertIn("Paused:          yes", out)
        self.assertIs(server.state["paused"], True)
        code, out, _ = self.steer(server, "resume")
        self.assertIn("Paused:          no", out)
        self.steer(server, "resume", "--force-thinking")
        self.assertEqual(server.bodies("/v1/control/resume"), [{}, {"force_thinking": True}])

    def test_planner_options_map_onto_a_partial_update(self):
        server = self.serve()
        code, out, _ = self.steer(server, "planner", "--enable", "--preset", "muse_glimmer_1_5",
                                  "--model", "meta-models/Muse-Glimmer-1.5-30B",
                                  "--api-url", "http://127.0.0.1:8080/v1/chat/completions",
                                  "--interval-steps", "10", "--reasoning-strength", "xhigh", "--trigger-now")
        self.assertEqual(code, 0)
        self.assertEqual(server.bodies("/v1/control/planner")[-1], {
            "enabled": True, "preset": "muse_glimmer_1_5", "model": "meta-models/Muse-Glimmer-1.5-30B",
            "api_url": "http://127.0.0.1:8080/v1/chat/completions", "interval_steps": 10,
            "reasoning_strength": "xhigh", "trigger_now": True})
        self.assertIn("Planner:         enabled, preset=muse_glimmer_1_5", out)
        self.assertIn("reasoning_strength=xhigh, interval_steps=10", out)
        self.assertIn("Sub-goal:        v1 sub-goal 1", out)
        self.steer(server, "planner", "--disable")
        self.assertEqual(server.bodies("/v1/control/planner")[-1], {"enabled": False})
        self.steer(server, "planner", "--preset", "qwen4")
        self.assertEqual(server.bodies("/v1/control/planner")[-1], {"preset": "qwen4"})
        # Without an option the planner is only read.
        code, out, _ = self.steer(server, "planner")
        self.assertEqual((code, server.paths()[-1]), (0, ("GET", "/v1/control/planner")))
        self.assertIn("Planner:         disabled, preset=qwen4", out)

    def test_planner_runtime_options_map_onto_the_contract_fields(self):
        server = self.serve(engine_backend="hybrid", local_runtime=True)
        code, out, err = self.steer(server, "planner", "--enable", "--preset", "qwen4", "--runtime",
                                    "local_llamacpp", "--game-vram-reserve-mib", "12288", "--ctx-len", "32768")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(server.bodies("/v1/control/planner")[-1], {
            "enabled": True, "preset": "qwen4", "runtime": "local_llamacpp", "game_vram_reserve_mib": 12288,
            "ctx_len": 32768})
        self.assertIn("Local runtime:   ready, runtime=local_llamacpp, active_mode=local_llamacpp", out)
        self.assertIn("VRAM budget:     model 2362 MiB, game reserve 12288 MiB, GPU total 32607 MiB, "
                      "ctx_len=32768\n", out)
        # Each option alone is a partial update; the ends of both ranges are accepted.
        for arguments, body in ((("--runtime", "auto"), {"runtime": "auto"}),
                                (("--game-vram-reserve-mib", "0"), {"game_vram_reserve_mib": 0}),
                                (("--game-vram-reserve-mib", "28672"), {"game_vram_reserve_mib": 28672}),
                                (("--ctx-len", "2048"), {"ctx_len": 2048}),
                                (("--ctx-len", "1048576"), {"ctx_len": 1048576}),
                                (("--runtime", "external"), {"runtime": "external"})):
            with self.subTest(arguments=arguments):
                code, out, _ = self.steer(server, "planner", *arguments)
                self.assertEqual((code, server.bodies("/v1/control/planner")[-1]), (0, body))
        self.assertIn("Local runtime:   external, runtime=external, active_mode=external, model_file=-, "
                      "fit_strategy=external, speculative=none", out)
        # Reading the planner shows the runtime as well, and --json the status as the server sent it.
        code, out, _ = self.steer(server, "planner")
        self.assertEqual((code, server.paths()[-1]), (0, ("GET", "/v1/control/planner")))
        self.assertIn("Local runtime:   external", out)
        code, out, _ = self.steer(server, "planner", "--json")
        self.assertEqual(json.loads(out)["planner"]["runtime_status"]["pid"], 134500)
        # A refusal by the server is an error, and names what it refused.
        server.fail_with = (400, "Invalid game_vram_reserve_mib")
        code, out, err = self.steer(server, "planner", "--game-vram-reserve-mib", "4096")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("Invalid game_vram_reserve_mib", err)

    def test_planner_runtime_options_on_a_server_from_before_them(self):
        server = self.serve()
        code, out, err = self.steer(server, "planner", "--enable", "--runtime", "auto",
                                    "--game-vram-reserve-mib", "10240")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Planner:         enabled, preset=qwen4", out)
        self.assertNotIn("Local runtime:", out)

    def test_a_planner_reply_without_the_full_state_is_still_shown(self):
        args = steer_cli.parse_args(["planner"])

        class Client:
            def get_planner_config(self):
                return {"enabled": True, "preset": "generic_vlm", "model": "local-vlm"}

        out = io.StringIO()
        self.assertEqual(steer_cli.run(args, Client(), out), 0)
        self.assertIn("Planner:         enabled, preset=generic_vlm, model=local-vlm", out.getvalue())

    def test_a_legacy_server_is_reported_with_a_way_forward(self):
        server = self.serve(legacy=True)
        code, out, err = self.steer(server, "status")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Engine backend:  -", out)
        self.assertIn("no live control plane", out)
        for arguments in (("set", "go"), ("pause",), ("resume",), ("planner", "--enable"), ("planner",)):
            with self.subTest(arguments=arguments):
                code, out, err = self.steer(server, *arguments)
                self.assertEqual((code, out), (steer_cli.EXIT_NO_CONTROL_PLANE, ""))
                self.assertIn("--instruction-file", err)

    def test_server_errors_exit_with_one_and_show_no_key(self):
        server = self.serve()
        server.fail_with = (422, "instruction rejected")
        with patch.dict(os.environ, {"MODEL_API_KEY": "test-key"}):
            code, out, err = self.steer(server, "set", "go")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("HTTP 422", err)
        self.assertIn("instruction rejected", err)
        self.assertNotIn("test-key", err)
        self.assertEqual(server.requests[-1][3]["Authorization"], "Bearer test-key")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = steer_cli.main(["--server-url", "http://127.0.0.1:9", "status"])
        self.assertEqual(code, 1)
        self.assertIn("failed", err.getvalue())

    def test_the_control_key_from_the_environment_authorizes_control_writes(self):
        server = self.serve(control_api_key="control-key")
        with patch.dict(os.environ, {"MODEL_API_KEY": "model-key", "LUMINE_CONTROL_API_KEY": "control-key"}):
            code, out, _ = self.steer(server, "pause")
        self.assertEqual(code, 0)
        self.assertIn("Paused:          yes", out)
        self.assertEqual(server.requests[-1][3]["Authorization"], "Bearer control-key")
        # MODEL_API_KEY alone is used as the control token.
        with patch.dict(os.environ, {"MODEL_API_KEY": "control-key"}):
            code, out, _ = self.steer(server, "set", JAPANESE)
        self.assertEqual((code, server.state["active_instruction"]), (0, JAPANESE))
        with patch.dict(os.environ, {"MODEL_API_KEY": "model-key"}):
            code, out, err = self.steer(server, "resume")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("HTTP 401", err)
        self.assertNotIn("model-key", err)
        self.assertIs(server.state["paused"], True)

    def test_hud_options_are_checked_and_trimmed(self):
        args = steer_cli.parse_args(["hud", "--hud-host", " [::1] ", "--hud-port", "9000"])
        self.assertEqual((args.hud_host, args.hud_port), ("::1", 9000))
        args = steer_cli.parse_args(["hud"])
        self.assertEqual((args.hud_host, args.hud_port), ("127.0.0.1", 8765))

    def test_hud_command_serves_the_page_until_interrupted(self):
        import socket

        server = self.serve()
        seen = {}
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = str(probe.getsockname()[1])

        def interrupt(_):
            import http.client
            from urllib.parse import urlsplit

            url = urlsplit(seen["out"].getvalue().split("HUD: ")[1].split(" ")[0])
            connection = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
            try:
                connection.request("GET", "/api/state")
                seen["state"] = json.loads(connection.getresponse().read())
            finally:
                connection.close()
            raise KeyboardInterrupt

        seen["out"] = out = io.StringIO()
        with patch("time.sleep", interrupt), redirect_stdout(out):
            code = steer_cli.main(["--server-url", server.url, "hud", "--hud-port", port])
        self.assertEqual(code, 0)
        self.assertIs(seen["state"]["control_plane"], True)

    def test_entry_points(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["scripts"]["lumine2-steer"], "lumine2_client.steer_cli:main")
        self.assertEqual(project["project"]["scripts"]["lumine2-client"], "lumine2_client.run:main")
        outputs = []
        for command in ([sys.executable, str(ROOT / "steer.py"), "--help"],
                        [sys.executable, "-m", "lumine2_client.steer_cli", "--help"]):
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
            outputs.append(result.stdout)
        self.assertEqual(*outputs)
        for command in ("status", "set", "pause", "resume", "planner"):
            self.assertIn(command, outputs[0])

    def test_japanese_arguments_survive_a_real_process(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "instruction.txt"
            subprocess.run([sys.executable, str(ROOT / "steer.py"), "set", JAPANESE, "--write-file", str(path)],
                           cwd=ROOT, capture_output=True, check=True,
                           env={**os.environ, "PYTHONIOENCODING": "ascii"})
            self.assertEqual(path.read_text(encoding="utf-8").strip(), JAPANESE)


if __name__ == "__main__":
    unittest.main()
