"""Control-plane client methods, the instruction file watcher and live steering."""

from concurrent.futures import Future
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from control_server_fixture import IDLE_ACTION, RUNTIME_STATUS, ControlServer
from lumine2_client import cli
from lumine2_client.model import client as client_module
from lumine2_client.model.client import (ControlPlaneUnavailable, ControlRequestError, ControlState, ModelClient,
                                         PLANNER_PRESETS, REASONING_STRENGTHS, make_model_client)
from lumine2_client.run import _execute_batch, run_loop
from lumine2_client.steering import (MAX_INSTRUCTION_CHARS, RUNTIME_STATUS_FIELDS, InstructionFileWatcher,
                                     LiveSteeringCoordinator, clean_instruction, describe_event,
                                     summarize_runtime_status, summarize_state, write_instruction_file)

JAPANESE = "右の建物に入ってアイテムを回収して"
CHINESE = "进入右边的商店购买弹药"
FRAME = [{"role": "user", "content": []}]


class ServerCase(unittest.TestCase):
    def serve(self, **options):
        server = ControlServer(**options)
        self.addCleanup(server.close)
        return server

    def connect(self, server, **options):
        client = ModelClient(server.url, "Lumine2", **options)
        client._session.trust_env = False
        self.addCleanup(client.close)
        return client

    def in_flight(self, gate, call):
        """Start a request and return its thread once its reply is held at the gate."""
        worker = threading.Thread(target=call, daemon=True)
        worker.start()
        self.assertTrue(gate.arrived.wait(10), "the request never reached the server")
        return worker

    def deliver(self, gate, worker):
        gate.release.set()
        worker.join(10)
        self.assertFalse(worker.is_alive(), "the held request never finished")


class ModelClientControlTests(ServerCase):
    def test_health_reports_the_control_plane_and_engine_backend(self):
        server = self.serve(engine_backend="hybrid")
        client = self.connect(server)
        self.assertIsNone(client.server_control_plane)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            config = client.check_server_config(log_path=Path(directory) / "run.jsonl")
        self.assertEqual(config, {"reasoning": False, "force_thinking_steps": -1,
                                  "action_window_frames": 135, "max_len": 131072})
        self.assertIs(client.server_control_plane, True)
        self.assertEqual(client.engine_backend, "hybrid")
        self.assertEqual(client.last_control_state["instruction_version"], 0)
        self.assertIs(client.last_control_state["paused"], False)

    def test_a_legacy_server_still_passes_the_startup_check(self):
        client = self.connect(self.serve(legacy=True))
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            client.check_server_config(log_path=Path(directory) / "run.jsonl")
        self.assertIs(client.server_control_plane, False)
        self.assertIsNone(client.engine_backend)
        self.assertIsNone(client.last_control_state)
        self.assertEqual(client.mode, "instant")

    def test_instruction_update_sends_the_contract_body_in_any_language(self):
        server = self.serve()
        client = self.connect(server)
        for version, text in enumerate((JAPANESE, CHINESE, "Enter the shop on the right"), 1):
            state = client.update_instruction(f"  {text}\n")
            self.assertEqual(state["active_instruction"], text)
            self.assertEqual(state["instruction_version"], version)
            self.assertIs(client.last_control_state, state)
        self.assertEqual(server.bodies("/v1/control/instruction")[0],
                         {"instruction": JAPANESE, "source": "client", "force_thinking": True,
                          "reset_session": False})
        client.update_instruction("go", source="external", force_thinking=False, reset_session=True)
        self.assertEqual(server.bodies("/v1/control/instruction")[-1],
                         {"instruction": "go", "source": "external", "force_thinking": False,
                          "reset_session": True})
        for blank in ("", "   ", None):
            with self.subTest(blank=blank), self.assertRaises(ValueError):
                client.update_instruction(blank)

    def test_state_pause_resume_and_planner_routes(self):
        server = self.serve()
        client = self.connect(server)
        self.assertEqual(client.get_control_state()["status"], "ok")
        self.assertIs(client.pause_agent()["paused"], True)
        self.assertIs(client.resume_agent()["paused"], False)
        client.resume_agent(force_thinking=True)
        self.assertEqual(server.bodies("/v1/control/resume"), [{}, {"force_thinking": True}])
        self.assertEqual(server.bodies("/v1/control/pause"), [{}])
        state = client.update_planner_config(enabled=True, preset="muse_glimmer_1_5", model=None,
                                             reasoning_strength="high", trigger_now=True)
        self.assertEqual(server.bodies("/v1/control/planner")[-1],
                         {"enabled": True, "preset": "muse_glimmer_1_5", "reasoning_strength": "high",
                          "trigger_now": True})
        self.assertEqual(state["planner"]["preset"], "muse_glimmer_1_5")
        self.assertEqual(client.get_planner_config()["planner"]["reasoning_strength"], "high")
        self.assertEqual(server.paths()[-1], ("GET", "/v1/control/planner"))
        with self.assertRaisesRegex(TypeError, "temperature"):
            client.update_planner_config(temperature=1.0)
        self.assertIs(client.server_control_plane, True)

    def test_planner_runtime_fields_are_forwarded_as_the_contract_names_them(self):
        server = self.serve(local_runtime=True)
        client = self.connect(server)
        self.assertEqual((client_module.PLANNER_RUNTIMES, client_module.GAME_VRAM_RESERVE_MIB_RANGE,
                          client_module.PLANNER_CTX_LEN_RANGE, client_module.DEFAULT_GAME_VRAM_RESERVE_MIB),
                         (("auto", "local_llamacpp", "external"), (0, 28672), (2048, 1048576), 10240))
        for name in ("runtime", "game_vram_reserve_mib", "ctx_len"):
            self.assertIn(name, client_module.PLANNER_FIELDS)
        state = client.update_planner_config(enabled=True, preset="qwen4", runtime="local_llamacpp",
                                             game_vram_reserve_mib=12288, ctx_len=32768, model=None)
        self.assertEqual(server.bodies("/v1/control/planner")[-1],
                         {"enabled": True, "preset": "qwen4", "runtime": "local_llamacpp",
                          "game_vram_reserve_mib": 12288, "ctx_len": 32768})
        planner = state["planner"]
        self.assertEqual((planner["runtime"], planner["game_vram_reserve_mib"], planner["ctx_len"],
                          planner["runtime_status"]["mode"], planner["runtime_status"]["vram_budget_mib"]),
                         ("local_llamacpp", 12288, 32768, "local_llamacpp", 2362))
        # Each field alone, at both ends of its range; 0 is a value, not an absent field.
        for fields in ({"runtime": "auto"}, {"runtime": "external"}, {"game_vram_reserve_mib": 0},
                       {"game_vram_reserve_mib": 28672}, {"ctx_len": 2048}, {"ctx_len": 1048576}):
            with self.subTest(fields=fields):
                client.update_planner_config(**fields)
                self.assertEqual(server.bodies("/v1/control/planner")[-1], fields)
        self.assertEqual(client.get_planner_config()["planner"]["runtime_status"]["state"], "external")

    def test_invalid_planner_runtime_fields_are_refused_without_a_request(self):
        server = self.serve(local_runtime=True)
        client = self.connect(server)
        for fields, message in (({"runtime": "cloud"}, "runtime must be one of auto, local_llamacpp, external"),
                                ({"runtime": ""}, "runtime must be one of"),
                                ({"runtime": 1}, "runtime must be one of"),
                                ({"runtime": ["auto"]}, "runtime must be one of"),
                                ({"game_vram_reserve_mib": -1}, "game_vram_reserve_mib must be an integer from 0 to 28672"),
                                ({"game_vram_reserve_mib": 28673}, "game_vram_reserve_mib must be an integer"),
                                ({"game_vram_reserve_mib": 10240.0}, "game_vram_reserve_mib must be an integer"),
                                ({"game_vram_reserve_mib": "10240"}, "game_vram_reserve_mib must be an integer"),
                                ({"game_vram_reserve_mib": True}, "game_vram_reserve_mib must be an integer"),
                                ({"ctx_len": 2047}, "ctx_len must be an integer from 2048 to 1048576"),
                                ({"ctx_len": 1048577}, "ctx_len must be an integer"),
                                ({"ctx_len": "16384"}, "ctx_len must be an integer"),
                                ({"ctx_len": False}, "ctx_len must be an integer"),
                                ({"enabled": True, "runtime": "auto", "ctx_len": 1}, "ctx_len must be an integer")):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, message):
                client.update_planner_config(**fields)
        self.assertEqual(server.bodies("/v1/control/planner"), [])
        self.assertEqual(client.control_sequence, 0)
        # What the client lets through, the server may still refuse.
        server.fail_with = (400, "Invalid game_vram_reserve_mib")
        with self.assertRaisesRegex(ControlRequestError, "Invalid game_vram_reserve_mib") as raised:
            client.update_planner_config(game_vram_reserve_mib=4096)
        self.assertEqual(raised.exception.status, 400)

    def test_runtime_fields_sent_to_a_server_from_before_them_change_nothing_else(self):
        server = self.serve()
        client = self.connect(server)
        state = client.update_planner_config(enabled=True, preset="qwen4", runtime="auto",
                                             game_vram_reserve_mib=10240)
        self.assertEqual((state["planner"]["enabled"], state["planner"]["preset"]), (True, "qwen4"))
        self.assertNotIn("runtime_status", state["planner"])
        self.assertNotIn("nextgen_runtime", client.get_health())

    def test_control_routes_follow_a_reverse_proxy_mount_and_send_the_key(self):
        server = self.serve(mount="/proxy")
        client = self.connect(server, api_key="test-key")
        self.assertEqual(client._service_route("/v1/control/state"), server.url + "/v1/control/state")
        client.pause_agent()
        method, path, _, headers = server.requests[-1]
        self.assertEqual((method, path), ("POST", "/v1/control/pause"))
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(headers["Content-Type"], "application/json")

    def test_a_legacy_server_raises_control_plane_unavailable(self):
        client = self.connect(self.serve(legacy=True))
        for call in (client.get_control_state, lambda: client.update_instruction("go"), client.pause_agent,
                     client.resume_agent, client.get_planner_config,
                     lambda: client.update_planner_config(enabled=True)):
            with self.assertRaises(ControlPlaneUnavailable):
                call()
        self.assertIs(client.server_control_plane, False)
        self.assertIsNone(client.last_control_state)

    def test_a_refused_update_is_an_error_but_not_a_missing_control_plane(self):
        server = self.serve()
        client = self.connect(server)
        server.fail_with = (422, "instruction too long")
        with self.assertRaisesRegex(RuntimeError, "HTTP 422.*instruction too long") as raised:
            client.update_instruction("go")
        self.assertNotIsInstance(raised.exception, ControlPlaneUnavailable)
        unreachable = ModelClient("http://127.0.0.1:9", "Lumine2", timeout=2)
        unreachable._session.trust_env = False
        self.addCleanup(unreachable.close)
        with self.assertRaisesRegex(RuntimeError, "Control request to .* failed"):
            unreachable.get_control_state()

    def test_completions_carry_the_control_state_without_changing_the_request(self):
        server = self.serve()
        client = self.connect(server)
        client.server_reasoning = False
        client.update_instruction(JAPANESE)
        client.pause_agent()
        self.assertEqual(client.complete([{"role": "user", "content": []}]), IDLE_ACTION)
        self.assertEqual(client.last_control_state, {"instruction_version": 1, "paused": True,
                                                     "active_instruction": JAPANESE, "planner_subgoal": None})
        sent = server.bodies("/v1/chat/completions")[-1]
        self.assertEqual(set(sent), {"model", "messages", "max_tokens", "stream", "action_only"})
        client.complete([{"role": "user", "content": []}], directive="look left", force_thinking=True)
        sent = server.bodies("/v1/chat/completions")[-1]
        self.assertEqual((sent["directive"], sent["force_thinking"]), ("look left", True))

    def test_a_completion_in_flight_across_a_pause_does_not_replace_the_newer_state(self):
        server = self.serve()
        client = self.connect(server)
        client.server_reasoning = False
        self.assertEqual(client.control_sequence, 0)
        gate = server.hold("/v1/chat/completions")
        # Its reply says "not paused" and is already on its way back.
        worker = self.in_flight(gate, lambda: client.complete(FRAME))
        paused = client.pause_agent()
        self.assertEqual((paused.sequence, client.control_sequence), (0, 1))
        self.deliver(gate, worker)
        self.assertIs(client.last_control_state, paused)
        self.assertIs(client.last_control_state["paused"], True)
        # A request that begins after the write reports the present again.
        client.complete(FRAME)
        self.assertIsNot(client.last_control_state, paused)
        self.assertEqual((client.last_control_state.sequence, client.last_control_state["paused"]), (1, True))

    def test_a_state_poll_in_flight_across_a_resume_does_not_replace_the_newer_state(self):
        server = self.serve()
        client = self.connect(server)
        client.pause_agent()
        gate = server.hold("/v1/control/state")
        polled = []
        worker = self.in_flight(gate, lambda: polled.append(client.get_control_state()))
        resumed = client.resume_agent()
        self.deliver(gate, worker)
        # The caller still gets its reply, marked as begun before the resume.
        self.assertEqual((polled[0]["paused"], polled[0].sequence, client.control_sequence), (True, 1, 2))
        self.assertIs(client.last_control_state, resumed)
        # Even a write whose reply never arrives makes replies in flight out of date.
        server.fail_with = (503, "busy")
        with self.assertRaises(ControlRequestError):
            client.pause_agent()
        self.assertEqual(client.control_sequence, 3)
        with self.assertRaises(ControlRequestError):
            client.get_control_state()  # reading changes nothing
        self.assertEqual(client.control_sequence, 3)

    def test_control_errors_tell_a_refusal_from_a_passing_failure(self):
        server = self.serve()
        client = self.connect(server)
        for status, transient in ((400, False), (401, False), (403, False), (409, False), (422, False),
                                  (408, True), (429, True), (500, True), (503, True)):
            with self.subTest(status=status):
                server.fail_with = (status, "refused")
                with self.assertRaises(ControlRequestError) as raised:
                    client.update_instruction("go")
                self.assertEqual((raised.exception.status, raised.exception.transient), (status, transient))
        unreachable = ModelClient("http://127.0.0.1:9", "Lumine2", timeout=2)
        unreachable._session.trust_env = False
        self.addCleanup(unreachable.close)
        with self.assertRaises(ControlRequestError) as raised:
            unreachable.pause_agent()
        self.assertEqual((raised.exception.status, raised.exception.transient), (None, True))

    def test_control_routes_send_the_control_key_and_fall_back_to_the_model_key(self):
        server = self.serve(control_api_key="control-key")
        client = self.connect(server, api_key="model-key", control_api_key="control-key")
        client.server_reasoning = False
        client.pause_agent()
        client.get_control_state()
        client.get_health()
        client.complete(FRAME)
        self.assertEqual({path: headers.get("Authorization") for _, path, _, headers in server.requests},
                         {"/v1/control/pause": "Bearer control-key", "/v1/control/state": "Bearer control-key",
                          "/health": "Bearer model-key", "/v1/chat/completions": "Bearer model-key"})
        self.assertEqual(client.secrets, ("model-key", "control-key"))
        # Without a control key of its own, the model key is the control token.
        self.assertIs(self.connect(server, api_key="control-key").resume_agent()["paused"], False)
        with self.assertRaises(ControlRequestError) as raised:
            self.connect(server, api_key="model-key").pause_agent()
        self.assertEqual((raised.exception.status, raised.exception.transient), (401, False))
        self.assertNotIn("model-key", str(raised.exception))
        self.assertIs(server.state["paused"], False)

    def test_the_control_key_is_read_from_the_environment(self):
        server = self.serve(control_api_key="control-key")
        with patch("lumine2_client.model.client._load_dotenv"), \
                patch.dict(os.environ, {"MODEL_API_KEY": "model-key", "LUMINE_CONTROL_API_KEY": "control-key",
                                        "NO_PROXY": "127.0.0.1"}):
            with make_model_client(endpoint=server.url) as client:
                self.assertEqual((client.api_key, client.control_api_key), ("model-key", "control-key"))
                self.assertIs(client.pause_agent()["paused"], True)
            del os.environ["LUMINE_CONTROL_API_KEY"]
            with make_model_client(endpoint=server.url) as client:
                self.assertIsNone(client.control_api_key)
                self.assertEqual(client._control_authorization(), {"Authorization": "Bearer model-key"})
        with self.assertLogs("lumine2_client.model.client", "WARNING") as logged:
            ModelClient("http://192.0.2.1:8000", "Lumine2", control_api_key="control-key").close()
        self.assertIn("LUMINE_CONTROL_API_KEY", logged.output[0])
        self.assertNotIn("control-key", logged.output[0])

    def test_completions_from_a_legacy_server_leave_the_control_state_empty(self):
        client = self.connect(self.serve(legacy=True))
        client.server_reasoning = False
        self.assertEqual(client.complete([{"role": "user", "content": []}]), IDLE_ACTION)
        self.assertIsNone(client.last_control_state)
        self.assertIsNone(client.server_control_plane)


class InstructionFileWatcherTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "instruction.txt"
        self.now = 0.0
        self.stamp = 1_000_000_000

    def write(self, text, *, encoding="utf-8"):
        self.path.write_bytes(text.encode(encoding) if isinstance(text, str) else text)
        # Step the modification time explicitly: the test must not depend on
        # the file system's timestamp resolution.
        self.stamp += 1_000_000
        os.utime(self.path, ns=(self.stamp, self.stamp))

    def watcher(self, **options):
        return InstructionFileWatcher(self.path, clock=lambda: self.now, **options)

    def poll(self, watcher):
        self.now += 1.0
        return watcher.poll()

    def test_a_changed_file_gives_its_trimmed_content_once(self):
        watcher = self.watcher()
        self.assertIsNone(self.poll(watcher))  # no file yet
        self.write(f"\n  {JAPANESE}  \r\n")
        self.assertEqual(self.poll(watcher), JAPANESE)
        self.assertIsNone(self.poll(watcher))
        self.write("Open the map")
        self.assertEqual(self.poll(watcher), "Open the map")
        self.assertEqual(watcher.last_instruction, "Open the map")

    def test_blank_writes_and_unchanged_content_are_ignored(self):
        watcher = self.watcher()
        self.write("Follow the marker")
        self.assertEqual(self.poll(watcher), "Follow the marker")
        for blank in ("", "  \n\t\n"):
            self.write(blank)
            self.assertIsNone(self.poll(watcher))
        self.write("Follow the marker\n")  # saved again, same instruction
        self.assertIsNone(self.poll(watcher))
        self.write("Follow the marker now")
        self.assertEqual(self.poll(watcher), "Follow the marker now")

    def test_the_file_is_only_examined_once_per_interval(self):
        watcher = self.watcher(interval=0.25)
        self.write("first")
        with patch.object(Path, "stat", autospec=True, side_effect=Path.stat) as stat:
            self.now = 10.0
            self.assertEqual(watcher.poll(), "first")
            self.write("second")
            self.now = 10.2
            self.assertIsNone(watcher.poll())
            self.assertEqual(stat.call_count, 1)
            self.now = 10.25
            self.assertEqual(watcher.poll(), "second")
        self.assertEqual(InstructionFileWatcher(self.path).interval, 0.25)

    def test_prime_takes_existing_content_as_the_baseline(self):
        self.write("\ufeffStart here")  # a UTF-8 byte order mark is not part of the text
        watcher = self.watcher()
        self.assertEqual(watcher.prime(), "Start here")
        self.assertIsNone(self.poll(watcher))
        self.write("Then go there")
        self.assertEqual(self.poll(watcher), "Then go there")
        self.assertIsNone(InstructionFileWatcher(self.path.with_name("absent.txt")).prime())

    def test_unreadable_or_oversized_content_is_not_an_instruction(self):
        watcher = self.watcher()
        self.write("こんにちは".encode("cp932"))
        self.assertIsNone(self.poll(watcher))
        self.assertIn("UnicodeDecodeError", watcher.last_problem)
        # The file was left unseen, so the same bytes are read again once valid.
        self.path.write_bytes("こんにちは".encode("utf-8"))
        os.utime(self.path, ns=(self.stamp, self.stamp))
        self.write("こんにちは")
        self.assertEqual(self.poll(watcher), "こんにちは")
        self.write("x" * (MAX_INSTRUCTION_CHARS + 1))
        self.assertIsNone(self.poll(watcher))
        self.assertIn("at most", watcher.last_problem)
        self.path.write_bytes(b"x" * 20_000)  # too large to be worth reading
        self.assertIsNone(self.poll(watcher))
        self.assertIn("at most", watcher.last_problem)
        self.write("x" * MAX_INSTRUCTION_CHARS)
        self.assertEqual(len(self.poll(watcher)), MAX_INSTRUCTION_CHARS)

    def test_a_replacement_of_the_same_size_and_time_is_still_seen(self):
        watcher = self.watcher()
        self.write("go left")
        self.assertEqual(self.poll(watcher), "go left")
        before = self.path.stat()
        # Replaced in one step by a file of the same length and the same time,
        # as a tool that keeps timestamps or a coarse file system leaves it.
        replacement = self.path.with_name("instruction.next")
        replacement.write_bytes(b"go east")
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(replacement, self.path)
        after = self.path.stat()
        self.assertEqual((after.st_mtime_ns, after.st_size), (before.st_mtime_ns, before.st_size))
        self.assertEqual(self.poll(watcher), "go east")
        self.assertIsNone(self.poll(watcher))
        # Rewritten in place, again without a visible change of size or time.
        self.path.write_bytes(b"go west")
        os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(self.poll(watcher), "go west")

    def test_text_the_server_would_refuse_is_a_problem_not_an_instruction(self):
        watcher = self.watcher()
        self.write("Follow the marker")
        self.assertEqual(self.poll(watcher), "Follow the marker")
        self.write("<|action_start|>W<|action_end|>")
        self.assertIsNone(self.poll(watcher))
        self.assertIn("<|", watcher.last_problem)
        self.assertIsNone(self.poll(watcher))
        self.assertEqual(watcher.last_instruction, "Follow the marker")
        self.write("Open the map")
        self.assertEqual(self.poll(watcher), "Open the map")
        self.assertIsNone(watcher.last_problem)

    def test_writing_waits_out_a_reader_that_blocks_the_replacement(self):
        failures = [PermissionError("in use"), PermissionError("in use")]
        replace = os.replace

        def busy(source, target):
            if failures:
                raise failures.pop()
            replace(source, target)

        with patch("lumine2_client.steering.os.replace", busy), patch("lumine2_client.steering.time.sleep"):
            write_instruction_file(self.path, "go")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "go\n")
        with patch("lumine2_client.steering.os.replace", side_effect=PermissionError("in use")), \
                patch("lumine2_client.steering.time.sleep"), self.assertRaises(PermissionError):
            write_instruction_file(self.path, "stay")
        self.assertEqual([item.name for item in self.path.parent.iterdir()], ["instruction.txt"])

    def test_write_instruction_file_replaces_the_file_for_a_watcher(self):
        watcher = InstructionFileWatcher(self.path, interval=0)
        self.assertEqual(write_instruction_file(self.path, f"  {CHINESE} "), CHINESE)
        self.assertEqual(self.path.read_text(encoding="utf-8"), CHINESE + "\n")
        self.assertEqual(watcher.poll(), CHINESE)
        self.assertEqual([item.name for item in self.path.parent.iterdir()], ["instruction.txt"])
        with self.assertRaises(ValueError):
            write_instruction_file(self.path, "   ")

    def test_clean_instruction_limits(self):
        self.assertEqual(clean_instruction("  go \n"), "go")
        for bad in ("", " \n", None, 3, "x" * (MAX_INSTRUCTION_CHARS + 1), "go <|action_start|>", "<|"):
            with self.subTest(bad=str(bad)[:8]), self.assertRaises(ValueError):
                clean_instruction(bad)


class LiveSteeringCoordinatorTests(ServerCase):
    def coordinator(self, client, **options):
        options.setdefault("system_prompt", "PROMPT[start]")
        options.setdefault("rebuild_prompt", lambda instruction: f"PROMPT[{instruction}]")
        return LiveSteeringCoordinator(client, "start", **options)

    def ready(self, server):
        client = self.connect(server)
        client.get_health()
        return client

    def test_a_control_plane_update_keeps_the_system_prompt(self):
        server = self.serve()
        steering = self.coordinator(self.ready(server))
        event = steering.apply_instruction(f" {JAPANESE} ", source="web_hud")
        self.assertEqual((event["applied"], event["mode"], event["instruction_version"]),
                         (True, "control_plane", 1))
        self.assertEqual(event["previous_instruction"], "start")
        self.assertEqual(steering.request_context(), (JAPANESE, "PROMPT[start]"))
        self.assertEqual(server.bodies("/v1/control/instruction"),
                         [{"instruction": JAPANESE, "source": "web_hud", "force_thinking": True,
                           "reset_session": False}])
        self.assertEqual(steering.drain_events(), [event])
        self.assertEqual(steering.drain_events(), [])
        self.assertEqual(steering.snapshot()["history"], ["start", JAPANESE])
        self.assertIn("server memory kept", describe_event(event))
        self.assertIn(JAPANESE, describe_event(event))

    def test_a_session_reset_update_also_rebuilds_the_prompt(self):
        server = self.serve()
        steering = self.coordinator(self.ready(server))
        steering.apply_instruction("fresh start", reset_session=True, force_thinking=False)
        self.assertEqual(steering.request_context(), ("fresh start", "PROMPT[fresh start]"))
        self.assertIs(server.bodies("/v1/control/instruction")[0]["reset_session"], True)

    def test_a_legacy_server_falls_back_to_rebuilding_the_prompt(self):
        server = self.serve(legacy=True)
        steering = self.coordinator(self.ready(server))
        self.assertIs(steering.control_plane, False)
        event = steering.apply_instruction(CHINESE, source="instruction_file")
        self.assertEqual((event["applied"], event["mode"]), (True, "prompt_rebuild"))
        self.assertEqual(steering.request_context(), (CHINESE, f"PROMPT[{CHINESE}]"))
        self.assertNotIn(("POST", "/v1/control/instruction"), server.paths())
        self.assertIn("system prompt rebuilt", describe_event(event))

    def test_a_404_from_an_advertised_control_plane_falls_back_too(self):
        server = self.serve()
        client = self.ready(server)
        steering = self.coordinator(client)
        server.legacy = True  # e.g. a proxy that does not forward /v1/control/*
        event = steering.apply_instruction("turn left")
        self.assertEqual((event["applied"], event["mode"]), (True, "prompt_rebuild"))
        self.assertEqual(steering.system_prompt, "PROMPT[turn left]")
        self.assertIs(client.server_control_plane, False)
        steering.apply_instruction("turn right")
        self.assertEqual(server.paths().count(("POST", "/v1/control/instruction")), 1)

    def test_a_failed_update_changes_nothing_and_says_so(self):
        server = self.serve()
        steering = self.coordinator(self.ready(server))
        server.fail_with = (500, "planner crashed")
        event = steering.apply_instruction("turn left")
        self.assertIs(event["applied"], False)
        self.assertIn("planner crashed", event["error"])
        self.assertEqual(steering.request_context(), ("start", "PROMPT[start]"))
        self.assertIn("NOT applied", describe_event(event))
        with self.assertRaises(ValueError):
            steering.apply_instruction("  ")
        legacy = LiveSteeringCoordinator(self.ready(self.serve(legacy=True)), "start", system_prompt="P")
        event = legacy.apply_instruction("turn left")
        self.assertIs(event["applied"], False)
        self.assertIn("no prompt template", event["error"])

    def test_a_template_error_does_not_replace_the_instruction(self):
        def rebuild(_):
            raise ValueError("template is missing <instruction>")

        steering = self.coordinator(self.ready(self.serve(legacy=True)), rebuild_prompt=rebuild)
        event = steering.apply_instruction("turn left")
        self.assertIs(event["applied"], False)
        self.assertEqual(steering.current_instruction, "start")

    def test_the_first_server_state_is_a_baseline_and_later_versions_are_adopted(self):
        steering = self.coordinator(SimpleNamespace(server_control_plane=True))
        steering.observe_control({"instruction_version": 7, "active_instruction": "left over", "paused": False})
        self.assertEqual(steering.current_instruction, "start")
        self.assertEqual(steering.drain_events(), [])
        steering.observe_control({"instruction_version": 6, "active_instruction": "older", "paused": False})
        self.assertEqual(steering.current_instruction, "start")
        update = {"instruction_version": 8, "active_instruction": f" {JAPANESE} ", "paused": False,
                  "instruction_source": "external"}
        steering.observe_control(update)
        steering.observe_control(update)
        self.assertEqual(steering.request_context(), (JAPANESE, "PROMPT[start]"))
        (event,) = steering.drain_events()
        self.assertEqual((event["mode"], event["source"], event["instruction_version"]),
                         ("server_observed", "external", 8))
        self.assertIn("changed on the server", describe_event(event))
        for ignored in (None, "text", {"instruction_version": "9", "active_instruction": "x"},
                        {"instruction_version": True, "active_instruction": "x"},
                        {"instruction_version": 9, "active_instruction": "  "},
                        {"instruction_version": 10, "active_instruction": None}):
            steering.observe_control(ignored)
        self.assertEqual(steering.current_instruction, JAPANESE)

    def test_a_reply_older_than_a_local_update_does_not_revert_it(self):
        server = self.serve()
        client = self.ready(server)
        steering = self.coordinator(client)
        steering.observe_control({"instruction_version": 0, "active_instruction": None, "paused": False})
        steering.apply_instruction("turn left")
        steering.observe_control({"instruction_version": 0, "active_instruction": "before", "paused": False})
        self.assertEqual(steering.current_instruction, "turn left")
        steering.observe_control({"instruction_version": 1, "active_instruction": "turn left", "paused": False})
        self.assertEqual(len(steering.drain_events()), 1)

    def test_pause_and_resume_through_the_server(self):
        server = self.serve()
        steering = self.coordinator(self.ready(server))
        self.assertIs(steering.paused, False)
        self.assertIs(steering.pause(source="web_hud")["paused"], True)
        self.assertIs(steering.paused, True)
        self.assertIs(steering.snapshot()["local_paused"], False)
        self.assertIs(steering.resume(force_thinking=True)["paused"], False)
        self.assertIs(steering.paused, False)
        self.assertEqual(server.bodies("/v1/control/resume"), [{"force_thinking": True}])
        self.assertEqual([event["type"] for event in steering.drain_events()], ["pause", "resume"])

    def test_pause_and_resume_locally_on_a_legacy_server(self):
        server = self.serve(legacy=True)
        steering = self.coordinator(self.ready(server))
        self.assertIsNone(steering.pause(source="web_hud"))
        steering.pause()
        self.assertIs(steering.paused, True)
        self.assertIs(steering.snapshot()["local_paused"], True)
        self.assertIsNone(steering.resume())
        self.assertIs(steering.paused, False)
        events = steering.drain_events()
        self.assertEqual([(event["type"], event["source"]) for event in events],
                         [("pause", "web_hud"), ("resume", "client")])
        self.assertEqual(describe_event(events[0]), "[Steering] Paused by web_hud.")
        self.assertEqual([path for _, path in server.paths() if "control" in path], [])

    def test_a_reply_in_flight_across_a_pause_does_not_resume_the_agent(self):
        server = self.serve()
        client = self.ready(server)
        client.server_reasoning = False
        steering = self.coordinator(client)
        gate = server.hold("/v1/chat/completions")
        worker = self.in_flight(gate, lambda: client.complete(FRAME))  # replies "not paused"
        self.assertIs(steering.pause(source="web_hud")["paused"], True)
        self.deliver(gate, worker)
        steering.observe_completion(client.last_control_state)  # what the loop does on every pass
        self.assertIs(steering.paused, True)
        # The loop may have picked the reply up just before the pause was answered.
        before_pause = ControlState({"instruction_version": 0, "paused": False}, 0)
        steering.observe_completion(before_pause)
        steering.observe_control(before_pause)
        self.assertIs(steering.paused, True)
        self.assertEqual([event["type"] for event in steering.drain_events()], ["pause"])
        # A request that began after the pause is believed: another tool resumed the agent.
        steering.observe_control(ControlState({"instruction_version": 0, "paused": False}, client.control_sequence))
        self.assertIs(steering.paused, False)

    def test_a_poll_in_flight_across_a_resume_does_not_pause_again(self):
        server = self.serve()
        client = self.ready(server)
        steering = self.coordinator(client)
        steering.pause()
        gate = server.hold("/v1/control/state")
        worker = self.in_flight(gate, steering.process_pending)  # the poll replies "paused"
        self.assertIs(steering.resume()["paused"], False)
        self.deliver(gate, worker)
        self.assertEqual(server.paths().count(("GET", "/v1/control/state")), 1)
        self.assertIs(steering.paused, False)
        self.assertEqual([event["type"] for event in steering.drain_events()], ["pause", "resume"])

    def test_a_late_reply_to_an_earlier_write_does_not_undo_a_resume(self):
        server = self.serve()
        client = self.ready(server)
        client.server_reasoning = False
        steering = self.coordinator(client)
        server.state["paused"] = True  # paused by another tool; this client has not heard yet
        gate = server.hold("/v1/control/planner")
        # A planner change from the HUD, answered "paused" but delivered late.
        worker = self.in_flight(gate, lambda: client.update_planner_config(enabled=True))
        steering.apply_instruction("turn left")
        self.assertIs(steering.paused, True)  # the update's own reply reported the pause
        steering.resume()
        self.deliver(gate, worker)
        self.assertIs(client.last_control_state["paused"], True)
        steering.observe_completion(client.last_control_state)
        self.assertIs(steering.paused, False)

    def test_the_steering_generation_advances_with_every_pause_resume_and_instruction(self):
        server = self.serve()
        steering = self.coordinator(self.ready(server))
        seen = [steering.steering_generation]

        def after(change, *args, **kwargs):
            change(*args, **kwargs)
            seen.append(steering.steering_generation)

        after(steering.pause)
        after(steering.pause)  # already paused: nothing new to discard
        after(steering.resume)
        after(steering.resume)
        after(steering.apply_instruction, "turn left")
        server.fail_with = (500, "busy")
        after(steering.apply_instruction, "turn right")  # not applied
        server.fail_with = None
        after(steering.observe_control, {"instruction_version": 1, "active_instruction": "turn left",
                                         "paused": False})
        after(steering.observe_control, {"instruction_version": 9, "active_instruction": "from another tool",
                                         "paused": False})
        after(steering.observe_control, {"instruction_version": 9, "paused": True})
        self.assertEqual(seen, [0, 1, 1, 2, 2, 3, 3, 3, 4, 5])
        legacy = self.coordinator(self.ready(self.serve(legacy=True)))
        legacy.pause()
        legacy.pause()
        legacy.resume()
        legacy.apply_instruction("turn left")
        self.assertEqual(legacy.steering_generation, 3)

    def test_a_server_side_pause_is_polled_until_it_ends(self):
        server = self.serve()
        client = self.ready(server)
        now = [100.0]
        steering = self.coordinator(client, clock=lambda: now[0])
        steering.process_pending()
        self.assertNotIn(("GET", "/v1/control/state"), server.paths())  # not paused: no polling
        server.state["paused"] = True
        steering.observe_control({"instruction_version": 0, "paused": True})  # piggybacked on a completion
        self.assertIs(steering.paused, True)
        steering.process_pending()
        steering.process_pending()  # within the poll interval
        self.assertEqual(server.paths().count(("GET", "/v1/control/state")), 1)
        self.assertIs(steering.paused, True)
        server.state["paused"] = False
        now[0] += 1.0
        steering.process_pending()
        self.assertIs(steering.paused, False)
        self.assertEqual([(event["type"], event["source"]) for event in steering.drain_events()],
                         [("pause", "server"), ("resume", "server")])

    def test_file_instructions_are_applied_and_retried_after_a_server_error(self):
        server = self.serve()
        client = self.ready(server)
        now = [0.0]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "instruction.txt"
            watcher = InstructionFileWatcher(path, interval=0, clock=lambda: now[0])
            steering = self.coordinator(client, watcher=watcher, clock=lambda: now[0])
            steering.process_pending()
            server.fail_with = (503, "busy")
            write_instruction_file(path, JAPANESE)
            steering.process_pending()
            self.assertEqual(steering.current_instruction, "start")
            steering.process_pending()  # too early to retry
            self.assertEqual(server.paths().count(("POST", "/v1/control/instruction")), 1)
            server.fail_with = None
            now[0] += 5.0
            steering.process_pending()
            self.assertEqual(steering.current_instruction, JAPANESE)
            now[0] += 5.0
            steering.process_pending()
            self.assertEqual(server.paths().count(("POST", "/v1/control/instruction")), 2)
        events = steering.drain_events()
        self.assertEqual([(event["applied"], event["source"]) for event in events],
                         [(False, "instruction_file"), (True, "instruction_file")])

    def watched(self, server):
        """A coordinator watching a file, with a clock the test moves."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "instruction.txt"
        now = [0.0]
        watcher = InstructionFileWatcher(path, interval=0, clock=lambda: now[0])
        steering = self.coordinator(self.ready(server), watcher=watcher, clock=lambda: now[0])
        steering.process_pending()

        def rounds(count=4):
            for _ in range(count):
                steering.process_pending()
                now[0] += 5.0

        return steering, path, rounds

    def sent(self, server):
        return [body["instruction"] for body in server.bodies("/v1/control/instruction")]

    def test_a_refused_file_instruction_is_reported_once_and_never_sent_again(self):
        server = self.serve()
        steering, path, rounds = self.watched(server)
        for status in (400, 401, 403, 422):
            with self.subTest(status=status):
                server.fail_with = (status, "Invalid instruction")
                text = f"refused with {status}"
                write_instruction_file(path, text)
                rounds()
                self.assertEqual(self.sent(server).count(text), 1)
                (event,) = steering.drain_events()
                self.assertEqual((event["applied"], event["retryable"], event["will_retry"], event["instruction"]),
                                 (False, False, False, text))
                line = describe_event(event)
                self.assertIn("will not be tried again", line)
                self.assertIn(f"HTTP {status}", line)
        self.assertEqual(steering.current_instruction, "start")
        # The next instruction saved to the file is taken as usual.
        server.fail_with = None
        write_instruction_file(path, "Open the map")
        rounds()
        self.assertEqual(steering.current_instruction, "Open the map")
        self.assertEqual(self.sent(server).count("Open the map"), 1)

    def test_only_failures_that_may_pass_are_sent_again(self):
        server = self.serve()
        steering, path, rounds = self.watched(server)
        for status in (408, 429, 500, 503):
            with self.subTest(status=status):
                server.fail_with = (status, "busy")
                text = f"busy with {status}"
                write_instruction_file(path, text)
                rounds(3)
                self.assertEqual(self.sent(server).count(text), 3)
                events = steering.drain_events()
                self.assertEqual([(event["retryable"], event["will_retry"]) for event in events], [(True, True)] * 3)
                self.assertIn("trying again in 2s", describe_event(events[0]))
        server.fail_with = None
        rounds(2)
        self.assertEqual(steering.current_instruction, "busy with 503")
        self.assertEqual(self.sent(server).count("busy with 503"), 4)
        # A failed update from the HUD is the HUD's to send again, not the watcher's.
        server.fail_with = (503, "busy")
        event = steering.apply_instruction("from the HUD", source="web_hud")
        self.assertEqual((event["retryable"], event["will_retry"]), (True, False))
        rounds()
        self.assertEqual(self.sent(server).count("from the HUD"), 1)

    def test_special_tokens_in_the_file_never_reach_the_server(self):
        server = self.serve()
        steering, path, rounds = self.watched(server)
        path.write_text("<|action_start|>W<|action_end|>\n", encoding="utf-8")
        rounds()
        self.assertEqual(self.sent(server), [])
        (event,) = steering.drain_events()
        self.assertEqual((event["applied"], event["retryable"], event["source"], event["instruction"]),
                         (False, False, "instruction_file", None))
        self.assertIn("<|", describe_event(event))
        self.assertIn("will not be tried again", describe_event(event))
        self.assertEqual(steering.current_instruction, "start")
        with self.assertRaises(ValueError):
            steering.apply_instruction("go <|action_start|>")
        self.assertEqual(self.sent(server), [])

    def test_a_newer_instruction_cancels_the_one_waiting_to_be_sent_again(self):
        server = self.serve()
        steering, path, rounds = self.watched(server)
        server.fail_with = (503, "busy")
        write_instruction_file(path, "from the file")
        steering.process_pending()  # failed; due again in two seconds
        server.fail_with = None
        steering.apply_instruction("from the HUD", source="web_hud")
        rounds()
        self.assertEqual(steering.current_instruction, "from the HUD")
        self.assertEqual(self.sent(server), ["from the file", "from the HUD"])
        # An instruction set by another tool supersedes it as well.
        server.fail_with = (503, "busy")
        write_instruction_file(path, "from the file again")
        steering.process_pending()
        server.fail_with = None
        steering.observe_control({"instruction_version": 99, "active_instruction": "from another tool",
                                  "paused": False})
        rounds()
        self.assertEqual(steering.current_instruction, "from another tool")
        self.assertEqual(self.sent(server), ["from the file", "from the HUD", "from the file again"])
        # So does new file content, even content that cannot be used.
        server.fail_with = (503, "busy")
        write_instruction_file(path, "third from the file")
        steering.process_pending()
        server.fail_with = None
        path.write_text("<|nonsense|>", encoding="utf-8")
        rounds()
        self.assertEqual(self.sent(server).count("third from the file"), 1)
        self.assertEqual(steering.current_instruction, "from another tool")

    def test_the_background_thread_applies_a_file_change(self):
        server = self.serve()
        client = self.ready(server)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "instruction.txt"
            write_instruction_file(path, "start")
            watcher = InstructionFileWatcher(path, interval=0.01)
            watcher.prime()
            steering = self.coordinator(client, watcher=watcher).start(interval=0.01)
            self.addCleanup(steering.stop)
            self.assertIs(steering.start(), steering)
            write_instruction_file(path, "Climb the tower")
            deadline = time.monotonic() + 5
            while steering.current_instruction != "Climb the tower" and time.monotonic() < deadline:
                time.sleep(0.01)
            steering.stop()
        self.assertEqual(steering.current_instruction, "Climb the tower")
        self.assertEqual(server.bodies("/v1/control/instruction"),
                         [{"instruction": "Climb the tower", "source": "instruction_file",
                           "force_thinking": True, "reset_session": False}])

    def test_a_session_reset_puts_the_live_instruction_into_the_prompt(self):
        server = self.serve()
        client = self.ready(server)
        steering = self.coordinator(client)
        steering.apply_instruction("turn left")
        self.assertEqual(steering.system_prompt, "PROMPT[start]")
        steering.on_session_reset()
        self.assertEqual(steering.request_context(), ("turn left", "PROMPT[turn left]"))
        # Versions may start over after a reset; the next state is a new baseline.
        steering.observe_control({"instruction_version": 0, "active_instruction": None, "paused": False})
        steering.observe_control({"instruction_version": 1, "active_instruction": "from outside"})
        self.assertEqual(steering.current_instruction, "from outside")

    def test_a_completion_state_counts_once_however_often_the_loop_offers_it(self):
        steering = self.coordinator(SimpleNamespace(server_control_plane=True))
        before_resume = {"instruction_version": 0, "paused": True}
        steering.observe_completion(before_resume)
        self.assertIs(steering.paused, True)
        steering.observe_control({"instruction_version": 0, "paused": False})  # polled: resumed
        steering.observe_completion(before_resume)
        self.assertIs(steering.paused, False)
        steering.observe_completion(None)
        steering.observe_completion({"instruction_version": 0, "paused": True})
        self.assertIs(steering.paused, True)

    def test_summarize_state_reads_full_states_completions_and_health(self):
        server = self.serve(engine_backend="hybrid")
        client = self.ready(server)
        client.update_planner_config(enabled=True, preset="muse_glimmer_1_5", trigger_now=True)
        summary = summarize_state(client.update_instruction(JAPANESE, source="external"))
        self.assertEqual((summary["engine_backend"], summary["instruction"], summary["instruction_version"],
                          summary["instruction_source"]), ("hybrid", JAPANESE, 1, "external"))
        self.assertEqual((summary["planner"]["enabled"], summary["planner"]["preset"],
                          summary["planner"]["subgoal"]), (True, "muse_glimmer_1_5", "sub-goal 1"))
        self.assertEqual(summary["stuck_detector"],
                         {"is_stuck": False, "stagnant_steps": 0, "repeat_ratio": 0.12})
        self.assertEqual(summary["history"], [JAPANESE])
        health = summarize_state(client.get_health())
        self.assertEqual((health["instruction"], health["planner"]["enabled"], health["planner"]["preset"],
                          health["planner"]["subgoal"], health["stuck_detector"]),
                         (JAPANESE, True, "muse_glimmer_1_5", "sub-goal 1", None))
        empty = summarize_state(None)
        self.assertIsNone(empty["instruction"])
        self.assertEqual(empty["history"], [])
        # A server without a local runtime: the fields are there and empty.
        for planner in (summary["planner"], health["planner"], empty["planner"]):
            self.assertEqual((planner["runtime"], planner["game_vram_reserve_mib"], planner["ctx_len"],
                              planner["runtime_status"]), (None, None, None, None))

    def test_summarize_state_reads_the_local_runtime_status(self):
        server = self.serve(engine_backend="hybrid", local_runtime=True)
        client = self.ready(server)
        expected = {key: RUNTIME_STATUS[key] for key in RUNTIME_STATUS_FIELDS}
        self.assertEqual(set(RUNTIME_STATUS) - set(RUNTIME_STATUS_FIELDS), {"pid", "listen_url"})
        planner = summarize_state(client.get_control_state())["planner"]
        self.assertEqual((planner["runtime"], planner["game_vram_reserve_mib"], planner["ctx_len"]),
                         ("auto", 10240, 16384))
        self.assertEqual(planner["runtime_status"], expected)
        self.assertEqual(summarize_runtime_status(RUNTIME_STATUS), expected)
        # GET /v1/control/planner may answer with the planner alone.
        self.assertEqual(summarize_state({"planner": server.state["planner"]})["planner"]["runtime_status"],
                         expected)
        # /health carries the same object at its top level, and no planner settings.
        health = summarize_state(client.get_health())["planner"]
        self.assertEqual((health["runtime_status"], health["runtime"], health["game_vram_reserve_mib"]),
                         (expected, None, None))
        # The short control object of a completion has neither.
        client.complete(FRAME)
        self.assertIsNone(summarize_state(client.last_control_state)["planner"]["runtime_status"])
        # A status with fields missing, an error, and things that are no status at all.
        partial = summarize_runtime_status({"state": "error", "last_error": "CUDA out of memory", "new_field": 1})
        self.assertEqual((partial["state"], partial["last_error"], partial["model_file"], partial["vram_budget_mib"]),
                         ("error", "CUDA out of memory", None, None))
        self.assertNotIn("new_field", partial)
        for nothing in (None, "ready", 3, ["ready"]):
            self.assertIsNone(summarize_runtime_status(nothing))
            self.assertIsNone(summarize_state({"planner": {"runtime_status": nothing}})["planner"]["runtime_status"])


class FakeGame:
    """The parts of the game environment the evaluation loop touches."""

    action_duration = 0.0

    def __init__(self):
        self.stop_event = threading.Event()
        self.active_keys = set()
        self.released = []
        self.steps = 0
        self.closed = False

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt

    _check_realtime_input = _check_stop

    def _wait(self, seconds):
        if self.stop_event.wait(max(0, seconds)):
            raise KeyboardInterrupt

    def reset(self):
        pass

    def observe(self):
        return np.zeros((36, 64, 3), dtype=np.uint8), {"frame_id": self.steps}

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        self.steps += 1
        for _, keys in action:
            self.active_keys |= set(keys)
        on_batch_complete()

    def _release_keys(self, keys):
        if keys:
            self.released.append(set(keys))
        self.active_keys -= set(keys)

    def _execute_no_op_action(self):
        self._release_keys(set(self.active_keys))

    def close(self):
        self.closed = True


class FakeModel:
    """A model client whose replies and control state are scripted by a test."""

    mode = "instant"
    last_reasoning_context = None
    last_request_timing = None
    server_control_plane = False
    engine_backend = None
    HOLD_W = ("<|action_start|>0 0 0<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_sep|>W"
              "<|action_sep|>W<|action_sep|>W<|action_end|>")

    def __init__(self, on_complete):
        self.on_complete = on_complete
        self.last_control_state = None
        self.calls = []

    def reset(self):
        pass

    def complete(self, messages, *, observation_index=None):
        self.calls.append(messages[0]["content"])
        self.on_complete(len(self.calls))
        return self.HOLD_W


class RunLoopSteeringTests(unittest.TestCase):
    def run_loop(self, game, model, steering):
        args = SimpleNamespace(instruction="start", max_steps=0, handoff_release_keys=frozenset({"w"}),
                               action_profile={}, user_mouse_pause_ms=0.0)
        log = io.StringIO()
        watchdog = threading.Timer(20, game.stop_event.set)
        watchdog.start()
        self.addCleanup(watchdog.cancel)
        with redirect_stdout(io.StringIO()) as printed, self.assertRaises(KeyboardInterrupt):
            run_loop(game, model, args, log, system_prompt="PROMPT[start]", steering=steering)
        self.assertTrue(watchdog.is_alive(), "the loop did not finish on its own")
        return [json.loads(line) for line in log.getvalue().splitlines()], printed.getvalue()

    def test_a_new_instruction_reaches_the_next_request_and_the_step_record(self):
        game = FakeGame()

        def on_complete(count):
            if count == 2:
                steering.apply_instruction(JAPANESE, source="web_hud")
            if count == 5:
                game.stop_event.set()

        model = FakeModel(on_complete)
        steering = LiveSteeringCoordinator(model, "start", system_prompt="PROMPT[start]",
                                           rebuild_prompt=lambda instruction: f"PROMPT[{instruction}]")
        records, printed = self.run_loop(game, model, steering)
        self.assertEqual(model.calls[:2], ["PROMPT[start]", "PROMPT[start]"])
        self.assertEqual(model.calls[-1], f"PROMPT[{JAPANESE}]")
        self.assertIn(f"[Steering] Instruction from web_hud (legacy server, system prompt rebuilt): {JAPANESE}",
                      printed)
        marked = [record for record in records if "steering_events" in record]
        self.assertEqual(len(marked), 1)
        (event,) = marked[0]["steering_events"]
        self.assertEqual((event["type"], event["instruction"], event["source"], event["mode"]),
                         ("instruction_update", JAPANESE, "web_hud", "prompt_rebuild"))
        self.assertEqual(marked[0]["instruction"], JAPANESE)
        self.assertEqual(records[0]["instruction"], "start")
        self.assertIsNone(steering._thread)  # the loop stops the steering thread it started

    def test_a_pause_releases_held_keys_and_keeps_the_game_open_until_resume(self):
        game = FakeGame()
        observed = {}

        def on_complete(count):
            if count == 2:
                model.last_control_state = {"instruction_version": 0, "paused": True}
            if count == 3:
                observed["keys_at_resume"] = set(game.active_keys)
                observed["released"] = list(game.released)
            if count == 5:
                game.stop_event.set()

        model = FakeModel(on_complete)
        polls = []

        def get_control_state():
            polls.append(time.monotonic())
            return {"instruction_version": 0, "paused": len(polls) < 3}

        model.server_control_plane = True
        model.get_control_state = get_control_state
        steering = LiveSteeringCoordinator(model, "start", system_prompt="PROMPT[start]")
        with patch("lumine2_client.steering.PAUSE_POLL_INTERVAL", 0.05):
            records, printed = self.run_loop(game, model, steering)
        self.assertEqual(len(polls), 3)  # asked only while paused, not after the resume
        self.assertEqual(observed["keys_at_resume"], set())
        self.assertIn({"w"}, observed["released"])
        self.assertFalse(game.closed)
        self.assertEqual(len(model.calls), 5)
        self.assertLess(printed.index("[Paused: live steering]"), printed.index("[Resumed: live steering]"))
        self.assertIn("[Steering] Paused by server.", printed)
        self.assertIn("discarded", {record["action_status"] for record in records})
        events = [event["type"] for record in records for event in record.get("steering_events", [])]
        self.assertEqual(events, ["pause", "resume"])

    def steered(self, on_complete, game=None):
        game = game or FakeGame()
        model = FakeModel(lambda count: on_complete(count, game, steering))
        steering = LiveSteeringCoordinator(model, "start", system_prompt="PROMPT[start]",
                                           rebuild_prompt=lambda instruction: f"PROMPT[{instruction}]")
        records, _ = self.run_loop(game, model, steering)
        return game, {record["observation_index"]: record for record in records}

    def test_a_reply_inferred_before_a_new_instruction_is_never_executed(self):
        def on_complete(count, game, steering):
            if count == 2:
                # Lands while the second request is in flight: its frame and
                # its reply belong to the old instruction.
                steering.apply_instruction(JAPANESE, source="web_hud")
            if count == 6:
                game.stop_event.set()

        game, records = self.steered(on_complete)
        self.assertEqual((records[0]["action_status"], records[0]["instruction"]), ("executed", "start"))
        self.assertEqual((records[1]["action_status"], records[1]["discard_reason"], records[1]["instruction"]),
                         ("discarded", "steering_generation", "start"))
        self.assertNotIn("action_started_at_unix", records[1])
        # The next action comes from a frame taken after the update.
        self.assertEqual((records[2]["action_status"], records[2]["instruction"]), ("executed", JAPANESE))
        self.assertNotIn("discard_reason", records[2])

    def test_a_reply_inferred_before_a_pause_is_not_executed_after_the_resume(self):
        def on_complete(count, game, steering):
            if count == 2:
                # Paused and resumed again before the reply arrives. The loop
                # is running when it does, and must still not act on it.
                steering.pause(source="web_hud")
                steering.resume(source="web_hud")
            if count == 6:
                game.stop_event.set()

        game, records = self.steered(on_complete)
        self.assertEqual(records[0]["action_status"], "executed")
        self.assertEqual((records[1]["action_status"], records[1]["discard_reason"]),
                         ("discarded", "steering_generation"))
        self.assertNotIn("action_started_at_unix", records[1])
        self.assertEqual(records[2]["action_status"], "executed")
        self.assertGreater(records[2]["request_queued_at_unix"], records[1]["response_received_at_unix"])

    def test_an_action_waiting_behind_a_running_batch_is_dropped_by_a_new_instruction(self):
        class SlowFirstBatch(FakeGame):
            started = threading.Event()
            finish = threading.Event()

            def step(self, action, **hooks):
                if self.steps == 0:
                    self.started.set()
                    self.finish.wait(10)
                super().step(action, **hooks)

        second_reply = threading.Event()
        passes = [0]
        director = []

        def direct(steering):
            # The second reply has arrived while the first batch still runs.
            # Give the loop a few passes to queue it behind that batch.
            second_reply.wait(10)
            target = passes[0] + 4
            deadline = time.monotonic() + 10
            while passes[0] < target and time.monotonic() < deadline:
                time.sleep(0.005)
            steering.apply_instruction(JAPANESE, source="web_hud")
            SlowFirstBatch.finish.set()

        def on_complete(count, game, steering):
            if count == 1:
                drain = steering.drain_events

                def counted():
                    passes[0] += 1
                    return drain()

                steering.drain_events = counted
                director.append(threading.Thread(target=direct, args=(steering,), daemon=True))
                director[0].start()
            if count == 2:
                SlowFirstBatch.started.wait(10)
                second_reply.set()
            if count == 6:
                game.stop_event.set()

        game, records = self.steered(on_complete, SlowFirstBatch())
        director[0].join(10)
        self.assertEqual(records[0]["action_status"], "executed")
        self.assertEqual((records[1]["action_status"], records[1]["discard_reason"]),
                         ("discarded", "steering_generation"))
        self.assertNotIn("action_started_at_unix", records[1])
        self.assertEqual((records[2]["action_status"], records[2]["instruction"]), ("executed", JAPANESE))

    def test_an_obsolete_batch_keeps_no_input_for_its_successor(self):
        class HandoffGame(FakeGame):
            def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
                self.active_keys.add("shift")
                on_batch_complete()
                self.kept = keep_inputs()
                if not self.kept:
                    self._execute_no_op_action()

        successor = Future()
        successor.set_result(("", [((0, 0, 0), ["shift"])], {}))
        batch = [((0, 0, 0), ["shift"])]

        def execute(obsolete):
            game, timing = HandoffGame(), {}
            _execute_batch(game, batch, timing, frozenset({"w"}), successor, obsolete=obsolete)
            return game, timing

        game, timing = execute(lambda: False)
        self.assertEqual((game.kept, game.active_keys), (True, {"shift"}))
        self.assertNotIn("action_handoff_invalidated", timing)
        game, timing = execute(lambda: True)
        self.assertEqual((game.kept, game.active_keys, game.released), (False, set(), [{"shift"}]))
        self.assertEqual(timing["action_handoff_invalidated"], "steering_generation")
        # The change arrives while the handoff waits for the successor.
        answers = iter([False, True])
        game, timing = execute(lambda: next(answers))
        self.assertEqual((game.kept, game.active_keys), (False, set()))
        self.assertEqual(timing["action_handoff_invalidated"], "steering_generation")

    def test_without_steering_options_the_loop_runs_as_before(self):
        game = FakeGame()
        model = FakeModel(lambda count: count == 3 and game.stop_event.set())
        records, printed = self.run_loop(game, model, None)
        self.assertEqual(set(model.calls), {"PROMPT[start]"})
        self.assertNotIn("[Steering]", printed)
        self.assertFalse(any("steering_events" in record for record in records))


class CommandLineTests(ServerCase):
    GAME = ["--game", "genshin_impact_cn"]

    def refused(self, *arguments):
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            cli.parse_args([*self.GAME, *arguments])
        return errors.getvalue()

    def test_steering_options_and_their_defaults(self):
        args = cli.parse_args(self.GAME)
        self.assertEqual((args.instruction_file, args.web_hud, args.hud_host, args.hud_port),
                         (None, False, "127.0.0.1", 8765))
        self.assertEqual(cli.planner_settings(args), {})
        args = cli.parse_args([*self.GAME, "--instruction-file", "goal.txt", "--web-hud", "--hud-port", "9000",
                               "--hud-host", "0.0.0.0", "--planner-preset", "muse_glimmer_1_5",
                               "--planner-api-url", " http://127.0.0.1:8080/v1/chat/completions ",
                               "--planner-model", "meta-models/Muse-Glimmer-1.5-30B",
                               "--planner-reasoning-strength", "xhigh"])
        self.assertEqual((args.instruction_file, args.web_hud, args.hud_host, args.hud_port),
                         (Path("goal.txt"), True, "0.0.0.0", 9000))
        self.assertEqual(cli.planner_settings(args), {
            "enabled": True, "preset": "muse_glimmer_1_5",
            "api_url": "http://127.0.0.1:8080/v1/chat/completions",
            "model": "meta-models/Muse-Glimmer-1.5-30B", "reasoning_strength": "xhigh"})
        self.assertEqual((cli.PLANNER_PRESETS, cli.REASONING_STRENGTHS, cli.DEFAULT_HUD_PORT),
                         (PLANNER_PRESETS, REASONING_STRENGTHS, 8765))
        self.assertEqual((cli.PLANNER_RUNTIMES, cli.GAME_VRAM_RESERVE_MIB_RANGE, cli.PLANNER_CTX_LEN_RANGE,
                          cli.DEFAULT_GAME_VRAM_RESERVE_MIB),
                         (client_module.PLANNER_RUNTIMES, client_module.GAME_VRAM_RESERVE_MIB_RANGE,
                          client_module.PLANNER_CTX_LEN_RANGE, client_module.DEFAULT_GAME_VRAM_RESERVE_MIB))

    def test_local_runtime_options_and_their_defaults(self):
        args = cli.parse_args(self.GAME)
        self.assertEqual((args.planner_runtime, args.game_vram_reserve_mib, args.planner_ctx_len),
                         (None, None, None))
        args = cli.parse_args([*self.GAME, "--planner-preset", "qwen4", "--planner-runtime", "local_llamacpp",
                               "--game-vram-reserve-mib", "12288", "--planner-ctx-len", "32768"])
        self.assertEqual(cli.planner_settings(args), {
            "enabled": True, "preset": "qwen4", "runtime": "local_llamacpp", "game_vram_reserve_mib": 12288,
            "ctx_len": 32768})
        # The memory budget alone says how a local model is run; it does not switch the planner on.
        for arguments, fields in ((["--game-vram-reserve-mib", "0"], {"game_vram_reserve_mib": 0}),
                                  (["--game-vram-reserve-mib", "28672"], {"game_vram_reserve_mib": 28672}),
                                  (["--planner-ctx-len", "2048"], {"ctx_len": 2048}),
                                  (["--planner-ctx-len", "1048576"], {"ctx_len": 1048576}),
                                  (["--planner-runtime", "auto"], {"runtime": "auto"}),
                                  (["--planner-runtime", "external"], {"runtime": "external"})):
            with self.subTest(arguments=arguments):
                self.assertEqual(cli.planner_settings(cli.parse_args([*self.GAME, *arguments])), fields)

    def test_invalid_local_runtime_options_are_refused(self):
        for arguments, message in ((["--planner-runtime", "cloud"], "--planner-runtime"),
                                   (["--game-vram-reserve-mib", "-1"], "--game-vram-reserve-mib must be between 0 and 28672"),
                                   (["--game-vram-reserve-mib", "28673"], "--game-vram-reserve-mib must be between"),
                                   (["--game-vram-reserve-mib", "10GiB"], "--game-vram-reserve-mib"),
                                   (["--game-vram-reserve-mib", "10240.5"], "--game-vram-reserve-mib"),
                                   (["--planner-ctx-len", "2047"], "--planner-ctx-len must be between 2048 and 1048576"),
                                   (["--planner-ctx-len", "1048577"], "--planner-ctx-len must be between"),
                                   (["--planner-ctx-len", "16k"], "--planner-ctx-len")):
            with self.subTest(arguments=arguments):
                self.assertIn(message, self.refused(*arguments))

    def test_local_runtime_options_configure_the_server_and_print_its_runtime(self):
        server = self.serve(engine_backend="hybrid", local_runtime=True)
        client = self.connect(server)
        client.get_health()
        args = cli.parse_args([*self.GAME, "--planner-preset", "muse_glimmer_1_5", "--planner-runtime", "auto",
                               "--game-vram-reserve-mib", "12288", "--planner-ctx-len", "8192"])
        with redirect_stdout(io.StringIO()) as printed:
            state = cli.configure_planner(client, args)
        self.assertEqual(server.bodies("/v1/control/planner"),
                         [{"enabled": True, "preset": "muse_glimmer_1_5", "runtime": "auto",
                           "game_vram_reserve_mib": 12288, "ctx_len": 8192}])
        self.assertEqual(state["planner"]["runtime_status"]["game_vram_reserve_mib"], 12288)
        self.assertEqual(printed.getvalue().splitlines(), [
            "Next-Gen Planner: enabled=True, preset=muse_glimmer_1_5, model=Qwen/Qwen4-35B-A3B-FP8, "
            "reasoning_strength=medium",
            "Local runtime:   ready, runtime=auto, active_mode=local_llamacpp, "
            "model_file=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, fit_strategy=hybrid_vram_sysram_offload, "
            "speculative=none",
            "VRAM budget:     model 2362 MiB, game reserve 12288 MiB, GPU total 32607 MiB, ctx_len=8192"])
        # The reserve alone leaves the planner switched as it was.
        with redirect_stdout(io.StringIO()):
            cli.configure_planner(client, cli.parse_args([*self.GAME, "--game-vram-reserve-mib", "10240"]))
        self.assertEqual(server.bodies("/v1/control/planner")[-1], {"game_vram_reserve_mib": 10240})

    def test_local_runtime_options_warn_when_the_server_has_no_local_runtime(self):
        server = self.serve()
        client = self.connect(server)
        client.get_health()
        args = cli.parse_args([*self.GAME, "--planner-preset", "qwen4", "--game-vram-reserve-mib", "10240"])
        with redirect_stdout(io.StringIO()) as printed:
            self.assertIs(cli.configure_planner(client, args)["planner"]["enabled"], True)
        self.assertIn("Next-Gen Planner: enabled=True, preset=qwen4", printed.getvalue())
        self.assertIn("Warning: the server reports no local runtime", printed.getvalue())
        self.assertNotIn("Local runtime:", printed.getvalue())
        # Without those options nothing about a runtime is said.
        with redirect_stdout(io.StringIO()) as printed:
            cli.configure_planner(client, cli.parse_args([*self.GAME, "--planner-preset", "qwen4"]))
        self.assertNotIn("runtime", printed.getvalue())
        legacy = self.serve(legacy=True)
        client = self.connect(legacy)
        client.get_health()
        with redirect_stdout(io.StringIO()) as printed:
            self.assertIsNone(cli.configure_planner(client, args))
        self.assertIn("Warning: --planner-* options and --game-vram-reserve-mib ignored", printed.getvalue())
        self.assertEqual(legacy.bodies("/v1/control/planner"), [])

    def test_invalid_steering_options_are_refused(self):
        for arguments, message in ((["--hud-port", "0"], "--hud-port"), (["--hud-port", "70000"], "--hud-port"),
                                   (["--hud-host", " "], "--hud-host"),
                                   (["--hud-host", "http://0.0.0.0/"], "--hud-host"),
                                   (["--planner-preset", "gpt"], "--planner-preset"),
                                   (["--planner-reasoning-strength", "max"], "--planner-reasoning-strength"),
                                   (["--planner-api-url", "localhost:8080"], "--planner-api-url"),
                                   (["--planner-model", " "], "--planner-model")):
            with self.subTest(arguments=arguments):
                self.assertIn(message, self.refused(*arguments))
        with TemporaryDirectory() as directory:
            self.assertIn("--instruction-file", self.refused("--instruction-file", directory))

    def test_planner_options_configure_a_control_plane_server(self):
        server = self.serve()
        client = self.connect(server)
        client.get_health()
        args = cli.parse_args([*self.GAME, "--planner-preset", "qwen4", "--planner-reasoning-strength", "high"])
        with redirect_stdout(io.StringIO()) as printed:
            state = cli.configure_planner(client, args)
        self.assertEqual(server.bodies("/v1/control/planner"),
                         [{"enabled": True, "preset": "qwen4", "reasoning_strength": "high"}])
        self.assertIs(state["planner"]["enabled"], True)
        self.assertIn("preset=qwen4", printed.getvalue())
        self.assertIsNone(cli.configure_planner(client, cli.parse_args(self.GAME)))
        self.assertEqual(len(server.bodies("/v1/control/planner")), 1)

    def test_planner_options_only_warn_on_a_legacy_server(self):
        server = self.serve(legacy=True)
        client = self.connect(server)
        client.get_health()
        args = cli.parse_args([*self.GAME, "--planner-preset", "qwen4"])
        with redirect_stdout(io.StringIO()) as printed:
            self.assertIsNone(cli.configure_planner(client, args))
        self.assertIn("Warning: --planner-* options ignored", printed.getvalue())
        self.assertEqual(server.bodies("/v1/control/planner"), [])


class FakeStop:
    """StopController without the global hotkey."""

    def __init__(self):
        self.event = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def call(self, function, *args, **kwargs):
        return function(*args, **kwargs)

    def wait(self, seconds):
        pass


class StartupTests(ServerCase):
    def launch(self, server, *arguments):
        """Run the client's startup against the server with a stand-in for the loop."""
        try:
            import lumine2_client.env.game_env as game_env
        except Exception as exc:  # no desktop backend on this machine
            self.skipTest(f"game environment unavailable: {exc}")
        seen = {}

        def loop(game, model, args, fout, *, system_prompt, steering):
            import http.client

            seen.update(game=game, args=args, system_prompt=system_prompt, steering=steering,
                        control_plane=model.server_control_plane)
            if args.web_hud:
                connection = http.client.HTTPConnection("127.0.0.1", args.hud_port, timeout=10)
                try:
                    connection.request("POST", "/api/instruction", body=json.dumps({"instruction": JAPANESE}),
                                       headers={"Content-Type": "application/json"})
                    seen["hud_status"] = connection.getresponse().status
                finally:
                    connection.close()
            seen["context"] = steering.request_context()

        game = SimpleNamespace(closed=False)
        game.close = lambda: setattr(game, "closed", True)
        with TemporaryDirectory() as directory:
            log = Path(directory) / "run.jsonl"
            with patch.object(cli, "StopController", FakeStop), \
                    patch.object(game_env, "GeneralGameEnv", lambda **_: game), \
                    patch("lumine2_client.model.client._load_dotenv"), \
                    patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}), \
                    redirect_stdout(io.StringIO()) as printed:
                for name in [name for name in os.environ if name.startswith("MODEL_")]:
                    del os.environ[name]
                cli.run_evaluation(loop, ["--game", "genshin_impact_en", "--model-api-url", server.url,
                                          "--start-delay", "0", "--execution-data-path", str(log), *arguments])
        self.assertTrue(game.closed)
        return seen, printed.getvalue()

    def free_port(self):
        import socket

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return str(probe.getsockname()[1])

    def test_startup_wires_the_file_the_hud_and_the_planner_to_a_control_plane_server(self):
        server = self.serve()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "instruction.txt"
            write_instruction_file(path, "Find the blacksmith")
            port = self.free_port()
            seen, printed = self.launch(server, "--instruction-file", str(path), "--web-hud", "--hud-port", port,
                                        "--planner-preset", "qwen4")
        # The file's content is the starting instruction when --instruction is absent.
        self.assertEqual(seen["args"].instruction, "Find the blacksmith")
        self.assertIn("Find the blacksmith", seen["system_prompt"])
        self.assertIs(seen["control_plane"], True)
        self.assertEqual(server.bodies("/v1/control/planner"), [{"enabled": True, "preset": "qwen4"}])
        # The HUD's update reached the server and left the system prompt as it was.
        self.assertEqual(seen["hud_status"], 200)
        self.assertEqual(seen["context"], (JAPANESE, seen["system_prompt"]))
        self.assertEqual(server.bodies("/v1/control/instruction")[0]["source"], "web_hud")
        self.assertEqual(seen["steering"].watcher.path, seen["args"].instruction_file)
        for line in ("Watching instruction file:", "Live control plane: available (engine backend: sash)",
                     "Next-Gen Planner: enabled=True, preset=qwen4", f"Live Web Steering HUD: http://127.0.0.1:{port}/"):
            self.assertIn(line, printed)
        # The planner is configured after the reset and before the loop starts.
        paths = [path for _, path in server.paths()]
        self.assertLess(paths.index("/reset"), paths.index("/v1/control/planner"))
        # The HUD stops with the run.
        with self.assertRaises(OSError):
            import socket

            socket.create_connection(("127.0.0.1", int(port)), timeout=1).close()

    def test_startup_against_a_legacy_server_rebuilds_the_prompt_on_updates(self):
        server = self.serve(legacy=True)
        port = self.free_port()
        seen, printed = self.launch(server, "--instruction", "Explore", "--web-hud", "--hud-port", port,
                                    "--planner-preset", "muse_glimmer_1_5")
        self.assertIs(seen["control_plane"], False)
        self.assertEqual(seen["hud_status"], 200)
        instruction, prompt = seen["context"]
        self.assertEqual(instruction, JAPANESE)
        self.assertEqual(prompt, seen["system_prompt"].replace("Explore", JAPANESE))
        self.assertIn("Live control plane: not offered by this server", printed)
        self.assertIn("Warning: --planner-* options ignored", printed)
        self.assertEqual([path for _, path in server.paths() if "control" in path], [])

    def test_an_explicit_instruction_wins_over_the_file_content(self):
        server = self.serve()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "instruction.txt"
            write_instruction_file(path, "Find the blacksmith")
            seen, _ = self.launch(server, "--instruction", "Explore", "--instruction-file", str(path))
        self.assertEqual(seen["args"].instruction, "Explore")
        self.assertEqual(seen["steering"].watcher.last_instruction, "Find the blacksmith")
        self.assertEqual(server.bodies("/v1/control/planner"), [])


if __name__ == "__main__":
    unittest.main()
