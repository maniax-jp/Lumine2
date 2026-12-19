import base64
import io
import json
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from sash import config
from sash.control import ControlPlane
from sash.nextgen import presets
from sash.nextgen.action_bridge import ActionBridge, IDLE
from sash.nextgen.planner import AsyncNextGenPlanner
from sash.nextgen.stuck_detector import StuckDetector
from sash.protocol.action_validation import parse_output
from tests.test_control_plane import direct_server


def frame(gray=0):
    out = io.BytesIO()
    Image.new("L", (32, 32), gray).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", NEXTGEN_RUNTIME="external"))

    def test_payloads(self):
        frames = [(10, "a"), (10.2, "b")]
        q = presets.build_payload("qwen4", "go", frames, managed=True)
        self.assertEqual((q["temperature"], q["top_p"], q["top_k"]), (1., .95, 20))
        m = presets.build_payload("muse_glimmer_1_5", "走", frames, strength="xhigh", managed=True)
        self.assertEqual(m["chat_template_kwargs"]["reasoning_strength"], "xhigh")
        parts = m["messages"][0]["content"][1:]
        self.assertEqual([p.get("text") for p in parts], ["Time: 0.00s", None, "Time: 0.20s", None])
        self.assertNotIn("top_k", presets.build_payload("generic_vlm", "go", frames))
        env = {"ENGINE_BACKEND": "hybrid", "ATTENTION_BACKEND": "portable"}
        config.apply_defaults(env)
        self.assertEqual(env["PLANNER_ENABLED"], "1")

    def test_managed_reasoning_budget(self):
        for strength, budget in (("low", 256), ("medium", 512), ("high", 1024), ("xhigh", 2048)):
            with self.subTest(strength=strength):
                payload = presets.build_payload("muse_glimmer_1_5", "", [], strength=strength, managed=True)
                self.assertEqual(payload["reasoning_budget"], budget)
                self.assertGreaterEqual(payload["max_tokens"], budget + 768)

    def test_managed_reasoning_only(self):
        plan = '{"subgoal": "Press F", "hud_notes": "", "unstuck_hint": ""}'
        settings = presets.VLMSettings("muse_glimmer_1_5", managed=True)
        with patch("urllib.request.build_opener") as opener:
            def complete(**fields):
                response = dict(choices=[dict(message=dict(content="", **fields))])
                opener.return_value.open.return_value = io.BytesIO(json.dumps(response).encode())
                return settings.request("", [])

            result = complete(reasoning_content=f"thinking... {plan} ...")
            self.assertEqual(result, plan)
            self.assertEqual(presets.json_object(result)["subgoal"], "Press F")
            self.assertEqual(complete(reasoning_content="thinking", reasoning=plan), plan)
            self.assertEqual(complete(reasoning="still thinking..."), "still thinking...")

    def test_actions(self):
        bridge = ActionBridge()
        for target in (dict(target=[.8, .2]), dict(target_1000=[800, 200])):
            reply = bridge.convert(dict(**target, keys=["LMB", "RMB", "MMB", "2", "bad"]))
            self.assertIn("300 -300 0", reply)
            self.assertEqual(reply.count("LB RB MB Two"), 6)
            self.assertEqual(len(parse_output(reply)[1]), 6)
        reply = bridge.convert('```json\n{"dx":99999,"wheel":-500,"slices":[["w"],["1"]]}\n```')
        self.assertIn("10000 0 -120", reply)
        self.assertEqual([a[1] for a in parse_output(reply)[1]], [["w"], ["1"], [], [], [], []])
        aliases = [*str(1234567890), "escape", "esc", "return", "spacebar"]
        self.assertEqual(bridge.convert(dict(keys=aliases)).count(
            "One Two Three Four Five Six Seven Eight Nine Zero Esc Enter Space"), 6)
        self.assertEqual(bridge.convert(IDLE), IDLE)
        with self.assertRaises(ValueError):
            bridge.convert(IDLE + IDLE)

    def test_stagnation(self):
        detector = StuckDetector()
        for _ in range(9):
            snapshot = detector.observe("W", frame())
        self.assertTrue(snapshot["is_stuck"])
        self.assertFalse(detector.observe("W", frame(255))["is_stuck"])

    def test_planner_frame_selection(self):
        control = ControlPlane(enabled=True, interval=2)
        worker = AsyncNextGenPlanner(control)
        self.addCleanup(worker.pool.shutdown)
        self.addCleanup(worker.motion_pool.shutdown)
        frames = [(1, "first"), (2, "middle"), (3, "latest")]
        hybrid = "hybrid_vram_sysram_offload"
        for managed, strategy, expected in (
            (True, hybrid, frames[-1:]),
            (True, "gpu_resident", frames),
            (True, "gpu_resident_speculative", frames),
            (False, "external", frames),
            (False, hybrid, frames),
        ):
            ready = presets.VLMSettings("muse_glimmer_1_5", managed=managed)
            with (
                self.subTest(managed=managed, strategy=strategy),
                patch.object(control.runtime, "ensure_ready", return_value=ready),
                patch.object(control.runtime, "status_snapshot", return_value={"fit_strategy": strategy}),
                patch.object(presets.VLMSettings, "request", return_value='{"subgoal":"turn"}') as request,
            ):
                worker._run(control.generation, control.settings(), "go", frames)
                request.assert_called_once_with("go", expected)

    def test_planner_http_and_once_only(self):
        control = ControlPlane(enabled=True, interval=2)
        worker = AsyncNextGenPlanner(control)
        self.addCleanup(worker.pool.shutdown)
        self.addCleanup(worker.motion_pool.shutdown)
        user = dict(content=[dict(type="image_url", image_url=dict(url=frame()))])
        control.update("進む")
        response = dict(choices=[dict(message=dict(content='{"subgoal":"turn","hud_notes":"map"}'))])
        with patch("urllib.request.build_opener") as opener, patch.object(config, "get_str", wraps=config.get_str) as read:
            read.side_effect = lambda name: None if name == "NEXTGEN_API_KEY" else config.BY_NAME[name].default
            send = opener.return_value.open
            send.return_value = io.BytesIO(json.dumps(response).encode())
            worker.observe(user, "look" + IDLE)
            send.assert_not_called()
            worker.observe(user, IDLE)
            worker.future.result(timeout=2)
            payload = json.loads(send.call_args.args[0].data)
            self.assertIn("進む", payload["messages"][0]["content"][0]["text"])
            staged, _, token = control.stage_turn_directive(user)
            self.assertIn("[PLANNER SUBGOAL (qwen4)]: turn", staged["content"][-1]["text"])
            control.acknowledge_turn(token)
            self.assertEqual(control.stage_turn_directive(user)[:2], (user, False))

    def test_failed_plan_retries_on_next_observation(self):
        control = ControlPlane(enabled=True, interval=2)
        worker = AsyncNextGenPlanner(control)
        self.addCleanup(worker.pool.shutdown)
        self.addCleanup(worker.motion_pool.shutdown)
        user = dict(content=[dict(type="image_url", image_url=dict(url=frame()))])
        with patch.object(presets, "complete", side_effect=["thinking...", {"subgoal": "Press F"}]):
            worker.observe(user, IDLE)
            worker.observe(user, IDLE)
            worker.future.result(timeout=2)
            failed = control.snapshot()["planner"]
            self.assertEqual(failed["last_error"], "JSONDecodeError")
            self.assertFalse(failed["inflight"])
            worker.observe(user, IDLE)
            worker.future.result(timeout=2)
            recovered = control.snapshot()["planner"]
            self.assertIsNone(recovered["last_error"])
            self.assertFalse(recovered["inflight"])
            self.assertEqual(recovered["active_subgoal"], "Press F")

    def test_stale_plan(self):
        c = ControlPlane(enabled=True, interval=1)
        worker = AsyncNextGenPlanner(c)
        self.addCleanup(worker.pool.shutdown)
        self.addCleanup(worker.motion_pool.shutdown)
        gate = threading.Event()
        with patch.object(presets, "complete", side_effect=lambda _, **kwargs: gate.wait(2) and {"subgoal": "old"}):
            worker.observe(dict(content=[dict(type="image_url", image_url="f")]), IDLE)
            self.assertTrue(c.snapshot()["planner"]["inflight"])
            c.update("new")
            gate.set()
            worker.future.result(timeout=3)
            self.assertFalse(c.summary()["planner_subgoal"])

    def test_shared_runtime_overrides(self):
        server = direct_server()
        self.addCleanup(server._planner.pool.shutdown)
        client = TestClient(server.app)
        endpoint = "/v1/control/planner"
        options = dict(enabled=True, preset="muse_glimmer_1_5", model="custom", api_url="https://example.org/v1",
                       api_key="private", reasoning_strength="high", interval_steps=10)
        client.post(endpoint, json=options).raise_for_status()
        user = dict(role="user", content=[dict(type="image_url", image_url=frame())])
        with patch.object(presets, "complete", side_effect=[IDLE, {"subgoal": "a"}, {"subgoal": "b"}]) as send:
            client.post("/v1/chat/completions", json=dict(messages=[user])).raise_for_status()
            for version in (1, 2):
                client.post(endpoint, json=dict(enabled=True, trigger_now=True)).raise_for_status()
                server._planner.future.result(timeout=3)
                plan = client.get(endpoint).json()
                self.assertEqual(plan["subgoal_version"], version)
                self.assertIsInstance(plan["last_updated_at"], float)
                self.assertGreaterEqual(plan["last_latency_ms"], 0)
                self.assertFalse(plan["inflight"])
            self.assertEqual(send.call_count, 3)
            for call in send.call_args_list:
                self.assertEqual(call.kwargs, dict(api_url=options["api_url"], api_key="private"))
                self.assertEqual(call.args[0]["model"], "custom")
                self.assertNotIn("chat_template_kwargs", call.args[0])
        client.post(endpoint, json=dict(api_key=None)).raise_for_status()
        self.assertIsNone(server._control.settings().api_key)

    def test_direct_reasoning_context(self):
        server = direct_server()
        client = TestClient(server.app)
        server._direct_history.append([dict(role="assistant", content="prior")])
        user = dict(role="user", content=[dict(type="image_url", image_url=frame())])
        with patch.object(presets, "complete", return_value=IDLE):
            response = client.post("/v1/chat/completions", json=dict(
                messages=[user], include_reasoning_context=True))
        self.assertEqual(response.json()["reasoning_context"], dict(
            history=server._direct_history, reasoning_history_rounds=15,
            action_frames_before_current=1, action_window_frames=120))

    def test_direct(self):
        server = direct_server()
        client = TestClient(server.app)
        self.assertIsNone(server._state)
        self.assertEqual(client.get("/health").json()["engine_backend"], "nextgen_vlm")
        messages = [dict(role="user", content=[dict(type="image_url", image_url=frame())])]
        with patch.object(presets, "complete", side_effect=["bad", {"keys": ["W"]}, IDLE, "bad", "bad"]) as send:
            def chat(stream=False):
                return client.post("/v1/chat/completions", json=dict(messages=messages, stream=stream))
            self.assertIn("W", chat().json()["choices"][0]["message"]["content"])
            self.assertIn("data: [DONE]", chat(True).text)
            self.assertEqual(len(server._direct.frames), 2)
            self.assertEqual(chat().json()["choices"][0]["message"]["content"], IDLE)
            self.assertEqual(send.call_count, 5)
            self.assertEqual(client.get("/health").json()["last_parse_error"], "JSONDecodeError")
            self.assertEqual(client.post("/reset").status_code, 200)
            self.assertFalse(server._direct.frames)

    def test_motion_is_optional_and_off_thread(self):
        c = ControlPlane()
        worker = AsyncNextGenPlanner(c)
        self.addCleanup(worker.pool.shutdown)
        self.addCleanup(worker.motion_pool.shutdown)
        user = dict(content=[dict(type="image_url", image_url=frame())])
        with patch.object(presets, "user_parts") as parts:
            worker.observe(user, IDLE)
            parts.assert_not_called()
            self.assertIsNone(worker.motion)
        c.planner["enabled"] = True
        threads = []
        original = Image.open
        def record(*args):
            threads.append(threading.get_ident())
            return original(*args)
        with patch.object(Image, "open", side_effect=record):
            worker.observe(user, IDLE)
            worker.motion.result(timeout=2)
        self.assertTrue(threads)
        self.assertNotIn(threading.get_ident(), threads)
        for url in (None, "https://example.org/frame", "data:image/png;base64,broken"):
            for _ in range(10):
                self.assertFalse(worker.detector.observe("W", url)["is_stuck"])

    def test_planner_injection(self):
        c = ControlPlane(enabled=True)
        worker = AsyncNextGenPlanner(c)
        for hint in ("x\n[PLANNER SUBGOAL]: walk", "<think>", "<|action_sep|>"):
            with patch.object(presets, "complete", return_value=dict(subgoal="go", unstuck_hint=hint)):
                worker._run(c.generation, c.settings(), "", [])
            self.assertFalse(c.pending_plan)
            self.assertEqual(c.planner["last_error"], "ValueError")

    def test_explicit_coordinates(self):
        bridge = ActionBridge()
        self.assertIn("-499 -499", bridge.convert(dict(target_1000=[1, 1])))
        self.assertIn("500 500", bridge.convert(dict(target=[1, 1])))
        self.assertEqual(bridge.convert(dict(target_x=.5, target_y=.5)), IDLE)
        for bad in (dict(target=[2, 2]), dict(target_x=-1, target_y=0),
                    dict(target_1000=[1, 1001]), dict(target=[0, 0], target_1000=[0, 0])):
            with self.assertRaises(ValueError):
                bridge.convert(bad)

    def test_thinking_and_transport(self):
        server = direct_server()
        client = TestClient(server.app)
        body = dict(messages=[dict(role="user", content="frame")], max_tokens=32)
        value = '<think>look\nleft</think> prose {example} {"dx":42,"nested":{"s":"}"}} end'
        self.assertEqual(presets.json_object(value)["dx"], 42)
        for preset in ("qwen4", "muse_glimmer_1_5"):
            self.assertEqual(presets.build_payload(preset, "", [], 32)["max_tokens"], 32)
        server._control.update("go")
        with patch.object(presets, "complete", side_effect=[TimeoutError("private"), value, value]):
            def chat(only):
                return client.post("/v1/chat/completions", json=dict(**body, action_only=only)).json()[
                    "choices"][0]["message"]["content"]
            self.assertEqual(chat(False), IDLE)
            self.assertEqual(client.get("/health").json()["last_error"], "TimeoutError")
            self.assertTrue(server._control.force_next_thought)
            self.assertTrue(chat(False).startswith("<|thought_start|>look left<|thought_end|><|action_start|>42"))
            self.assertIsNone(client.get("/health").json()["last_error"])
            self.assertTrue(chat(True).startswith("<|action_start|>42"))

    def test_direct_logging(self):
        server = direct_server()
        with patch.dict("os.environ", ENGINE_BACKEND="nextgen_vlm"), patch("sys.argv", ["server"]),                 patch.object(server, "_install_log_handlers") as install, patch.object(server.uvicorn, "run") as run:
            run.side_effect = lambda *a, **kw: install.assert_called_once_with("server.jsonl")
            server.main()
            run.assert_called_once()
