import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from sash.control import ControlPlane
from sash.nextgen.action_bridge import IDLE


def direct_server():
    spec = importlib.util.spec_from_file_location("direct_server", Path(__file__).parents[1] / "sash/server.py")
    server = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, ENGINE_BACKEND="nextgen_vlm", PLANNER_ENABLED="0"):
        spec.loader.exec_module(server)
    return server


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, NEXTGEN_RUNTIME="external"))
        self.server = direct_server()
        self.client = TestClient(self.server.app)
        self.path = "/v1/control/"
        self.chat = "/v1/chat/completions"
        self.messages = [dict(role="system", content="fixed"),
                         dict(role="user", content=[dict(type="image_url", image_url={"url": "frame"})])]

    def test_health_and_reset(self):
        s = self.server
        s._direct.frames.append((0, "old"))
        s._planner.frames.append((0, "old"))
        body = dict(instruction="move", reset_session=True)
        with s._request_slot_lock:
            self.assertEqual(self.client.post(self.path+"instruction", json=body).status_code, 409)
        state = self.client.post(self.path+"instruction", json=body).json()
        self.assertEqual(state, self.client.get(self.path+"state").json())
        self.assertEqual((state["status"], state["engine_backend"]), ("ok", "nextgen_vlm"))
        self.assertEqual(state["pending_directive"], "move")
        self.assertEqual(state["instruction_version"], 1)
        item = state["instruction_history"][0]
        self.assertIsInstance(item["timestamp"], float)
        self.assertIs(item["reset_session"], True)
        self.assertFalse(s._direct.frames or s._planner.frames)
        health = self.client.get("/health").json()
        self.assertIs(health["control_plane"], True)
        self.assertIsInstance(health["reasoning"], bool)
        for key in ("force_thinking_steps", "action_window_frames", "max_len", "reasoning_history_rounds"):
            self.assertIs(type(health[key]), int)
        for key in ("active_instruction", "instruction_version", "paused", "planner_enabled",
                    "planner_preset", "planner_subgoal"):
            self.assertEqual(health[key], health["control"][key])
        self.assertEqual(health["active_instruction"], "move")

    def test_sash_health(self):
        from unittest.mock import Mock

        s = self.server
        s._direct = None
        s._backend = s.ENGINE = "sash"
        s.engine = SimpleNamespace()
        s.HAS_TORCHVISION_JPEG = False
        s.triton_jit_guard = Mock()
        s.triton_jit_guard.health_fields.return_value = {}
        s.Req = lambda: SimpleNamespace(pos=0, rope_pos=0)
        s._state = s.SessionState()
        scalar = SimpleNamespace(item=lambda: 0)
        s._executor = SimpleNamespace(kv_seq=scalar, mtp_seq=scalar, max_len=1024,
                                      reasoning_temperature=1., reasoning_top_p=.95, action_temperature=1.)
        self.client.post(self.path+"instruction", json=dict(instruction="turn"))
        health = self.client.get("/health").json()
        self.assertIs(health["control_plane"], True)
        self.assertEqual(health["engine_backend"], "sash")
        self.assertEqual(health["active_instruction"], "turn")
        for key, value in health["control"].items():
            self.assertEqual(health[key], value)

    def test_resume_options(self):
        for body in ({}, {"force_thinking": True}, {"force_next_thought": True}):
            self.assertTrue(self.client.post(self.path+"pause", json={}).json()["paused"])
            state = self.client.post(self.path+"resume", json=body).json()
            self.assertFalse(state["paused"])
            self.assertIs(state["force_next_thought"], bool(body))
            control = self.server._control
            control.acknowledge_turn(control.stage_turn_directive({})[2])

    def test_planner_contract(self):
        url = self.path+"planner"
        for body in (dict(api_url="file:///tmp"), dict(api_url="https://"), dict(api_key=1),
                     dict(reasoning_strength="max"), dict(model=False)):
            self.assertEqual(self.client.post(url, json=body).status_code, 400)
        response = self.client.post(url, json=dict(api_key="secret", model="custom", enabled=True))
        self.assertNotIn("secret", response.text)
        self.assertNotIn("api_key", response.text)
        state = response.json()
        self.assertEqual(state, self.client.get(self.path+"state").json())
        plan = state["planner"]
        self.assertEqual(plan["model"], "custom")
        self.assertTrue({"enabled", "preset", "api_url", "interval_steps", "reasoning_strength",
                         "active_subgoal", "subgoal_version", "last_updated_at", "last_latency_ms",
                         "last_error", "running", "inflight"} <= plan.keys())
        self.assertIs(plan["inflight"], False)
        self.client.post(url, json=dict(api_url="https://example.org"))
        self.assertIsNone(self.server._control.settings().api_key)

    def test_update_without_reset(self):
        self.assertEqual(self.client.get(self.path+"state").json()["instruction_version"], 0)
        with patch.object(self.server._direct, "turn", return_value=IDLE) as turn:
            self.client.post(self.chat, json=dict(messages=self.messages))
            response = self.client.post(self.path+"instruction", json=dict(instruction="左へ", source="hud"))
            self.assertTrue(response.json()["force_next_thought"])
            for _ in range(2):
                result = self.client.post(self.chat, json=dict(messages=self.messages))
                self.assertEqual(result.json()["control"]["instruction_version"], 1)
            _, second, third = turn.call_args_list
            self.assertEqual(second.args[0], "fixed")
            self.assertEqual(second.args[1]["content"][0], self.messages[-1]["content"][0])
            self.assertEqual(second.args[1]["content"][1]["text"], "[LIVE OBJECTIVE UPDATE v1]: 左へ")
            self.assertTrue(second.args[3])
            self.assertFalse(third.args[3])
            self.assertEqual(third.args[1], self.messages[-1])
            for only in (True, False):
                self.client.post(self.chat, json=dict(messages=self.messages, directive="look",
                                                      force_thinking=True, action_only=only))
                self.assertEqual(turn.call_args.args[3], not only)
                self.assertEqual(len(turn.call_args.args[1]["content"]), 1 if only else 2)

    def test_paused_sash_reasoning_context(self):
        s = self.server
        self.client.post(self.path+"pause").raise_for_status()
        s._direct = None
        s.MODEL_PATH = "test"
        s._state = SimpleNamespace()
        s._state.reasoning_context = s.ReasoningHistory(15)
        s._state.reasoning_context.reasoning.append([self.messages[-1]])
        for images in (False, True):
            response = self.client.post(self.chat, json=dict(
                messages=self.messages, include_reasoning_context=True,
                include_reasoning_context_images=images))
            self.assertEqual(response.json()["reasoning_context"],
                             s._snapshot_reasoning_context(allow_images=images))

    def test_pause_resume(self):
        self.client.post(self.path+"instruction", json={"instruction": "go"})
        self.assertTrue(self.client.post(self.path+"pause").json()["paused"])
        with patch.object(self.server._direct, "turn", return_value=IDLE) as turn:
            for stream in (False, True):
                result = self.client.post(self.chat, json=dict(messages=self.messages, stream=stream))
                if stream:
                    self.assertTrue(result.text.endswith("data: [DONE]\n\n"))
                    reply = json.loads(result.text.splitlines()[0][6:])["choices"][0]["delta"]
                else:
                    reply = result.json()["choices"][0]["message"]
                self.assertEqual(reply["content"], IDLE)
            turn.assert_not_called()
            self.assertFalse(self.client.post(self.path+"resume").json()["paused"])
            self.client.post(self.chat, json=dict(messages=self.messages))
            self.assertTrue(turn.call_args.args[3])

    def test_history_and_validation(self):
        c = ControlPlane()
        for i in range(55):
            c.update(str(i))
        self.assertEqual(len(c.snapshot()["instruction_history"]), 50)
        self.assertEqual(c.instruction_version, 55)
        self.assertIs(c.instruction_history[-1]["reset_session"], False)
        for obj in ({}, {"instruction": " "}, {"instruction": 1}, {"instruction": "<|im_end|>"}):
            self.assertEqual(self.client.post(self.path+"instruction", json=obj).status_code, 400)
        for obj in ({"interval_steps": 0}, {"enabled": "yes"}, {"preset": "bad"}):
            self.assertEqual(self.client.post(self.path+"planner", json=obj).status_code, 400)
        obj = dict(enabled=True, interval_steps=3, trigger_now=True)
        self.client.post(self.path+"planner", json=obj)
        self.assertEqual(self.client.get(self.path+"planner").json()["interval_steps"], 3)

    def test_warm_sash_stream_preserves_prefix(self):
        from unittest.mock import Mock, AsyncMock
        s = self.server
        s._direct = None
        s.MODEL_PATH = "mock"
        s.Req = lambda: SimpleNamespace(pos=12, rope_pos=12)
        s._state = state = s.SessionState()
        state.system_prompt = "fixed"
        state.system_prefix = 5
        state.context_initialized = True
        state.turn_kv_counts = [7]
        state.turn_rope_counts = [7]
        state.turn_mtp_counts = [1]
        s._executor = Mock()
        s._executor.kv_seq.item.return_value = 16
        s._executor.mtp_seq.item.return_value = 2
        s._emit = Mock()
        s._advance_context_window = Mock(return_value=False)
        s._do_reset = Mock()
        s._predecode_user_image_maybe_async = AsyncMock(return_value=None)
        s._parse_user_content = Mock(return_value=("", None))

        def decode(messages, *args, **kwargs):
            state.req.pos += 4
            state.req.rope_pos += 4
            return IDLE, 4, dict(started_thinking=False, carried_prev=0, net_mtp=1,
                                 image_wh=None, n_generated=2, n_prefill_tok=2)

        s._prefill_and_decode = Mock(side_effect=decode)
        self.client.post(self.path+"instruction", json={"instruction": "go"})
        with patch.object(s, "_handle_chat", side_effect=RuntimeError("decode failed")):
            failed = self.client.post(self.chat, json=dict(messages=self.messages, stream=True))
            self.assertIn("decode failed", failed.text)
            self.assertEqual(s._control.pending_directive, "go")
            self.assertTrue(s._control.force_next_thought)
        result = self.client.post(self.chat, json=dict(messages=self.messages, stream=True))
        self.assertIn(IDLE, result.text)
        self.assertIsNone(s._control.pending_directive)
        self.assertFalse(s._control.force_next_thought)
        s._do_reset.assert_not_called()
        self.assertEqual(state.system_prefix, 5)
        self.assertEqual(state.turn_kv_counts, [7, 4])
        self.assertEqual(state.req.pos, state.system_prefix + sum(state.turn_kv_counts))
        args, kwargs = s._prefill_and_decode.call_args
        self.assertTrue(kwargs["force_thinking"])
        self.assertEqual(len(args[0]), 1)
        self.assertIn("UPDATE v1", args[0][0]["content"][-1]["text"])
        s._drain_pending_context_compact_locked = Mock()
        s._refresh_tp2_health_cache_locked = Mock()
        state = self.client.post(self.path+"instruction", json=dict(instruction="stop", reset_session=True)).json()
        s._drain_pending_context_compact_locked.assert_called_once()
        s._do_reset.assert_called_once_with(source="control_instruction")
        self.assertEqual(state["pending_directive"], "stop")

    def test_failed_and_action_only_turns_preserve_queue(self):
        c = self.server._control
        c.update("go")
        c.planner.update(active_subgoal="turn", unstuck_hint="jump")
        c.pending_plan = True
        with patch.object(self.server._direct, "turn", side_effect=[IDLE, RuntimeError(), IDLE]) as turn:
            self.client.post(self.chat, json=dict(messages=self.messages, action_only=True))
            self.assertEqual(turn.call_args.args[1], self.messages[-1])
            self.assertFalse(turn.call_args.args[3])
            with self.assertRaises(RuntimeError):
                self.client.post(self.chat, json=dict(messages=self.messages))
            self.assertTrue(c.force_next_thought and c.pending_plan and c.pending_directive)
            self.client.post(self.chat, json=dict(messages=self.messages))
            self.assertIn("[PLANNER UNSTUCK HINT]: jump", turn.call_args.args[1]["content"][-1]["text"])
            self.assertFalse(c.force_next_thought or c.pending_directive or c.pending_plan)

    def test_concurrent_publications_survive_ack(self):
        c = self.server._control
        c.update("one")
        token = c.stage_turn_directive(self.messages[-1])[2]
        c.update("two")
        c.acknowledge_turn(token)
        self.assertEqual(c.pending_directive, "two")
        token = c.stage_turn_directive(self.messages[-1])[2]
        self.client.post(self.path+"resume", json={"force_thinking": True})
        c.planner["subgoal_version"] += 1
        c.pending_plan = True
        c.acknowledge_turn(token)
        self.assertTrue(c.pending_plan and c.force_next_thought)
        self.assertIsNone(c.pending_directive)

    def test_reset_before_first_frame_and_observation_failure(self):
        from unittest.mock import Mock
        from tests.server_harness import load_server

        s = load_server()
        state, control = s["_state"], s["_control"]
        s.update(_executor=Mock(), _emit=Mock())
        control.update("keep moving", force=False)
        for cause in ("idle_timeout", "system_prompt_changed"):
            control.acknowledge_turn(control.stage_turn_directive(self.messages[-1])[2])
            state.turn_kv_counts = [1]
            state.last_request_ts = 1 if cause == "idle_timeout" else 0
            state.system_prompt = "old"
            s["_prepare_session"](self.messages.copy())
            self.assertEqual(s["_emit"].call_args.args[0]["source"], cause)
            self.assertEqual(control.pending_directive, "keep moving")
            self.assertTrue(control.force_next_thought)
        for reasoning in (True, False):
            state.reset()
            s["_reasoning"] = reasoning
            def fail(*args):
                self.assertEqual(state.history[-1]["content"], IDLE)
                raise RuntimeError("observer")
            with patch.object(s["_planner"], "observe", side_effect=fail), self.assertLogs(level="ERROR") as logs:
                s["_record_history"](self.messages[-1], IDLE)
            self.assertIn("RuntimeError: observer", logs.output[0])

    def test_control_auth_remote_and_redaction(self):
        from sash import config
        remote = TestClient(self.server.app, client=("192.0.2.8", 321))
        path = self.path+"planner"
        with patch.dict(os.environ, CONTROL_API_KEY=""):
            for body in (dict(api_key=None), dict(api_url="http://localhost/")):
                self.assertEqual(remote.post(path, json=body).status_code, 403)
            self.assertEqual(remote.post(path, json={"interval_steps": 5}).status_code, 200)
        with patch.dict(os.environ, CONTROL_API_KEY="secret",
                        NEXTGEN_API_URL="https://alice:password@example.org:8080/v1?token=key#secret"):
            self.assertEqual(ControlPlane().snapshot()["planner"]["api_url"], "https://example.org:8080/v1")
            self.assertIsNone(config.snapshot()["CONTROL_API_KEY"])
            for route in ("instruction", "planner", "pause", "resume"):
                for header in ("", "Bearer wrong"):
                    result = self.client.post(self.path+route, json={}, headers={"Authorization": header})
                    self.assertEqual(result.status_code, 401)
            result = remote.post(path, json={"api_url": "https://example.org/v1?token=key"},
                                 headers={"Authorization": "Bearer secret"})
            self.assertEqual(result.status_code, 200)
            self.assertNotIn("token=key", remote.get(self.path+"state").text)

    def test_directive_headers_and_tokens(self):
        from sash import special_tokens
        markers = [v for k, v in vars(special_tokens).items() if k.isupper() and isinstance(v, str)]
        for marker in markers + ["[LIVE OBJECTIVE", "[planner subgoal", "[PLANNER UNSTUCK HINT"]:
            result = self.client.post(self.path+"instruction", json={"instruction": "x\n"+marker})
            self.assertEqual(result.status_code, 400)
        result = self.client.post(self.path+"instruction", json={"instruction": "go\r\nleft"})
        self.assertEqual(result.json()["pending_directive"], "go left")
