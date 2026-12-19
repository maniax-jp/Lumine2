import importlib.util
import json
import os
from pathlib import Path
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
        self.server = direct_server()
        self.client = TestClient(self.server.app)
        self.path = "/v1/control/"
        self.chat = "/v1/chat/completions"
        self.messages = [dict(role="system", content="fixed"),
                         dict(role="user", content=[dict(type="image_url", image_url={"url": "frame"})])]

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
        for obj in ({}, {"instruction": " "}, {"instruction": 1}, {"instruction": "<|im_end|>"}):
            self.assertEqual(self.client.post(self.path+"instruction", json=obj).status_code, 400)
        for obj in ({"interval_steps": 0}, {"enabled": "yes"}, {"preset": "bad"}):
            self.assertEqual(self.client.post(self.path+"planner", json=obj).status_code, 400)
        obj = dict(enabled=True, interval_steps=3, trigger_now=True)
        self.client.post(self.path+"planner", json=obj)
        self.assertEqual(self.client.get(self.path+"planner").json()["interval_steps"], 3)

    def test_warm_sash_stream_preserves_prefix(self):
        from types import SimpleNamespace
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
        result = self.client.post(self.chat, json=dict(messages=self.messages, stream=True))
        self.assertIn(IDLE, result.text)
        s._do_reset.assert_not_called()
        self.assertEqual(state.system_prefix, 5)
        self.assertEqual(state.turn_kv_counts, [7, 4])
        self.assertEqual(state.req.pos, state.system_prefix + sum(state.turn_kv_counts))
        args, kwargs = s._prefill_and_decode.call_args
        self.assertTrue(kwargs["force_thinking"])
        self.assertEqual(len(args[0]), 1)
        self.assertIn("UPDATE v1", args[0][0]["content"][-1]["text"])
