"""Live Web Steering HUD: the page, its JSON proxy and its request checks."""

from contextlib import redirect_stdout
import http.client
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from control_server_fixture import ControlServer
from lumine2_client.model.client import ModelClient, REASONING_STRENGTHS
from lumine2_client.steering import LiveSteeringCoordinator
from lumine2_client.web_hud import (DEFAULT_HOST, DEFAULT_PORT, QUICK_PRESETS, HudError, SteeringHud,
                                    clean_hud_address, host_allowed, planner_update, quick_preset_of, redact)

JAPANESE = "右の建物に入ってアイテムを回収して"
JSON = {"Content-Type": "application/json"}


class HudCase(unittest.TestCase):
    def start(self, *, legacy=False, with_client_loop=True, **server_options):
        self.server = ControlServer(legacy=legacy, **server_options)
        self.addCleanup(self.server.close)
        self.client = ModelClient(self.server.url, "Lumine2")
        self.client._session.trust_env = False
        self.addCleanup(self.client.close)
        self.client.get_health()
        self.steering = None
        if with_client_loop:
            self.steering = LiveSteeringCoordinator(
                self.client, "start", system_prompt="PROMPT[start]",
                rebuild_prompt=lambda instruction: f"PROMPT[{instruction}]")
        self.hud = SteeringHud(self.client, self.steering, port=0).start()
        self.addCleanup(self.hud.close)

    def request(self, method, path, body=None, headers=None, *, raw=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.hud.port, timeout=10)
        self.addCleanup(connection.close)
        payload = raw if raw is not None else (None if body is None else json.dumps(body).encode("utf-8"))
        connection.request(method, path, body=payload, headers=JSON if headers is None else headers)
        response = connection.getresponse()
        data = response.read()
        if response.getheader("Content-Type", "").startswith("application/json"):
            data = json.loads(data)
        return response, data

    def get(self, path):
        return self.request("GET", path, headers={})

    def post(self, path, body=None, headers=None):
        return self.request("POST", path, {} if body is None else body, headers)


class PageTests(HudCase):
    def test_the_page_is_a_self_contained_bilingual_control_panel(self):
        self.start()
        for path in ("/", "/index.html", "/?from=bookmark"):
            response, page = self.get(path)
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Content-Type"), "text/html; charset=utf-8")
        page = page.decode("utf-8")
        for text in ("Lumine2 Live Steering HUD", "ENGINE BACKEND", "エンジン", "ACTIVE OBJECTIVE", "現在の目標",
                     "ACTIVE PLANNER SUB-GOAL", "サブゴール", "Stuck detector", "スタック検出",
                     "一時停止 / Pause", "再開 / Resume", "reasoning_strength", "Ctrl+Enter",
                     "color-scheme: dark", 'name="viewport"', "/api/state", "/api/instruction", "/api/pause",
                     "/api/resume", "/api/planner", "e.ctrlKey", "localStorage", 'class="chips"'):
            with self.subTest(text=text):
                self.assertIn(text, page)
        # Nothing is loaded from another origin, and instructions are never parsed as HTML.
        for forbidden in ("http://", "https://", "innerHTML", "<link", "src="):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, page)
        policy = response.getheader("Content-Security-Policy")
        self.assertIn("default-src 'none'", policy)
        self.assertIn("connect-src 'self'", policy)
        self.assertEqual(response.getheader("X-Frame-Options"), "DENY")
        self.assertEqual(response.getheader("Cache-Control"), "no-store")

    def test_defaults_and_quick_presets(self):
        self.assertEqual((DEFAULT_HOST, DEFAULT_PORT), ("127.0.0.1", 8765))
        self.assertEqual([preset["label"] for preset in QUICK_PRESETS.values()],
                         ["SASH Only", "Hybrid: SASH + Qwen4-35B-A3B", "Hybrid: SASH + MuseGlimmer 1.5",
                          "Direct VLM"])
        self.assertEqual(QUICK_PRESETS["sash_only"]["planner"], {"enabled": False})
        self.assertEqual(QUICK_PRESETS["hybrid_qwen4"]["planner"], {"enabled": True, "preset": "qwen4"})
        self.assertEqual(QUICK_PRESETS["hybrid_muse_glimmer"]["planner"],
                         {"enabled": True, "preset": "muse_glimmer_1_5"})
        self.assertEqual(QUICK_PRESETS["direct_vlm"]["planner"], {"enabled": True, "preset": "generic_vlm"})
        for name, preset in QUICK_PRESETS.items():
            self.assertEqual(quick_preset_of(preset["planner"]), name)
        self.assertIsNone(quick_preset_of({"enabled": None, "preset": "qwen4"}))

    def test_unknown_paths_are_not_found(self):
        self.start()
        self.assertEqual(self.get("/api/secrets")[0].status, 404)
        self.assertEqual(self.post("/api/state")[0].status, 404)
        self.assertEqual(self.post("/")[0].status, 404)

    def test_a_port_in_use_is_reported_with_the_option_to_change(self):
        self.start()
        with self.assertRaisesRegex(RuntimeError, "--hud-port"):
            SteeringHud(self.client, port=self.hud.port).start()
        self.assertEqual(self.hud.url, f"http://127.0.0.1:{self.hud.port}/")
        self.hud.close()
        self.hud.close()  # closing twice is harmless


class StateTests(HudCase):
    def test_state_shows_backend_objective_subgoal_stuck_detector_and_presets(self):
        self.start(engine_backend="hybrid")
        self.server.state.update(active_instruction=JAPANESE, instruction_version=3,
                                 instruction_source="external")
        self.server.state["planner"].update(enabled=True, preset="muse_glimmer_1_5", reasoning_strength="high",
                                            active_subgoal="Turn right toward the shop")
        self.server.state["stuck_detector"].update(is_stuck=True, stagnant_steps=9)
        response, data = self.get("/api/state")
        self.assertEqual(response.status, 200)
        state = data["state"]
        self.assertEqual((data["ok"], data["control_plane"], data["error"]), (True, True, None))
        self.assertEqual((state["engine_backend"], state["instruction"], state["instruction_version"],
                          state["paused"]), ("hybrid", JAPANESE, 3, False))
        self.assertEqual((state["planner"]["subgoal"], state["planner"]["reasoning_strength"],
                          state["quick_preset"]), ("Turn right toward the shop", "high", "hybrid_muse_glimmer"))
        self.assertEqual(state["stuck_detector"], {"is_stuck": True, "stagnant_steps": 9, "repeat_ratio": 0.12})
        self.assertEqual(data["quick_presets"], {name: preset["label"] for name, preset in QUICK_PRESETS.items()})
        self.assertEqual(data["reasoning_strengths"], list(REASONING_STRENGTHS))
        self.assertEqual(state["history"], ["start"])
        self.assertEqual(data["local"]["instruction"], "start")

    def test_state_of_a_legacy_server_comes_from_the_running_client(self):
        self.start(legacy=True)
        self.steering.apply_instruction(JAPANESE)
        self.steering.pause()
        response, data = self.get("/api/state")
        self.assertEqual((response.status, data["ok"], data["control_plane"]), (200, True, False))
        self.assertEqual((data["state"]["instruction"], data["state"]["paused"]), (JAPANESE, True))
        self.assertEqual(data["state"]["history"], ["start", JAPANESE])
        self.assertIsNone(data["state"]["stuck_detector"])
        self.assertNotIn(("GET", "/v1/control/state"), self.server.paths())

    def test_state_without_a_running_client(self):
        self.start(with_client_loop=False, engine_backend="nextgen_vlm")
        _, data = self.get("/api/state")
        self.assertEqual((data["control_plane"], data["local"], data["state"]["engine_backend"]),
                         (True, None, "nextgen_vlm"))
        self.start(legacy=True, with_client_loop=False)
        _, data = self.get("/api/state")
        self.assertEqual((data["ok"], data["control_plane"], data["state"]["instruction"]), (True, False, None))

    def test_a_server_error_is_shown_not_raised(self):
        self.start()
        self.server.fail_with = (500, "engine crashed")
        response, data = self.get("/api/state")
        self.assertEqual((response.status, data["ok"]), (200, False))
        self.assertIn("engine crashed", data["error"])
        self.assertEqual(data["state"]["instruction"], "start")

    def test_a_pause_seen_by_the_hud_reaches_the_running_client(self):
        self.start()
        self.server.state["paused"] = True  # paused by another tool
        _, data = self.get("/api/state")
        self.assertIs(data["state"]["paused"], True)
        self.assertIs(self.steering.paused, True)


class ActionTests(HudCase):
    def test_instruction_goes_through_the_running_client_without_a_reset(self):
        self.start()
        response, data = self.post("/api/instruction", {"instruction": f"  {JAPANESE}  "})
        self.assertEqual((response.status, data), (200, {"ok": True, "mode": "control_plane",
                                                         "instruction": JAPANESE}))
        self.assertEqual(self.server.bodies("/v1/control/instruction"),
                         [{"instruction": JAPANESE, "source": "web_hud", "force_thinking": True,
                           "reset_session": False}])
        self.assertEqual(self.steering.request_context(), (JAPANESE, "PROMPT[start]"))
        self.post("/api/instruction", {"instruction": "again", "force_thinking": False, "reset_session": True})
        self.assertEqual(self.server.bodies("/v1/control/instruction")[-1],
                         {"instruction": "again", "source": "web_hud", "force_thinking": False,
                          "reset_session": True})
        _, data = self.get("/api/state")
        self.assertEqual(data["state"]["history"], [JAPANESE, "again", "start"])

    def test_instruction_on_a_legacy_server_rebuilds_the_prompt(self):
        self.start(legacy=True)
        response, data = self.post("/api/instruction", {"instruction": JAPANESE})
        self.assertEqual((response.status, data["mode"]), (200, "prompt_rebuild"))
        self.assertEqual(self.steering.request_context(), (JAPANESE, f"PROMPT[{JAPANESE}]"))

    def test_invalid_or_refused_instructions_are_errors(self):
        self.start()
        for body in ({}, {"instruction": "  "}, {"instruction": 5}, {"instruction": "x" * 4097}):
            with self.subTest(body=str(body)[:30]):
                response, data = self.post("/api/instruction", body)
                self.assertEqual((response.status, data["ok"]), (400, False))
        self.server.fail_with = (500, "engine crashed")
        response, data = self.post("/api/instruction", {"instruction": "go"})
        self.assertEqual(response.status, 502)
        self.assertIn("engine crashed", data["error"])
        self.assertEqual(self.steering.current_instruction, "start")

    def test_pause_and_resume_toggle_the_server_and_the_running_client(self):
        self.start()
        response, data = self.post("/api/pause")
        self.assertEqual((response.status, data), (200, {"ok": True, "paused": True}))
        self.assertIs(self.server.state["paused"], True)
        self.assertIs(self.steering.paused, True)
        response, data = self.post("/api/resume", {"force_thinking": True})
        self.assertEqual((response.status, data), (200, {"ok": True, "paused": False}))
        self.assertIs(self.steering.paused, False)
        self.assertEqual(self.server.bodies("/v1/control/resume"), [{"force_thinking": True}])

    def test_pause_on_a_legacy_server_is_held_by_the_client(self):
        self.start(legacy=True)
        self.assertEqual(self.post("/api/pause")[0].status, 200)
        self.assertIs(self.steering.paused, True)
        self.assertEqual(self.post("/api/resume")[0].status, 200)
        self.assertIs(self.steering.paused, False)

    def test_without_a_running_client_actions_go_straight_to_the_server(self):
        self.start(with_client_loop=False)
        self.assertEqual(self.post("/api/instruction", {"instruction": "go"})[1]["mode"], "control_plane")
        self.post("/api/pause")
        self.assertIs(self.server.state["paused"], True)
        self.post("/api/resume")
        self.assertIs(self.server.state["paused"], False)
        self.start(legacy=True, with_client_loop=False)
        for path, body in (("/api/instruction", {"instruction": "go"}), ("/api/pause", {}), ("/api/resume", {}),
                           ("/api/planner", {"quick_preset": "sash_only"})):
            with self.subTest(path=path):
                response, data = self.post(path, body)
                self.assertEqual(response.status, 501)
                self.assertIn("no live control plane", data["error"])

    def test_quick_presets_and_reasoning_strength_configure_the_planner(self):
        self.start()
        expected = {"sash_only": {"enabled": False},
                    "hybrid_qwen4": {"enabled": True, "preset": "qwen4"},
                    "hybrid_muse_glimmer": {"enabled": True, "preset": "muse_glimmer_1_5",
                                            "reasoning_strength": "xhigh"},
                    "direct_vlm": {"enabled": True, "preset": "generic_vlm"}}
        for name, fields in expected.items():
            with self.subTest(preset=name):
                body = {"quick_preset": name}
                if "reasoning_strength" in fields:
                    body["reasoning_strength"] = "xhigh"
                response, data = self.post("/api/planner", body)
                self.assertEqual(response.status, 200)
                self.assertEqual(self.server.bodies("/v1/control/planner")[-1], fields)
                self.assertEqual(data["planner"]["enabled"], fields["enabled"])
                self.assertEqual(self.get("/api/state")[1]["state"]["quick_preset"], name)
        for strength in REASONING_STRENGTHS:
            self.post("/api/planner", {"reasoning_strength": strength})
            self.assertEqual(self.server.bodies("/v1/control/planner")[-1], {"reasoning_strength": strength})
        _, data = self.post("/api/planner", {"trigger_now": True})
        self.assertEqual(self.server.bodies("/v1/control/planner")[-1], {"trigger_now": True})
        self.assertEqual(data["planner"]["subgoal"], "sub-goal 1")

    def test_planner_requests_are_validated_before_they_reach_the_server(self):
        self.assertEqual(planner_update({"model": "m", "interval_steps": 5, "api_url": "http://h/v1"}),
                         {"model": "m", "interval_steps": 5, "api_url": "http://h/v1"})
        for body in ({}, {"quick_preset": "turbo"}, {"preset": "gpt"}, {"reasoning_strength": "max"},
                     {"enabled": "yes"}, {"interval_steps": 0}, {"interval_steps": True},
                     {"api_key": "secret"}, {"temperature": 2}):
            with self.subTest(body=body), self.assertRaises(HudError) as raised:
                planner_update(body)
            self.assertEqual(raised.exception.status, 400)
        self.start()
        self.assertEqual(self.post("/api/planner", {"preset": "gpt"})[0].status, 400)
        self.assertEqual(self.server.bodies("/v1/control/planner"), [])


class RequestCheckTests(HudCase):
    def test_posts_must_be_json_from_the_page_itself(self):
        self.start()
        host = f"127.0.0.1:{self.hud.port}"
        body = {"instruction": "go"}
        for headers, status in (
                ({"Content-Type": "application/x-www-form-urlencoded"}, 415),
                ({"Content-Type": "text/plain"}, 415),
                ({}, 415),
                ({**JSON, "Origin": "http://evil.example"}, 403),
                ({**JSON, "Origin": f"http://localhost:{self.hud.port}"}, 403),
                ({**JSON, "Host": "evil.example"}, 403),
                ({**JSON, "Host": f"evil.example:{self.hud.port}"}, 403),
                ({**JSON, "Origin": f"http://{host}"}, 200),
                ({"Content-Type": "application/json; charset=utf-8"}, 200),
                ({**JSON, "Host": f"localhost:{self.hud.port}", "Origin": f"http://localhost:{self.hud.port}"},
                 200)):
            with self.subTest(headers=headers):
                response, data = self.post("/api/instruction", body, headers)
                self.assertEqual(response.status, status, data)
        self.assertEqual(len(self.server.bodies("/v1/control/instruction")), 3)
        # Pages on other sites cannot read the state through a rebound name either.
        self.assertEqual(self.request("GET", "/api/state", headers={"Host": "evil.example"})[0].status, 403)

    def test_malformed_bodies_are_refused(self):
        self.start()
        for raw in (b"{not json", b"[1, 2]", b'"text"', "指示".encode("cp932")):
            with self.subTest(raw=raw):
                response, data = self.request("POST", "/api/instruction", raw=raw)
                self.assertEqual((response.status, data["ok"]), (400, False))
        response, _ = self.request("POST", "/api/instruction", raw=b"x" * (64 * 1024 + 1))
        self.assertEqual(response.status, 413)
        self.assertEqual(self.server.bodies("/v1/control/instruction"), [])

    def test_a_hud_on_every_address_warns_and_still_refuses_names_it_was_not_given(self):
        self.start()
        with redirect_stdout(io.StringIO()) as printed:
            hud = SteeringHud(self.client, host="0.0.0.0", port=0).start()
        self.addCleanup(hud.close)
        self.assertIn("no login", printed.getvalue())

        def status(method, path, host):
            connection = http.client.HTTPConnection("127.0.0.1", hud.port, timeout=10)
            self.addCleanup(connection.close)
            connection.request(method, path, body=b"{}" if method == "POST" else None,
                               headers={**JSON, "Host": host})
            response = connection.getresponse()
            response.read()
            return response.status

        # A name can be pointed at this computer by anyone (DNS rebinding).
        for host in (f"gaming-pc.lan:{hud.port}", "evil.example", "0.0.0.0.evil.example", "0.0.0.0.nip.io", ""):
            with self.subTest(host=host):
                self.assertEqual(status("GET", "/api/state", host), 403)
                self.assertEqual(status("POST", "/api/pause", host), 403)
        self.assertEqual(self.server.bodies("/v1/control/pause"), [])
        # An address of this computer, or a loopback name, reaches the HUD.
        for host in (f"192.168.1.20:{hud.port}", f"localhost:{hud.port}", f"127.0.0.1:{hud.port}", "[::1]"):
            with self.subTest(host=host):
                self.assertEqual(status("GET", "/api/state", host), 200)
        self.assertEqual(status("POST", "/api/pause", f"192.168.1.20:{hud.port}"), 200)

    def test_the_host_allowlist_holds_loopback_names_and_the_configured_host(self):
        named = frozenset({"gaming-pc.lan", "192.168.1.20"})  # --hud-host and the address it resolved to
        for headers, allowed_hosts, any_address, expected in (
                (["gaming-pc.lan:8765"], named, False, True),
                (["GAMING-PC.LAN.:8765"], named, False, True),
                (["192.168.1.20"], named, False, True),
                (["localhost:8765"], named, False, True),
                (["127.0.0.1"], named, False, True),
                (["[::1]:8765"], named, False, True),
                (["192.168.1.21:8765"], named, False, False),
                (["evil.example"], named, False, False),
                (["gaming-pc.lan.evil.example"], named, False, False),
                (["gaming-pc.lan", "evil.example"], named, False, False),
                ([], named, False, False),
                ([""], named, False, False),
                (["[::1"], named, False, False),
                (["192.168.1.21:8765"], frozenset(), True, True),
                (["[fe80::1]:8765"], frozenset(), True, True),
                (["evil.example:8765"], frozenset(), True, False)):
            with self.subTest(headers=headers, any_address=any_address):
                self.assertIs(host_allowed(headers, allowed_hosts, any_address), expected)

    def test_a_hud_started_with_a_name_answers_to_that_name(self):
        self.start()
        hud = SteeringHud(self.client, host="localhost", port=0).start()
        self.addCleanup(hud.close)
        self.assertIn("localhost", hud._server.allowed_hosts)
        self.assertIs(hud._server.any_address, False)
        self.assertEqual(self.hud._server.allowed_hosts, {"127.0.0.1"})

    def test_hud_addresses_are_checked_the_same_way_for_every_command(self):
        self.assertEqual(clean_hud_address(" 192.168.1.20 ", 8765), "192.168.1.20")
        self.assertEqual(clean_hud_address("[::1]", 1), "::1")
        self.assertEqual(clean_hud_address("gaming-pc.lan", 65535), "gaming-pc.lan")
        for host, port, option in (("127.0.0.1", 0, "--hud-port"), ("127.0.0.1", 65536, "--hud-port"),
                                   (" ", 8765, "--hud-host"), ("[]", 8765, "--hud-host"),
                                   ("two words", 8765, "--hud-host"), ("http://127.0.0.1", 8765, "--hud-host"),
                                   ("127.0.0.1/hud", 8765, "--hud-host"), ("user@host", 8765, "--hud-host")):
            with self.subTest(host=host, port=port), self.assertRaisesRegex(ValueError, option):
                clean_hud_address(host, port)


class RedactionTests(HudCase):
    LEAK = ("upstream sent Authorization: Bearer sk-planner-789 to "
            "https://user:pw@planner.example/v1/chat/completions?api_key=query-key-000&x=1 "
            "with control-key-456 and model-key-123")
    SECRETS = ("sk-planner-789", "query-key-000", "control-key-456", "model-key-123", "user:pw", "api_key")

    def assert_clean(self, text):
        for secret in self.SECRETS:
            self.assertNotIn(secret, text)
        self.assertIn("Bearer [redacted]", text)
        self.assertIn("https://planner.example/v1/chat/completions?[redacted]", text)

    def test_redact_removes_tokens_url_queries_and_known_keys(self):
        self.assert_clean(redact(self.LEAK, ("model-key-123", "control-key-456", None, "")))
        self.assertEqual(redact("bearer abc.DEF-123_~+/=, next"), "bearer [redacted], next")
        self.assertEqual(redact("GET http://h:8000/v1/control/state?token=abc#top failed"),
                         "GET http://h:8000/v1/control/state?[redacted]#top failed")
        for plain in ("The model server has no live control plane.", "HTTP 503: busy",
                      "Control request to http://127.0.0.1:8000/v1/control/pause failed", "右の建物に入って?"):
            self.assertEqual(redact(plain, ("model-key-123",)), plain)

    def test_credentials_in_server_errors_never_reach_the_page(self):
        self.start(control_api_key="control-key-456")
        self.client.api_key, self.client.control_api_key = "model-key-123", "control-key-456"
        self.server.fail_with = (500, self.LEAK)
        response, state = self.get("/api/state")
        self.assertEqual((response.status, state["ok"]), (200, False))
        self.assert_clean(state["error"])
        for path, body in (("/api/instruction", {"instruction": "go"}), ("/api/pause", {}), ("/api/resume", {}),
                           ("/api/planner", {"trigger_now": True})):
            with self.subTest(path=path):
                response, refused = self.post(path, body)
                self.assertEqual((response.status, refused["ok"]), (502, False))
                self.assert_clean(refused["error"])
        # The planner's own failure, as the server reports it in its state.
        self.server.fail_with = None
        self.server.state["planner"]["last_error"] = self.LEAK
        self.assert_clean(self.get("/api/state")[1]["state"]["planner"]["last_error"])
        self.assert_clean(self.post("/api/planner", {"trigger_now": True})[1]["planner"]["last_error"])

    def test_the_hud_steers_a_server_that_needs_the_control_key(self):
        self.start(control_api_key="control-key-456")
        self.client.control_api_key = "control-key-456"
        self.assertEqual(self.post("/api/pause")[0].status, 200)
        self.assertEqual(self.post("/api/instruction", {"instruction": JAPANESE})[0].status, 200)
        self.assertEqual({headers.get("Authorization") for method, _, _, headers in self.server.requests
                          if method == "POST"}, {"Bearer control-key-456"})
        self.assertIs(self.server.state["paused"], True)
        # Without the key the refusal is shown, and the key is not.
        self.client.control_api_key = None
        response, refused = self.post("/api/resume")
        self.assertEqual(response.status, 502)
        self.assertIn("HTTP 401", refused["error"])


if __name__ == "__main__":
    unittest.main()
