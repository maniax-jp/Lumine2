"""An in-process model server that speaks the control-plane wire contract.

``legacy=True`` gives a server from before /v1/control/*: no control fields in
/health, no "control" object on completions and HTTP 404 on control routes.
``control_api_key`` makes control writes need that bearer token, as the
server's CONTROL_API_KEY does. ``hold(path)`` keeps replies on a path back
until a test releases them, after the server has already worked them out.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Lock, Thread

IDLE_ACTION = ("<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|>"
               "<|action_sep|><|action_sep|><|action_end|>")


class Gate:
    """Replies on one path wait here: ``arrived`` is set once one is waiting."""

    def __init__(self):
        self.arrived = Event()
        self.release = Event()


class ControlServer:
    def __init__(self, *, legacy=False, engine_backend="sash", mount="", control_api_key=None):
        self.legacy = legacy
        self.mount = mount
        self.control_api_key = control_api_key
        self.gates = {}
        self.lock = Lock()
        self.requests = []          # (method, path, json body or None, headers)
        self.fail_with = None       # (status, text) answered by control routes
        self.state = {
            "status": "ok", "engine_backend": engine_backend, "paused": False,
            "active_instruction": None, "instruction_version": 0, "instruction_source": None,
            "instruction_updated_at": None, "pending_directive": None, "force_next_thought": False,
            "instruction_history": [],
            "planner": {"enabled": False, "preset": "qwen4", "model": "Qwen/Qwen4-35B-A3B-FP8",
                        "api_url": "http://127.0.0.1:8080/v1/chat/completions", "interval_steps": 15,
                        "reasoning_strength": "medium", "active_subgoal": None, "subgoal_version": 0,
                        "last_updated_at": None, "last_latency_ms": None, "last_error": None,
                        "inflight": False},
            "stuck_detector": {"is_stuck": False, "stagnant_steps": 0, "repeat_ratio": 0.12},
        }
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.handle(self, None)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                owner.handle(self, json.loads(raw) if raw.strip() else {})

            def log_message(self, *_):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}{mount}"
        self.thread = Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(2)

    def hold(self, path):
        """Hold back replies on this path; their content is fixed when the request arrives."""
        gate = self.gates[path] = Gate()
        return gate

    def paths(self):
        return [(method, path) for method, path, _, _ in self.requests]

    def bodies(self, path):
        return [body for _, request_path, body, _ in self.requests if request_path == path]

    def reply(self, handler, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def handle(self, handler, body):
        if not handler.path.startswith(self.mount):
            return self.reply(handler, 404, {"detail": "Not Found"})
        path = handler.path[len(self.mount):]
        with self.lock:
            self.requests.append((handler.command, path, body, dict(handler.headers)))
            status, payload = self.route(handler.command, path, body, handler.headers)
            payload = json.loads(json.dumps(payload))  # as it was now, whatever happens next
        gate = self.gates.get(path)
        if gate is not None:
            gate.arrived.set()
            gate.release.wait(10)
        self.reply(handler, status, payload)

    def route(self, method, path, body, headers):
        state = self.state
        if path == "/health":
            health = {"status": "ok", "engine": "sash", "reasoning": False, "force_thinking_steps": -1,
                      "action_window_frames": 135, "max_len": 131072}
            if not self.legacy:
                health.update(control_plane=True, engine_backend=state["engine_backend"],
                              active_instruction=state["active_instruction"],
                              instruction_version=state["instruction_version"], paused=state["paused"],
                              planner_enabled=state["planner"]["enabled"],
                              planner_preset=state["planner"]["preset"],
                              planner_subgoal=state["planner"]["active_subgoal"])
            return 200, health
        if path == "/reset":
            return 200, {"status": "ok"}
        if path == "/v1/chat/completions":
            reply = {"choices": [{"message": {"role": "assistant", "content": IDLE_ACTION}}]}
            if not self.legacy:
                reply["control"] = {"instruction_version": state["instruction_version"],
                                    "paused": state["paused"],
                                    "active_instruction": state["active_instruction"],
                                    "planner_subgoal": state["planner"]["active_subgoal"]}
            return 200, reply
        if self.legacy or not path.startswith("/v1/control/"):
            return 404, {"detail": "Not Found"}
        if self.fail_with is not None:
            return self.fail_with[0], {"detail": self.fail_with[1]}
        action = path.removeprefix("/v1/control/")
        if (method, action) in {("GET", "state"), ("GET", "planner")}:
            return 200, state
        if method != "POST":
            return 405, {"detail": "Method Not Allowed"}
        if self.control_api_key and headers.get("Authorization") != f"Bearer {self.control_api_key}":
            return 401, {"detail": "Invalid control token"}
        if action == "instruction":
            instruction = body.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4096:
                return 422, {"detail": "instruction must be a non-empty string"}
            if "<|" in instruction:
                return 400, {"detail": "Invalid instruction"}
            state["instruction_version"] += 1
            state.update(active_instruction=instruction, instruction_source=body.get("source"),
                         instruction_updated_at=1797660000.123,
                         pending_directive=None if body.get("reset_session") else instruction,
                         force_next_thought=bool(body.get("force_thinking")))
            state["instruction_history"].append({
                "version": state["instruction_version"], "instruction": instruction,
                "source": body.get("source"), "timestamp": 1797660000.123,
                "reset_session": bool(body.get("reset_session"))})
        elif action == "pause":
            state["paused"] = True
        elif action == "resume":
            state["paused"] = False
            state["force_next_thought"] = bool(body.get("force_thinking"))
        elif action == "planner":
            for key, value in body.items():
                if key not in ("trigger_now", "api_key"):
                    state["planner"][key] = value
            if body.get("trigger_now"):
                state["planner"]["subgoal_version"] += 1
                state["planner"]["active_subgoal"] = f"sub-goal {state['planner']['subgoal_version']}"
        else:
            return 404, {"detail": "Not Found"}
        return 200, state
