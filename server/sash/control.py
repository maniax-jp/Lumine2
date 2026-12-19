"""Live objectives share a short lock with planner publication, never network I/O."""
import secrets
import threading
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import replace
from typing import NamedTuple
from urllib.parse import urlsplit

from sash import config

from fastapi import Depends, HTTPException, Request

from .nextgen.local_runtime import LocalLlamaRuntimeManager
from .nextgen.stuck_detector import StuckDetector
from .nextgen.presets import MODELS, VLMSettings, clean_text


class TurnToken(NamedTuple):
    generation: int
    subgoal_version: int
    force_version: int


def public_url(url):
    try:
        parsed = urlsplit(url)
        return parsed._replace(netloc=parsed.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()
    except ValueError:
        return ""


class ControlPlane:
    def __init__(self, preset="qwen4", enabled=False, interval=15):
        self.backend = config.get_str("ENGINE_BACKEND")
        self._settings = VLMSettings(preset)
        self.runtime = LocalLlamaRuntimeManager(self._settings)
        self.lock = threading.RLock()
        self.active_instruction = ""
        self.instruction_version = 0
        self.instruction_source = self.instruction_updated_at = None
        self.pending_directive = None
        self.force_next_thought = self.paused = False
        self.instruction_history = deque(maxlen=50)
        self.planner = dict(enabled=enabled, preset=preset, interval_steps=interval,
                            running=False, last_error=None, subgoal_version=0,
                            last_updated_at=None, last_latency_ms=None)
        self.generation = 0
        self.force_version = 0
        self.stuck_detector = StuckDetector().snapshot()
        self.clear_plan()

    def settings(self):
        with self.lock:
            return self._settings

    def clear_plan(self):
        with self.lock:
            self.generation += 1
            self.pending_plan = False
            self.planner.update(active_subgoal="", hud_notes="", unstuck_hint="", last_error=None)

    def summary(self):
        with self.lock:
            return dict(planner_enabled=self.planner["enabled"], planner_preset=self.planner["preset"],
                        instruction_version=self.instruction_version, paused=self.paused,
                        active_instruction=self.active_instruction, planner_subgoal=self.planner["active_subgoal"])

    def snapshot(self):
        with self.lock:
            settings = self._settings
            return dict(status="ok", engine_backend=self.backend, **self.summary(), instruction_source=self.instruction_source,
                        instruction_updated_at=self.instruction_updated_at,
                        pending_directive=self.pending_directive, force_next_thought=self.force_next_thought,
                        instruction_history=[dict(i) for i in self.instruction_history],
                        planner=dict(self.planner, model=settings.model_name, api_url=public_url(settings.api_url),
                                     runtime=settings.runtime, ctx_len=settings.ctx_len,
                                     game_vram_reserve_mib=settings.game_vram_reserve_mib,
                                     runtime_status=self.runtime.status_snapshot(),
                                     reasoning_strength=settings.reasoning_strength, inflight=self.planner["running"]),
                        stuck_detector=self.stuck_detector.copy())

    def update(self, instruction, source="api", force=True, reset_session=False):
        with self.lock:
            self.clear_plan()
            self.active_instruction = self.pending_directive = instruction
            self.instruction_version += 1
            self.instruction_source = source
            self.instruction_updated_at = time.time()
            self.force_next_thought = force
            self.instruction_history.append(dict(instruction=instruction, source=source,
                version=self.instruction_version, timestamp=self.instruction_updated_at,
                reset_session=reset_session, updated_at=self.instruction_updated_at))

    def stage_turn_directive(self, user, directive="", force=False, action_only=False):
        with self.lock:
            if action_only:
                return user, False, None
            token = TurnToken(self.generation, self.planner["subgoal_version"], self.force_version)
            parts = []
            if self.pending_directive:
                parts.append(f"[LIVE OBJECTIVE UPDATE v{self.instruction_version}]: {self.pending_directive}")
            if self.pending_plan:
                plan = self.planner
                parts.append(f"[PLANNER SUBGOAL ({plan['preset']})]: {plan['active_subgoal']}")
                if plan["unstuck_hint"]:
                    parts.append(f"[PLANNER UNSTUCK HINT]: {plan['unstuck_hint']}")
            if directive:
                parts.append(directive)
            think = force or self.force_next_thought
            if parts:
                content = user["content"]
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                user = dict(user, content=[*content, {"type": "text", "text": "\n".join(parts)}])
            return user, think, token

    def acknowledge_turn(self, token: TurnToken | None):
        with self.lock:
            if token is None or token.generation != self.generation:
                return
            self.pending_directive = None
            if token.subgoal_version == self.planner["subgoal_version"]:
                self.pending_plan = False
            if token.force_version == self.force_version:
                self.force_next_thought = False


def checked_text(value, name):
    try:
        value = clean_text(value)
    except ValueError:
        raise HTTPException(400, f"Invalid {name}") from None
    if not 0 < len(value) <= 4096:
        raise HTTPException(400, f"Invalid {name}")
    return value


def checked_bool(value):
    if type(value) is not bool:
        raise HTTPException(400, "Expected a JSON boolean")
    return value


def install_routes(app, control, worker, reset_context):
    def authorize(request: Request):
        key = config.get_str("CONTROL_API_KEY")
        if not key:
            return False
        header = request.headers.get("authorization", "")
        if not secrets.compare_digest(header.encode(), f"Bearer {key}".encode()):
            raise HTTPException(401, "Invalid control token", headers={"WWW-Authenticate": "Bearer"})
        return True

    @app.get("/v1/control/state")
    def state():
        return control.snapshot()

    @app.post("/v1/control/instruction", dependencies=[Depends(authorize)])
    def instruction(body: dict):
        text = checked_text(body.get("instruction"), "instruction")
        source = checked_text(body.get("source", "api"), "source")
        force = checked_bool(body.get("force_next_thought", body.get("force_thinking", True)))
        reset = checked_bool(body.get("reset_session", False))
        with reset_context() if reset else nullcontext(), control.lock:
            control.update(text, source, force, reset)
            worker.trigger()
            return control.snapshot()

    @app.post("/v1/control/pause", dependencies=[Depends(authorize)])
    def pause(body: dict | None = None):
        with control.lock:
            control.paused = True
            return control.snapshot()

    @app.post("/v1/control/resume", dependencies=[Depends(authorize)])
    def resume(body: dict | None = None):
        body = body or {}
        force = checked_bool(body.get("force_thinking", False))
        next_thought = checked_bool(body.get("force_next_thought", False))
        with control.lock:
            if force or next_thought:
                control.force_version += 1
                control.force_next_thought = True
            control.paused = False
            return control.snapshot()

    @app.get("/v1/control/planner")
    def planner():
        return control.snapshot()["planner"]

    configure_lock = threading.Lock()

    @app.post("/v1/control/planner")
    def configure(body: dict, request: Request, authenticated=Depends(authorize)):
        if not authenticated and body.keys() & {"preset", "enabled", "api_url", "api_key", "runtime", "ctx_len", "game_vram_reserve_mib"}:
            if not request.client or request.client.host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
                raise HTTPException(403, "Endpoint changes require loopback or control authentication")
        with configure_lock:
            return apply_changes(body)

    def apply_changes(body):
        with control.lock:
            plan = control.planner
            enabled = checked_bool(body.get("enabled", plan["enabled"]))
            trigger = checked_bool(body.get("trigger_now", False))
            preset = body.get("preset", plan["preset"])
            interval = body.get("interval_steps", plan["interval_steps"])
            if not isinstance(preset, str) or preset not in MODELS or type(interval) is not int or interval < 1:
                raise HTTPException(400, "Invalid planner preset or interval_steps")
            current = control.settings()
            overrides = {}
            if "runtime" in body:
                if body["runtime"] not in config.BY_NAME["NEXTGEN_RUNTIME"].choices:
                    raise HTTPException(400, "Invalid runtime")
                overrides["runtime"] = body["runtime"]
            for key, minimum, maximum in (("ctx_len", 2048, 131072), ("game_vram_reserve_mib", 0, 28672)):
                if key in body:
                    if type(body[key]) is not int or not minimum <= body[key] <= maximum:
                        raise HTTPException(400, f"Invalid {key}")
                    overrides[key] = body[key]
            if "model" in body:
                overrides["model"] = checked_text(body["model"], "model")
            if preset != "qwen4" and current.reasoning_strength == "off":
                overrides["reasoning_strength"] = "low"
            if "reasoning_strength" in body:
                if body["reasoning_strength"] not in config.BY_NAME["NEXTGEN_REASONING_STRENGTH"].choices or (
                        body["reasoning_strength"] == "off" and preset != "qwen4"):
                    raise HTTPException(400, "Invalid reasoning_strength")
                overrides["reasoning_strength"] = body["reasoning_strength"]
            if "api_url" in body:
                url = checked_text(body["api_url"], "api_url")
                try:
                    parsed = urlsplit(url)
                    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
                        raise ValueError
                    parsed.port  # Validate port syntax and range.
                except ValueError:
                    raise HTTPException(400, "Invalid api_url") from None
                overrides["api_url"] = url
                if url != current.api_url:
                    # Never forward an existing bearer token to a different endpoint.
                    overrides["api_key"] = None
            if "api_key" in body:
                key = body["api_key"]
                if key is not None and (not isinstance(key, str) or not key.isascii() or not key.isprintable()):
                    raise HTTPException(400, "Invalid api_key")
                overrides["api_key"] = key
            settings = replace(current, preset=preset, **overrides)
            if not enabled or settings != current:
                control.clear_plan()
            control._settings = settings
            plan.update(enabled=enabled, interval_steps=interval, preset=preset)
        control.runtime.configure(settings, disable=body.get("enabled") is False and
                                  control.backend != "nextgen_vlm")
        if trigger:
            worker.trigger()
        return control.snapshot()
