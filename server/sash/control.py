"""Live objectives share a short lock with planner publication, never network I/O."""
import threading
import time
from collections import deque

from fastapi import HTTPException

from .nextgen.stuck_detector import StuckDetector
from .nextgen.presets import MODELS


class ControlPlane:
    def __init__(self, preset="qwen4", enabled=False, interval=15):
        self.lock = threading.RLock()
        self.active_instruction = ""
        self.instruction_version = 0
        self.instruction_source = self.instruction_updated_at = None
        self.pending_directive = None
        self.force_next_thought = self.paused = False
        self.instruction_history = deque(maxlen=50)
        self.planner = dict(enabled=enabled, preset=preset, interval_steps=interval,
                            running=False, last_error=None)
        self.generation = 0
        self.stuck_detector = StuckDetector().snapshot()
        self.clear_plan()

    def clear_plan(self):
        with self.lock:
            self.generation += 1
            self.pending_plan = False
            self.planner.update(active_subgoal="", hud_notes="", unstuck_hint="", last_error=None)

    def summary(self):
        with self.lock:
            return dict(instruction_version=self.instruction_version, paused=self.paused,
                        active_instruction=self.active_instruction, planner_subgoal=self.planner["active_subgoal"])

    def snapshot(self):
        with self.lock:
            return dict(**self.summary(), instruction_source=self.instruction_source,
                        instruction_updated_at=self.instruction_updated_at,
                        pending_directive=self.pending_directive, force_next_thought=self.force_next_thought,
                        instruction_history=[dict(i) for i in self.instruction_history],
                        planner=self.planner.copy(), stuck_detector=self.stuck_detector.copy())

    def update(self, instruction, source="api", force=True):
        with self.lock:
            self.clear_plan()
            self.active_instruction = self.pending_directive = instruction
            self.instruction_version += 1
            self.instruction_source = source
            self.instruction_updated_at = time.time()
            self.force_next_thought = force
            self.instruction_history.append(dict(instruction=instruction, source=source,
                version=self.instruction_version, updated_at=self.instruction_updated_at))

    def consume_turn_directive(self, user, directive="", force=False, action_only=False):
        with self.lock:
            parts = []
            if self.pending_directive:
                parts.append(f"[LIVE OBJECTIVE UPDATE v{self.instruction_version}]: {self.pending_directive}")
            if self.pending_plan:
                plan = self.planner
                parts.append(f"[PLANNER SUBGOAL ({plan['preset']})]: {plan['active_subgoal']}")
                if plan["unstuck_hint"]:
                    parts.append(plan["unstuck_hint"])
            if directive and not action_only:
                parts.append(directive)
            think = not action_only and (force or self.force_next_thought)
            self.pending_directive = None
            self.pending_plan = self.force_next_thought = False
            if parts:
                content = user["content"]
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                user = dict(user, content=[*content, {"type": "text", "text": "\n".join(parts)}])
            return user, think


def checked_text(value, name):
    if not isinstance(value, str) or not 0 < len(value.strip()) <= 4096 or "<|" in value:
        raise HTTPException(400, f"Invalid {name}")
    return value.strip()


def checked_bool(value):
    if type(value) is not bool:
        raise HTTPException(400, "Expected a JSON boolean")
    return value


def install_routes(app, control, worker):
    @app.get("/v1/control/state")
    def state():
        return control.snapshot()

    @app.post("/v1/control/instruction")
    def instruction(body: dict):
        text = checked_text(body.get("instruction"), "instruction")
        source = checked_text(body.get("source", "api"), "source")
        force = checked_bool(body.get("force_next_thought", body.get("force_thinking", True)))
        with control.lock:
            control.update(text, source, force)
            worker.trigger()
            return control.snapshot()

    @app.post("/v1/control/pause")
    def pause():
        with control.lock:
            control.paused = True
            return control.snapshot()

    @app.post("/v1/control/resume")
    def resume():
        with control.lock:
            control.paused = False
            return control.snapshot()

    @app.get("/v1/control/planner")
    def planner():
        return control.snapshot()["planner"]

    @app.post("/v1/control/planner")
    def configure(body: dict):
        with control.lock:
            plan = control.planner
            enabled = checked_bool(body.get("enabled", plan["enabled"]))
            trigger = checked_bool(body.get("trigger_now", False))
            preset = body.get("preset", plan["preset"])
            interval = body.get("interval_steps", plan["interval_steps"])
            if not isinstance(preset, str) or preset not in MODELS or type(interval) is not int or interval < 1:
                raise HTTPException(400, "Invalid planner preset or interval_steps")
            if not enabled or preset != plan["preset"]:
                control.clear_plan()
            plan.update(enabled=enabled, interval_steps=interval, preset=preset)
            if trigger:
                worker.trigger()
            return plan.copy()
