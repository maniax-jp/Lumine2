"""Single-flight planner. Coalesce triggers while the upstream model is busy."""
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from sash.special_tokens import ACTION_START
from . import presets
from .stuck_detector import StuckDetector


class AsyncNextGenPlanner:
    def __init__(self, control):
        self.control = control
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self.frames = deque(maxlen=6)
        self.thoughts = deque(maxlen=4)
        self.reset()

    def reset(self):
        with self.control.lock:
            self.frames.clear()
            self.thoughts.clear()
            self.steps = 0
            self.context = ""
            self.pending = False
            self.detector = StuckDetector()
            self.control.stuck_detector = self.detector.snapshot()
            self.control.clear_plan()
            self.control.pending_directive = self.control.active_instruction or None

    def observe(self, user, reply, system=""):
        text, urls = presets.user_parts(user)
        thought, _, action = reply.partition(ACTION_START)
        c = self.control
        with c.lock:
            self.steps += 1
            self.context = system or text or self.context
            if urls:
                self.frames.append((time.monotonic(), urls[-1]))
            if thought:
                self.thoughts.append(thought[:512])
            detector = self.detector
        snapshot = detector.observe(action, urls[-1] if urls else None)
        with c.lock:
            if detector is not self.detector:
                return
            newly_stuck = snapshot["is_stuck"] and not c.stuck_detector["is_stuck"]
            c.stuck_detector = snapshot
            if self.pending or newly_stuck or self.steps % c.planner["interval_steps"] == 0:
                self.trigger()

    def trigger(self):
        c = self.control
        with c.lock:
            plan = c.planner
            self.pending = plan["enabled"]
            if not self.pending or not self.frames or plan["running"]:
                return
            self.pending = False
            plan["running"] = True
            prompt = ("Return a JSON object with short strings subgoal, hud_notes and unstuck_hint. "
                      "Choose one concrete next game maneuver.\n"
                      f"Objective: {c.active_instruction or self.context}\n"
                      f"Recent thoughts: {list(self.thoughts)}\nMotion: {c.stuck_detector}")
            self.future = self.pool.submit(self._run, c.generation, c.settings(), prompt, list(self.frames))

    def _run(self, generation, settings, prompt, frames):
        started = time.monotonic()
        try:
            obj = presets.json_object(settings.request(prompt, frames))
            result = {key: obj.get(key, "").strip()[:1024]
                      for key in ("subgoal", "hud_notes", "unstuck_hint")}
            if not result["subgoal"] or any("<|" in value for value in result.values()):
                raise ValueError("Invalid plan")
            result["active_subgoal"] = result.pop("subgoal")
            result["last_error"] = None
        except Exception as exc:
            result = dict(last_error=type(exc).__name__)
        c = self.control
        with c.lock:
            c.planner["running"] = False
            if c.generation == generation:
                c.planner.update(result, last_latency_ms=(time.monotonic() - started) * 1000)
                if not result["last_error"]:
                    c.planner["subgoal_version"] += 1
                    c.planner["last_updated_at"] = time.time()
                    c.pending_plan = True
            if self.pending:
                self.trigger()
