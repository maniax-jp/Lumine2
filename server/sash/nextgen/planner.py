"""Single-flight planner. Coalesce triggers while the upstream model is busy."""
import logging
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
        self.motion_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion")
        self.motion = None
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
            self.control.force_next_thought = bool(self.control.active_instruction)
            self.control.pending_directive = self.control.active_instruction or None

    def observe(self, user, reply, system=""):
        c = self.control
        with c.lock:
            if not c.planner["enabled"]:
                return
            text, urls = presets.user_parts(user)
            thought, _, action = reply.partition(ACTION_START)
            self.steps += 1
            self.context = system or text or self.context
            if urls:
                self.frames.append((time.monotonic(), urls[-1]))
            if thought:
                self.thoughts.append(thought[:512])
            # Keep at most one image in flight, even if decoding falls behind.
            if self.motion is None or self.motion.done():
                self.motion = self.motion_pool.submit(
                    self._motion, self.detector, action, urls[-1] if urls else None)
            retry = c.planner["last_error"] and not c.planner["running"]
            if retry or self.pending or self.steps % c.planner["interval_steps"] == 0:
                self.trigger()

    def _motion(self, detector, action, url):
        c = self.control
        try:
            snapshot = detector.observe(action, url)
            with c.lock:
                if detector is not self.detector or not c.planner["enabled"]:
                    return
                newly_stuck = snapshot["is_stuck"] and not c.stuck_detector["is_stuck"]
                c.stuck_detector = snapshot
                if newly_stuck:
                    self.trigger()
        except Exception:
            logging.exception("Planner motion observation failed")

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
            with self.control.lock:
                if generation != self.control.generation or not self.control.planner["enabled"]:
                    raise OSError("Stale planner request")
                epoch = self.control.runtime.epoch
            settings = self.control.runtime.ensure_ready(settings, epoch)
            if (settings.managed and len(frames) > 1
                    and self.control.runtime.status_snapshot().get("fit_strategy") == "hybrid_vram_sysram_offload"):
                frames = frames[-1:]
            obj = presets.json_object(settings.request(prompt, frames))
            result = {key: presets.clean_text(obj.get(key, ""))[:1024]
                      for key in ("subgoal", "hud_notes", "unstuck_hint")}
            if not result["subgoal"]:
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
