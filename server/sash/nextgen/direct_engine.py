import time
from http.client import HTTPException
from collections import deque

from sash.special_tokens import ACTION_START, THOUGHT_START, THOUGHT_END
from . import presets
from .action_bridge import ActionBridge, IDLE


class DirectEngine:
    def __init__(self, preset, runtime=None):
        self.runtime = runtime
        self.preset = preset
        self.frames = deque(maxlen=6)
        self.bridge = ActionBridge()
        self.last_error = self.last_parse_error = None

    def turn(self, system, user, objective, force, action_only, max_tokens, settings=None):
        settings = settings or presets.VLMSettings(self.preset)
        self.last_error = self.last_parse_error = None
        text, urls = presets.user_parts(user)
        now = time.monotonic()
        for i, url in enumerate(urls):
            self.frames.append((now - .2 * (len(urls) - i - 1), url))
        prompt = (f"{system}\nCurrent objective: {objective}\n{text}\n"
                  "Control the game from the newest frame. Return only JSON with relative integer "
                  "dx, dy, wheel and keys (e.g. W, Space, LB), or target [x,y] in 0..1 instead "
                  "of deltas. Use slices instead of keys for six successive key lists.")
        if force:
            prompt += " Reassess the objective and scene before choosing the action."
        if self.runtime:
            try:
                settings = self.runtime.direct_settings(settings)
                if settings is None:
                    self.last_error = self.runtime.status_snapshot()["last_error"]
                    return IDLE
            except OSError as exc:
                self.last_error = type(exc).__name__
                return IDLE
        for _ in range(2):
            try:
                thought, value = presets.split_thinking(settings.request(prompt, list(self.frames), max_tokens))
                reply = self.bridge.convert(value)
                if thought and not action_only and reply.startswith(ACTION_START):
                    thought = presets.clean_text(thought)[:512]
                    if thought:
                        reply = THOUGHT_START + thought + THOUGHT_END + reply
                return reply[reply.index(ACTION_START):] if action_only else reply
            except (ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError) as exc:
                self.last_parse_error = type(exc).__name__
                prompt += " Previous output invalid. Return a single valid action object."
            except (OSError, HTTPException) as exc:
                self.last_error = type(exc).__name__
                break
        self.last_error = self.last_error or self.last_parse_error
        return IDLE
