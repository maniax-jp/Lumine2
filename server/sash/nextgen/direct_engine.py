import time
from http.client import HTTPException
from collections import deque

from sash.special_tokens import ACTION_START
from . import presets
from .action_bridge import ActionBridge, IDLE


class DirectEngine:
    def __init__(self, preset):
        self.preset = preset
        self.frames = deque(maxlen=6)
        self.bridge = ActionBridge()
        self.last_parse_error = None

    def turn(self, system, user, objective, force, action_only, max_tokens, settings=None):
        settings = settings or presets.VLMSettings(self.preset)
        self.last_parse_error = None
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
        for _ in range(2):
            try:
                reply = self.bridge.convert(settings.request(prompt, list(self.frames), max_tokens))
                return reply[reply.index(ACTION_START):] if action_only else reply
            except (ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError) as exc:
                self.last_parse_error = type(exc).__name__
                prompt += " Previous output invalid. Return a single valid action object."
            except (OSError, HTTPException):
                break
        return IDLE
