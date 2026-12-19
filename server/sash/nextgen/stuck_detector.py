import base64
import io
from collections import deque

from PIL import Image


class StuckDetector:
    def __init__(self, window=8):
        self.actions = deque(maxlen=window)
        self.previous = None
        self.stagnant_steps = 0

    def observe(self, action, url=None):
        self.actions.append(action)
        current = None
        if url and url.startswith("data:image/"):
            try:
                with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                    image.draft("L", (32, 32))
                    current = image.resize((16, 16)).convert("L").tobytes()
            except (IndexError, ValueError, OSError, Image.DecompressionBombError):
                pass
        unchanged = current is not None and (self.previous is not None and
            sum(abs(a-b) for a, b in zip(current, self.previous)) <= 3 * 256)
        self.stagnant_steps = self.stagnant_steps + 1 if unchanged else 0
        self.previous = current
        return self.snapshot()

    def snapshot(self):
        ratio = self.actions.count(self.actions[-1]) / len(self.actions) if self.actions else 0
        return dict(is_stuck=self.stagnant_steps >= self.actions.maxlen - 1 and ratio >= .75,
                    stagnant_steps=self.stagnant_steps, repeat_ratio=ratio)
