"""Translate one upstream decision into a validated motor command."""
import math

from sash.protocol.action_validation import FORMAT_MAPPING, MAX_MOUSE_DELTA, MAX_WHEEL_DELTA, parse_output
from sash.special_tokens import ACTION_START, ACTION_END, ACTION_SEP, IM_END
from .presets import json_object

IDLE = ACTION_START + "0 0 0" + ACTION_SEP * 6 + ACTION_END
_KEYS = {v.casefold(): k for k, v in FORMAT_MAPPING.items()}
_KEYS.update({k.casefold(): k for k in FORMAT_MAPPING})
_KEYS.update({"esc": "Esc", "escape": "Esc", "return": "Enter", "spacebar": "Space"})


def _keys(names):
    if not isinstance(names, list):
        raise ValueError("Expected key list")
    return " ".join(dict.fromkeys(_KEYS[str(k).casefold()] for k in names if str(k).casefold() in _KEYS))


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected finite number")
    return value


def _bounded(n, limit=MAX_MOUSE_DELTA):
    return max(-limit, min(limit, round(_number(n))))


class ActionBridge:
    def __init__(self, gain=1000):
        self.gain = gain

    def convert(self, value):
        if isinstance(value, str) and ACTION_START in value:
            reply = value.strip().removesuffix(IM_END)
        else:
            obj = json_object(value)
            if not obj.keys() & {"keys", "slices", "target", "target_x", "target_1000", "dx", "dy", "wheel"}:
                raise ValueError("Missing action")
            dx, dy = obj.get("dx", 0), obj.get("dy", 0)
            targets = obj.keys() & {"target", "target_1000"}
            separate = "target_x" in obj or "target_y" in obj
            if len(targets) + separate > 1:
                raise ValueError("Conflicting targets")
            if targets or separate:
                coords = [obj.get("target_x"), obj.get("target_y")] if separate else obj[next(iter(targets))]
                x, y = map(_number, coords)
                scale = 1000 if "target_1000" in obj else 1
                if min(x, y) < 0 or max(x, y) > scale:
                    raise ValueError("Target outside screen")
                dx, dy = ((v / scale - .5) * self.gain for v in (x, y))
            wheel = _bounded(obj.get("wheel", 0), MAX_WHEEL_DELTA)
            slices = obj.get("slices", [obj.get("keys", [])] * 6)
            if not isinstance(slices, list) or len(slices) > 6:
                raise ValueError("Expected up to six slices")
            mouse = f"{_bounded(dx)} {_bounded(dy)} {wheel}"
            reply = ACTION_START + mouse + "".join(
                ACTION_SEP + _keys(keys) for keys in slices + [[]] * (6 - len(slices))
            ) + ACTION_END
        parse_output(reply)
        return reply
