"""OpenAI-compatible wire format shared by both VLM paths."""
from dataclasses import dataclass, field
import json
import re
from urllib import request

from sash import config, special_tokens

MODELS = {
    "qwen4": ("Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B", "qwen4-max", "qwen4-35b-a3b"),
    "muse_glimmer_1_5": ("meta-models/Muse-Glimmer-1.5-30B", "meta-models/Muse-Glimmer-30B"),
    "generic_vlm": ("default",),
}
CONTEXT_LENGTH = {"qwen4": 1_000_000, "muse_glimmer_1_5": 1_000_000}
REASONING_BUDGETS = {"off": 0, "low": 256, "medium": 512, "high": 1024, "xhigh": 2048}


def model_id(preset):
    return config.get_str("NEXTGEN_MODEL") or MODELS[preset][0]


@dataclass(frozen=True)
class VLMSettings:
    preset: str
    model: str | None = None
    api_url: str = field(default_factory=lambda: config.get_str("NEXTGEN_API_URL"))
    api_key: str | None = field(default_factory=lambda: config.get_str("NEXTGEN_API_KEY"), repr=False)
    reasoning_strength: str = field(default_factory=lambda: config.get_str("NEXTGEN_REASONING_STRENGTH"))

    managed: bool = False
    runtime: str = field(default_factory=lambda: config.get_str("NEXTGEN_RUNTIME"))
    game_vram_reserve_mib: int = field(default_factory=lambda: config.get_int("NEXTGEN_GAME_VRAM_RESERVE_MIB"))
    ctx_len: int = field(default_factory=lambda: config.get_int("NEXTGEN_CTX_LEN"))

    @property
    def model_name(self):
        return self.model or model_id(self.preset)

    def request(self, prompt, frames, max_tokens=512):
        payload = build_payload(self.preset, prompt, frames, max_tokens,
                                strength=self.reasoning_strength, model=self.model_name, managed=self.managed)
        if self.managed:
            return complete(payload, api_url=self.api_url, timeout=180, managed=True)
        return complete(payload, api_url=self.api_url, api_key=self.api_key)


def build_payload(preset, prompt, frames, max_tokens=512, strength=None, model=None, *, managed=False):
    options = {}
    strength = strength or config.get_str("NEXTGEN_REASONING_STRENGTH")
    if managed and preset == "qwen4":
        prompt += "\nKeep reasoning concise."
        effort = "high" if strength == "medium" else strength
        options.update(temperature=1.0, top_p=0.95, top_k=20, reasoning_effort=effort,
                       chat_template_kwargs=dict(preserve_thinking=True, reasoning_effort=effort))
    if managed and preset == "muse_glimmer_1_5":
        if strength == "off":
            strength = "low"
        options.update(temperature=1.0, top_p=0.95, top_k=64, reasoning_effort=strength,
                       chat_template_kwargs=dict(reasoning_effort=strength, reasoning_strength=strength))
    if managed:
        budget = REASONING_BUDGETS[strength]
        options["reasoning_budget"] = budget
        max_tokens = max(max_tokens, budget + 768)
    parts = [{"type": "text", "text": prompt}]
    for timestamp, url in frames:
        if preset == "muse_glimmer_1_5":
            parts.append({"type": "text", "text": f"Time: {timestamp - frames[0][0]:.2f}s"})
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return dict(model=model or model_id(preset), messages=[dict(role="user", content=parts)],
                max_tokens=max_tokens, stream=False, **options)


def user_parts(user):
    content = user.get("content", "")
    if isinstance(content, str):
        return content, []
    texts, urls = [], []
    for part in content:
        if part.get("type") == "text":
            texts.append(part.get("text", ""))
        elif part.get("type") == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if isinstance(url, str) and url:
                urls.append(url)
    return "\n".join(texts), urls


_MARKERS = tuple(v for k, v in vars(special_tokens).items() if k.isupper() and isinstance(v, str))
_HEADER = re.compile(r"\[\s*(?:LIVE\s+OBJECTIVE|PLANNER\s+(?:SUBGOAL|UNSTUCK\s+HINT))", re.I)
_THINK = re.compile(r"<think>(.*?)</think>", re.I | re.S)


def clean_text(value):
    if not isinstance(value, str):
        raise ValueError("Expected text")
    lower = value.lower()
    if "<|" in value or any(m in lower for m in _MARKERS):
        raise ValueError("Invalid text")
    value = " ".join(value.splitlines()).strip()
    if _HEADER.search(value):
        raise ValueError("Reserved directive header")
    return value


def split_thinking(value):
    if not isinstance(value, str):
        return "", value
    thoughts = _THINK.findall(value)
    remaining = _THINK.sub("", value).strip()
    if "<think>" in remaining.lower():
        raise ValueError("Incomplete reasoning")
    return " ".join(thoughts), remaining


def _first_object(text):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, end = decoder.raw_decode(text, match.start())
            return obj, text[match.start():end]
        except json.JSONDecodeError:
            continue
    raise json.JSONDecodeError("Expected JSON object", text, 0)


def json_object(value):
    if isinstance(value, str):
        _, value = split_thinking(value)
        return _first_object(value)[0]
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def complete(payload, *, api_url=None, api_key=None, timeout=20, managed=False):
    headers = {"Content-Type": "application/json"}
    if api_url is None and api_key is None:
        api_key = config.get_str("NEXTGEN_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = request.Request(api_url or config.get_str("NEXTGEN_API_URL"), json.dumps(payload).encode(), headers)
    opener = request.build_opener(_NoRedirect, request.ProxyHandler({})) if managed else request.build_opener(_NoRedirect)
    with opener.open(req, timeout=timeout) as response:
        message = json.load(response)["choices"][0]["message"]
        thought = message.get("reasoning_content") or message.get("reasoning")
        content = message.get("content") or ""
        if managed and not content.strip() and thought:
            for key in ("reasoning_content", "reasoning"):
                if message.get(key):
                    try:
                        return _first_object(message[key])[1]
                    except json.JSONDecodeError:
                        continue
            return thought
        return f"<think>{thought}</think>\n{content}" if thought else content
