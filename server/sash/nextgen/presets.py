"""OpenAI-compatible wire format shared by both VLM paths."""
from dataclasses import dataclass, field
import json
import re
from urllib import request

from sash import config

MODELS = {
    "qwen4": ("Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B", "qwen4-max", "qwen4-35b-a3b"),
    "muse_glimmer_1_5": ("meta-models/Muse-Glimmer-1.5-30B", "meta-models/Muse-Glimmer-30B"),
    "generic_vlm": ("default",),
}
CONTEXT_LENGTH = {"qwen4": 1_000_000, "muse_glimmer_1_5": 1_000_000}


def model_id(preset):
    return config.get_str("NEXTGEN_MODEL") or MODELS[preset][0]


@dataclass(frozen=True)
class VLMSettings:
    preset: str
    model: str | None = None
    api_url: str = field(default_factory=lambda: config.get_str("NEXTGEN_API_URL"))
    api_key: str | None = field(default_factory=lambda: config.get_str("NEXTGEN_API_KEY"), repr=False)
    reasoning_strength: str = field(default_factory=lambda: config.get_str("NEXTGEN_REASONING_STRENGTH"))

    @property
    def model_name(self):
        return self.model or model_id(self.preset)

    def request(self, prompt, frames, max_tokens=512):
        payload = build_payload(self.preset, prompt, frames, max_tokens,
                                strength=self.reasoning_strength, model=self.model_name)
        return complete(payload, api_url=self.api_url, api_key=self.api_key)


def build_payload(preset, prompt, frames, max_tokens=512, strength=None, model=None):
    options = {}
    if preset == "qwen4":
        prompt += "\nKeep reasoning concise."
        options.update(temperature=1.0, top_p=0.95, top_k=20)
    if preset == "muse_glimmer_1_5":
        strength = strength or config.get_str("NEXTGEN_REASONING_STRENGTH")
        options["chat_template_kwargs"] = {"reasoning_strength": strength}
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


def json_object(value):
    if isinstance(value, str):
        value = json.loads(re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", value.strip(), flags=re.I))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def complete(payload, *, api_url=None, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_url is None and api_key is None:
        api_key = config.get_str("NEXTGEN_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = request.Request(api_url or config.get_str("NEXTGEN_API_URL"), json.dumps(payload).encode(), headers)
    with request.build_opener(_NoRedirect).open(req, timeout=20) as response:
        return json.load(response)["choices"][0]["message"]["content"]
