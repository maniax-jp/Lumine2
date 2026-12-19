"""Model client for an already-running Lumine model server.

  Set MODEL_API_URL or MODEL_BASE_URL to connect to the server; there is no
  lifecycle management. Sampling (temperature, top-p) is configured on the
  server and is not sent by this client.

Configuration:
  MODEL_NAME                  model name in requests (default: Lumine2)
  MODEL_API_KEY               bearer token (optional for local servers)
  LUMINE_CONTROL_API_KEY      bearer token for /v1/control/* (the server's
                              CONTROL_API_KEY); MODEL_API_KEY when unset
  MODEL_MAX_TOKENS            default 512
  MODEL_TIMEOUT               request timeout seconds (default 60.0)

Usage:
  with make_model_client() as client:
      content = client.complete(messages)
"""

from ipaddress import IPv6Address, ip_address
import json
import logging
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import orjson
import requests

from lumine2_client.paths import CLIENT_ROOT

_DOTENV_LOADED = False

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL    = "Lumine2"
_COMPLETION_PATH = "/chat/completions"
# The server's /health "reasoning" flag (start.sh --reasoning / --no-reasoning)
# selects the evaluation mode, and each mode has its own prompt ending in
# prompts/modes/:
#   true  -> reasoning: Adaptive Thinking with sparse reasoning history
#   false -> instant:   actions only, a plain sliding window of frames
MODES = {True: "reasoning", False: "instant"}
# Live control plane (/v1/control/*). Servers without it answer 404 or 405.
CONTROL_TIMEOUT_SECONDS = 10.0
PLANNER_PRESETS = ("qwen4", "muse_glimmer_1_5", "generic_vlm")
REASONING_STRENGTHS = ("low", "medium", "high", "xhigh")
# Where the planning model runs: "local_llamacpp" has the server start it on its
# own GPU (llama-server), "external" uses the endpoint in api_url, and "auto"
# runs it locally when the server has the model files.
PLANNER_RUNTIMES = ("auto", "local_llamacpp", "external")
# VRAM the server leaves free for the game when it sizes a local model (MiB).
DEFAULT_GAME_VRAM_RESERVE_MIB = 10240
GAME_VRAM_RESERVE_MIB_RANGE = (0, 28672)
PLANNER_CTX_LEN_RANGE = (2048, 1048576)
PLANNER_FIELDS = ("enabled", "preset", "model", "api_url", "api_key", "interval_steps",
                  "reasoning_strength", "trigger_now", "runtime", "game_vram_reserve_mib", "ctx_len")
_PLANNER_INT_RANGES = {"game_vram_reserve_mib": GAME_VRAM_RESERVE_MIB_RANGE, "ctx_len": PLANNER_CTX_LEN_RANGE}
# /health fields that mirror the control state piggybacked on completions.
_HEALTH_CONTROL_FIELDS = ("instruction_version", "paused", "active_instruction", "planner_subgoal",
                          "planner_enabled", "planner_preset")


class ControlPlaneUnavailable(RuntimeError):
    """The server has no /v1/control/* routes (a legacy server)."""


class ControlRequestError(RuntimeError):
    """A control request failed. ``status`` is the HTTP status, or None without a reply."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status

    @property
    def transient(self):
        """Whether the same request may succeed later: no reply, 408, 429 or 5xx."""
        return self.status is None or self.status in (408, 429) or self.status >= 500


class ControlState(dict):
    """A control state, with the client's count of control writes when its request began.

    A request that began before a later write (pause, resume, instruction or
    planner) finished may describe the server as it was before that write, so
    ``sequence`` lets a reader tell such a state from a current one.
    """

    __slots__ = ("sequence",)

    def __init__(self, state, sequence):
        super().__init__(state)
        self.sequence = sequence


def check_planner_runtime_fields(fields):
    """Raise ValueError for a runtime, game_vram_reserve_mib or ctx_len the server would refuse.

    Fields that are absent or None are not checked: they are not sent.
    """
    runtime = fields.get("runtime")
    if runtime is not None and (not isinstance(runtime, str) or runtime not in PLANNER_RUNTIMES):
        raise ValueError(f"runtime must be one of {', '.join(PLANNER_RUNTIMES)}")
    for name, (low, high) in _PLANNER_INT_RANGES.items():
        value = fields.get(name)
        if value is not None and (type(value) is not int or not low <= value <= high):
            raise ValueError(f"{name} must be an integer from {low} to {high}")


def make_model_client(*, endpoint=None):
    """Return a context manager that yields a ready ModelClient."""
    _load_dotenv()
    if endpoint is None:
        endpoint = _getenv("MODEL_API_URL", "MODEL_BASE_URL", default=DEFAULT_BASE_URL)
    return ModelClient(
        api_url=endpoint,
        model=_getenv("MODEL_NAME", default=DEFAULT_MODEL),
        api_key=_getenv("MODEL_API_KEY"),
        control_api_key=_getenv("LUMINE_CONTROL_API_KEY"),
        max_tokens=int(_getenv("MODEL_MAX_TOKENS", default="512")),
        timeout=float(_getenv("MODEL_TIMEOUT", default="60.0")),
    )



class ModelClient:
    """Thin OpenAI-compatible /v1/chat/completions client."""

    def __init__(self, api_url, model, api_key=None, max_tokens=512, timeout=60.0, *, control_api_key=None):
        self.api_url = normalize_endpoint(api_url)
        self.model = model
        self.api_key = api_key
        # Sent to /v1/control/* instead of api_key when the server's control
        # writes have their own token (CONTROL_API_KEY on the server).
        self.control_api_key = control_api_key
        endpoint = urlsplit(self.api_url)
        if endpoint.scheme == "http" and not _is_loopback(endpoint.hostname):
            for name, key in (("MODEL_API_KEY", api_key), ("LUMINE_CONTROL_API_KEY", control_api_key)):
                if key:
                    logging.getLogger(__name__).warning(
                        "%s will be sent over unencrypted HTTP to a non-loopback host. "
                        "Use HTTPS to protect it.", name)
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._session = requests.Session()
        self._session_lock = threading.Lock()
        self._active_requests = 0
        self._closing = False
        self.server_reasoning = None
        self.last_reasoning_context = None
        self.last_request_timing = None
        # None until /health is read; False for servers without /v1/control/*.
        self.server_control_plane = None
        self.engine_backend = None
        # Latest control state seen: a full /v1/control/* reply, or the short
        # "control" object attached to a completion. Replaced, never mutated.
        self.last_control_state = None
        # Control writes finished so far. A reply to a request that began
        # before the latest write is out of date and is never published.
        self._control_lock = threading.Lock()
        self._control_sequence = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Close now, or let the last in-flight request close its own session."""
        with self._session_lock:
            if self._closing:
                return
            self._closing = True
            if self._active_requests == 0:
                self._session.close()

    def _request(self, method, url, **kwargs):
        # StopController may abandon its wait while requests is still blocked.
        # Never close or reuse that session until the worker has returned.
        with self._session_lock:
            if self._closing:
                raise RuntimeError("Model client is closed")
            self._active_requests += 1
        try:
            response = getattr(self._session, method)(url, allow_redirects=False, **kwargs)
            if 300 <= response.status_code < 400:
                raise requests.HTTPError(
                    f"Model API returned HTTP {response.status_code}. Redirects are disabled. Use the final endpoint URL.",
                    response=response,
                )
            return response
        finally:
            with self._session_lock:
                self._active_requests -= 1
                if self._closing and self._active_requests == 0:
                    self._session.close()

    @property
    def mode(self):
        """Evaluation mode chosen by the server, set by check_server_config()."""
        return MODES.get(self.server_reasoning)

    @property
    def reasoning_history(self):
        return self.server_reasoning is True

    def _service_route(self, suffix):
        parts = urlsplit(self.api_url)
        if not parts.path.endswith(_COMPLETION_PATH):
            raise ValueError("Model API URL must end with /chat/completions")
        mount = parts.path.removesuffix(_COMPLETION_PATH).removesuffix("/v1")
        return parts._replace(path=mount + suffix).geturl()

    def _authorization(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _control_authorization(self):
        key = self.control_api_key or self.api_key
        return {"Authorization": f"Bearer {key}"} if key else {}

    @property
    def secrets(self):
        """The configured bearer tokens, for removing them from text shown elsewhere."""
        return tuple(key for key in (self.api_key, self.control_api_key) if key)

    @property
    def control_sequence(self):
        """Number of control writes this client has finished, whatever their outcome."""
        return self._control_sequence

    def _publish_control(self, state, sequence, *, write=False):
        """Wrap a reported state and make it the latest one, unless it is out of date.

        The reply to a write always counts: it is the server's answer to the
        latest thing this client asked for.
        """
        state = ControlState(state, sequence)
        with self._control_lock:
            if write or sequence == self._control_sequence:
                self.last_control_state = state
        return state

    def check_server_config(self, *, log_path):
        """Validate server-owned context policy, select the mode, and log it."""
        health_url = self._service_route("/health")
        sequence = self.control_sequence
        try:
            response = self._request("get", health_url, headers=self._authorization(), timeout=self.timeout)
            response.raise_for_status()
            health = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Cannot read model server configuration at {health_url}: {exc}") from exc

        if not isinstance(health, dict):
            raise RuntimeError("Server /health must return a JSON object")
        reasoning = health.get("reasoning")
        if type(reasoning) is not bool:
            raise RuntimeError("Server /health must expose a boolean \"reasoning\" "
                               "(start the server with --reasoning or --no-reasoning)")
        mode = MODES[reasoning]
        required = ["reasoning", "force_thinking_steps", "action_window_frames", "max_len"]
        if reasoning:
            required.append("reasoning_history_rounds")
        missing = [key for key in required if key not in health]
        if missing:
            raise RuntimeError(f"Server /health must expose {', '.join(missing)} in {mode} mode")
        config = {key: health[key] for key in required}
        if type(config["force_thinking_steps"]) is not int:
            raise RuntimeError("Server /health must expose integer force_thinking_steps")
        if reasoning:
            rounds = config["reasoning_history_rounds"]
            if type(rounds) is not int or rounds < 0:
                raise RuntimeError("Server /health must expose reasoning_history_rounds >= 0")
        sampling_keys = ["action_temperature", "action_top_p"]
        if reasoning:
            sampling_keys = ["reasoning_temperature", "reasoning_top_p", *sampling_keys]
        for key in sampling_keys:
            if key in health:
                config[key] = health[key]
        print(f"Model server configuration ({mode} mode): "
              + json.dumps(config, ensure_ascii=False), flush=True)

        config_path = Path(str(log_path) + ".server.jsonl")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "api_url": self.api_url,
            "mode": mode,
            "reasoning": reasoning,
            "server_config": config,
        }
        with config_path.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.server_reasoning = reasoning
        self._read_health_control(health, sequence)
        return config

    def _read_health_control(self, health, sequence):
        """Record the optional control-plane fields; legacy servers have none."""
        self.server_control_plane = health.get("control_plane") is True
        backend = health.get("engine_backend")
        self.engine_backend = backend if isinstance(backend, str) else None
        if self.server_control_plane:
            self._publish_control({key: health[key] for key in _HEALTH_CONTROL_FIELDS if key in health}, sequence)

    def get_health(self):
        """Return the server's /health object and refresh the control-plane flags."""
        health_url = self._service_route("/health")
        sequence = self.control_sequence
        try:
            response = self._request("get", health_url, headers=self._authorization(),
                                     timeout=min(self.timeout, CONTROL_TIMEOUT_SECONDS))
            response.raise_for_status()
            health = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Cannot read model server health at {health_url}: {exc}") from exc
        if not isinstance(health, dict):
            raise RuntimeError("Server /health must return a JSON object")
        self._read_health_control(health, sequence)
        return health

    def _control(self, method, suffix, payload=None):
        """Call a /v1/control/* route and return the control state it replies with."""
        url = self._service_route("/v1/control/" + suffix)
        kwargs = dict(headers=self._control_authorization(), timeout=min(self.timeout, CONTROL_TIMEOUT_SECONDS))
        write = method == "post"
        if write:
            kwargs["headers"] = {"Content-Type": "application/json", **kwargs["headers"]}
            kwargs["data"] = orjson.dumps(payload or {})
        sequence = self.control_sequence
        try:
            try:
                response = self._request(method, url, **kwargs)
            except requests.RequestException as exc:
                refused = getattr(getattr(exc, "response", None), "status_code", None)
                raise ControlRequestError(f"Control request to {url} failed: {exc}",
                                          refused if isinstance(refused, int) else None) from exc
        finally:
            if write:
                # Even a write whose reply was lost may have reached the server:
                # replies to requests that began before now are out of date.
                with self._control_lock:
                    self._control_sequence += 1
        status = response.status_code
        if status in (404, 405):
            self.server_control_plane = False
            raise ControlPlaneUnavailable(
                f"The server has no live control plane ({url} returned HTTP {status}).")
        if status >= 400:
            raise ControlRequestError(
                f"Control request to {url} returned HTTP {status}: {response.text[:500]}", status)
        try:
            state = orjson.loads(response.content)
        except ValueError as exc:
            raise ControlRequestError(f"Control request to {url} returned invalid JSON") from exc
        if not isinstance(state, dict):
            raise ControlRequestError(f"Control request to {url} must return a JSON object")
        self.server_control_plane = True
        backend = state.get("engine_backend")
        if isinstance(backend, str):
            self.engine_backend = backend
        return self._publish_control(state, sequence, write=write)

    def get_control_state(self):
        return self._control("get", "state")

    def update_instruction(self, instruction, *, source="client", force_thinking=True, reset_session=False):
        """Change the live objective; by default without resetting server memory."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a non-empty string")
        return self._control("post", "instruction", {
            "instruction": instruction.strip(), "source": source,
            "force_thinking": bool(force_thinking), "reset_session": bool(reset_session)})

    def pause_agent(self):
        return self._control("post", "pause", {})

    def resume_agent(self, *, force_thinking=False):
        return self._control("post", "resume", {"force_thinking": True} if force_thinking else {})

    def get_planner_config(self):
        return self._control("get", "planner")

    def update_planner_config(self, **fields):
        """Partially update the Next-Gen Planner; fields left as None are not sent.

        runtime, game_vram_reserve_mib and ctx_len are checked here, so a value
        the server would refuse raises ValueError without a request.
        """
        unknown = sorted(set(fields) - set(PLANNER_FIELDS))
        if unknown:
            raise TypeError(f"Unknown planner settings: {', '.join(unknown)}")
        check_planner_runtime_fields(fields)
        return self._control("post", "planner",
                             {key: value for key, value in fields.items() if value is not None})

    def reset(self) -> None:
        """Call POST /reset on the server to clear KV cache and history."""
        self.last_reasoning_context = None
        self.last_request_timing = None
        reset_url = self._service_route("/reset")
        try:
            self._request("post", reset_url, headers=self._authorization(), timeout=10).raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Server reset failed: {exc}") from exc


    def complete(self, messages: list, model=None, *, observation_index=None,
                 directive=None, force_thinking=None) -> str:
        from time import perf_counter, time as wall_time

        self.last_reasoning_context = None
        self.last_request_timing = None
        control_sequence = self.control_sequence
        payload = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        # Optional control-plane fields; never sent unless the caller asks.
        if directive is not None:
            payload["directive"] = directive
        if force_thinking is not None:
            payload["force_thinking"] = bool(force_thinking)
        headers = {"Content-Type": "application/json", **self._authorization()}
        if self.reasoning_history:
            payload["include_reasoning_context"] = True
            if observation_index is not None:
                # The server keeps this field in its history, so logged
                # reasoning rounds can be matched to locally saved frames.
                payload["messages"] = [dict(message) for message in messages]
                payload["messages"][-1]["observation_index"] = observation_index
        else:
            # Instant mode: the server forces <|action_start|> and masks all
            # thought markers (action_only_v1), so replies are actions only.
            payload["action_only"] = True
        encode_started = perf_counter()
        encoded_payload = orjson.dumps(payload)
        encode_ms = (perf_counter() - encode_started) * 1000
        request_id = uuid.uuid4().hex
        headers["X-Evaluation-Request-Id"] = request_id
        try:
            timing = {
                "request_id": request_id,
                "request_bytes": len(encoded_payload),
                "request_json_encode_ms": encode_ms,
                "request_started_at_unix": wall_time(),
                "request_started_monotonic": perf_counter(),
            }
            # Publish immutable snapshots so StopController teardown never races dict mutation.
            self.last_request_timing = dict(timing)
            try:
                resp = self._request("post", self.api_url, data=encoded_payload, headers=headers, timeout=self.timeout)
            finally:
                timing.update(
                    response_received_at_unix=wall_time(),
                    response_received_monotonic=perf_counter(),
                )
                self.last_request_timing = dict(timing)
            resp.raise_for_status()
            timing["response_bytes"] = len(resp.content)
            server_timing = resp.headers.get("X-Evaluation-Timing")
            if isinstance(server_timing, str):
                try:
                    parsed_timing = orjson.loads(server_timing)
                    if isinstance(parsed_timing, dict):
                        timing["server_timing"] = parsed_timing
                except ValueError:
                    pass  # Diagnostic headers must not break inference.
            decode_started = perf_counter()
            body = orjson.loads(resp.content)
            timing["response_json_decode_ms"] = (perf_counter() - decode_started) * 1000
            self.last_request_timing = dict(timing)
        except requests.HTTPError as exc:
            status = exc.response.status_code
            if 300 <= status < 400:
                raise RuntimeError(str(exc)) from exc
            raise RuntimeError(
                f"Model API HTTP {status}: {exc.response.text[:500]}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Model API request failed: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected API response: {json.dumps(body)[:500]}"
            ) from exc

        # Control-plane servers attach their live state to every completion.
        control = body.get("control") if isinstance(body, dict) else None
        if isinstance(control, dict):
            # Dropped when a pause, resume or instruction update finished while
            # this request was in flight: its state is from before that write.
            self._publish_control(control, control_sequence)
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model API returned an empty message")
        if not self.reasoning_history:
            # Instant mode: the server owns the sliding window; nothing to track here.
            return content
        # The server returns the sparse reasoning prefix it actually used, as
        # text with image_ref placeholders; images live in the observation log.
        context = body.get("reasoning_context")
        if not isinstance(context, dict) or not isinstance(context.get("history"), list):
            raise RuntimeError("Server must return reasoning_context.history in reasoning mode")
        self.last_reasoning_context = context
        return content



def normalize_endpoint(value):
    """Accept a server root, a v1 root, or a canonical or legacy chat endpoint."""
    raw = value.strip()
    parsed = urlsplit(raw)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or any(ch in raw for ch in "?#\\")
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw)):
        raise ValueError("expected an HTTP or HTTPS server URL without credentials, query or fragment")
    port = parsed.port
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("server port is outside the supported range")
    path = parsed.path.rstrip("/")
    if not path.endswith(_COMPLETION_PATH):
        if not path.endswith("/v1"):
            path += "/v1"
        path += _COMPLETION_PATH
    return parsed._replace(path=path).geturl()


def _is_loopback(hostname):
    if hostname.removesuffix(".") == "localhost":
        return True
    try:
        address = ip_address(hostname)
    except ValueError:
        return False
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def _getenv(*names, default=None):
    for name in names:
        v = os.environ.get(name)
        if v:
            return v
    return default


def _load_dotenv():
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    protected = set(os.environ)
    for path in _dotenv_candidates():
        _load_file(path, protected)


def _dotenv_candidates():
    return [CLIENT_ROOT / ".env", Path.cwd() / ".env"]


def _load_file(path, protected):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key or key in protected:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ[key] = val
