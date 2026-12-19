"""Live Web Steering HUD: a local control panel for the running agent.

The page talks only to this server, which forwards to the model server, so the
browser never makes a cross-origin request. Standard library only.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
import json
import re
import sys
import threading
from urllib.parse import urlsplit

from lumine2_client.model.client import (ControlPlaneUnavailable, PLANNER_PRESETS, REASONING_STRENGTHS,
                                         _is_loopback)
from lumine2_client.steering import clean_instruction, summarize_state

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 64 * 1024
_DRAIN_LIMIT_BYTES = 1024 * 1024   # larger refused bodies end the connection unread

# One-click planner setups. The engine backend itself (sash, hybrid or
# nextgen_vlm) is chosen when the server starts; these configure its planner.
QUICK_PRESETS = {
    "sash_only": {"label": "SASH Only", "planner": {"enabled": False}},
    "hybrid_qwen4": {"label": "Hybrid: SASH + Qwen4-35B-A3B",
                     "planner": {"enabled": True, "preset": "qwen4"}},
    "hybrid_muse_glimmer": {"label": "Hybrid: SASH + MuseGlimmer 1.5",
                            "planner": {"enabled": True, "preset": "muse_glimmer_1_5"}},
    "direct_vlm": {"label": "Direct VLM", "planner": {"enabled": True, "preset": "generic_vlm"}},
}
_PRESET_TO_QUICK = {"qwen4": "hybrid_qwen4", "muse_glimmer_1_5": "hybrid_muse_glimmer",
                    "generic_vlm": "direct_vlm"}
# The API key of a planner endpoint is deliberately not settable from a browser.
_HUD_PLANNER_FIELDS = {"enabled": bool, "preset": str, "model": str, "api_url": str,
                       "interval_steps": int, "reasoning_strength": str, "trigger_now": bool}
REDACTED = "[redacted]"
_BEARER = re.compile(r"\b(bearer)\s+[A-Za-z0-9._~+/=-]+", re.I)
_URL_USERINFO = re.compile(r"\b(https?://)[^\s/@\"'<>]+@", re.I)
_URL_QUERY = re.compile(r"\b(https?://[^\s?#\"'<>]+)\?[^\s#\"'<>]*", re.I)


def redact(text, secrets=()):
    """Remove credentials from text about a failed request before a browser sees it.

    The model server's error text is forwarded to the page. It may repeat a
    bearer token, or a URL that carries a key in its query or user part.
    """
    text = str(text)
    for secret in sorted((secret for secret in secrets if secret), key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    text = _BEARER.sub(rf"\1 {REDACTED}", text)
    text = _URL_USERINFO.sub(r"\1", text)
    return _URL_QUERY.sub(rf"\1?{REDACTED}", text)


def clean_hud_address(host, port):
    """Return the trimmed --hud-host, or raise ValueError naming the option at fault."""
    if not 1 <= port <= 65535:
        raise ValueError("--hud-port must be between 1 and 65535")
    host = host.strip()
    if len(host) > 2 and host[0] == "[" and host[-1] == "]":
        host = host[1:-1]  # an IPv6 address written as in a URL
    if not host:
        raise ValueError("--hud-host must not be empty")
    if any(ch.isspace() or ch in "/\\@?#[]" or ord(ch) < 32 or ord(ch) == 127 for ch in host):
        raise ValueError("--hud-host must be a host name or an IP address")
    return host


def _is_address(host):
    try:
        ip_address(host)
    except ValueError:
        return False
    return True


def _is_any_address(host):
    """Whether this bind address means every address of the computer (0.0.0.0, ::)."""
    return _is_address(host) and ip_address(host).is_unspecified


def host_allowed(headers, allowed_hosts, any_address):
    """Whether a request's Host headers name this HUD.

    Another site can point its own domain at this computer (DNS rebinding) so
    that a browser treats its page and the HUD as one origin. The Host header
    then still carries that domain. Accepted are loopback names, the names in
    allowed_hosts and, for a HUD on every address, any IP address: an address,
    unlike a name, cannot be re-pointed by another site.
    """
    if len(headers) != 1:
        return False
    try:
        host = urlsplit("//" + headers[0]).hostname
    except ValueError:
        return False
    if not host:
        return False
    host = host.rstrip(".").lower()
    return _is_loopback(host) or host in allowed_hosts or (any_address and _is_address(host))


class HudError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def quick_preset_of(planner):
    """Name of the quick preset that matches a summarized planner, if any."""
    if planner.get("enabled") is False:
        return "sash_only"
    if planner.get("enabled") is True:
        return _PRESET_TO_QUICK.get(planner.get("preset"))
    return None


def planner_update(payload):
    """Validate a browser's planner request and return the fields for the server."""
    fields = {}
    quick = payload.get("quick_preset")
    if quick is not None:
        if quick not in QUICK_PRESETS:
            raise HudError(400, f"Unknown quick preset: {quick!r}")
        fields.update(QUICK_PRESETS[quick]["planner"])
    for key, kind in _HUD_PLANNER_FIELDS.items():
        value = payload.get(key)
        if value is None:
            continue
        if type(value) is not kind:
            raise HudError(400, f"{key} must be {kind.__name__}")
        fields[key] = value
    if "preset" in fields and fields["preset"] not in PLANNER_PRESETS:
        raise HudError(400, f"preset must be one of {', '.join(PLANNER_PRESETS)}")
    if "reasoning_strength" in fields and fields["reasoning_strength"] not in REASONING_STRENGTHS:
        raise HudError(400, f"reasoning_strength must be one of {', '.join(REASONING_STRENGTHS)}")
    if "interval_steps" in fields and fields["interval_steps"] < 1:
        raise HudError(400, "interval_steps must be at least 1")
    if not fields:
        raise HudError(400, "No planner setting given")
    return fields


class HudBackend:
    """What the page can do. With a coordinator, the running client follows along."""

    def __init__(self, client, coordinator=None):
        self.client = client
        self.coordinator = coordinator

    def redact(self, text):
        return redact(text, getattr(self.client, "secrets", ()))

    def _legacy(self, action):
        return HudError(501, f"The model server has no live control plane, so {action} is not available.")

    def state(self):
        local = self.coordinator.snapshot() if self.coordinator is not None else None
        result = {"ok": True, "control_plane": False, "error": None, "local": local,
                  "quick_presets": {name: preset["label"] for name, preset in QUICK_PRESETS.items()},
                  "reasoning_strengths": list(REASONING_STRENGTHS)}
        state = None
        if self.client.server_control_plane is not False:
            try:
                state = self.client.get_control_state()
            except ControlPlaneUnavailable:
                state = None
            except Exception as exc:
                result.update(ok=False, error=str(exc))
        health = None
        if state is None and local is None and result["ok"]:
            # A legacy server on its own: /health is all there is to show.
            try:
                health = self.client.get_health()
            except Exception as exc:
                result.update(ok=False, error=str(exc))
        summary = summarize_state(state if state is not None else health)
        if state is not None:
            result["control_plane"] = True
            if self.coordinator is not None:
                self.coordinator.observe_control(state)
        if local is not None:
            # The client's view fills what a legacy server cannot report, and
            # a pause held only in this client counts as paused.
            summary["instruction"] = local["instruction"] if state is None else (
                summary["instruction"] or local["instruction"])
            summary["paused"] = bool(summary["paused"]) or local["paused"]
            summary["engine_backend"] = summary["engine_backend"] or local["engine_backend"]
            for text in local["history"]:
                if text not in summary["history"]:
                    summary["history"].append(text)
        summary["engine_backend"] = summary["engine_backend"] or self.client.engine_backend
        summary["quick_preset"] = quick_preset_of(summary["planner"])
        if isinstance(summary["planner"]["last_error"], str):
            # Text of the planner's own failed request, repeated by the server.
            summary["planner"]["last_error"] = self.redact(summary["planner"]["last_error"])
        result["state"] = summary
        return result

    def set_instruction(self, payload):
        try:
            instruction = clean_instruction(payload.get("instruction"))
        except ValueError as exc:
            raise HudError(400, str(exc)) from exc
        force_thinking = payload.get("force_thinking", True) is not False
        reset_session = payload.get("reset_session") is True
        if self.coordinator is not None:
            event = self.coordinator.apply_instruction(
                instruction, source="web_hud", force_thinking=force_thinking, reset_session=reset_session)
            if not event["applied"]:
                raise HudError(502, event.get("error") or "The instruction was not applied")
            return {"ok": True, "mode": event["mode"], "instruction": instruction}
        try:
            self.client.update_instruction(instruction, source="web_hud", force_thinking=force_thinking,
                                           reset_session=reset_session)
        except ControlPlaneUnavailable as exc:
            raise self._legacy("changing the instruction without a running client") from exc
        return {"ok": True, "mode": "control_plane", "instruction": instruction}

    def pause(self, payload):
        if self.coordinator is not None:
            self.coordinator.pause(source="web_hud")
        else:
            try:
                self.client.pause_agent()
            except ControlPlaneUnavailable as exc:
                raise self._legacy("pausing without a running client") from exc
        return {"ok": True, "paused": True}

    def resume(self, payload):
        force_thinking = payload.get("force_thinking") is True
        if self.coordinator is not None:
            self.coordinator.resume(source="web_hud", force_thinking=force_thinking)
        else:
            try:
                self.client.resume_agent(force_thinking=force_thinking)
            except ControlPlaneUnavailable as exc:
                raise self._legacy("resuming without a running client") from exc
        return {"ok": True, "paused": False}

    def planner(self, payload):
        fields = planner_update(payload)
        try:
            state = self.client.update_planner_config(**fields)
        except ControlPlaneUnavailable as exc:
            raise self._legacy("the Next-Gen Planner") from exc
        planner = summarize_state(state)["planner"]
        if isinstance(planner["last_error"], str):
            planner["last_error"] = self.redact(planner["last_error"])
        return {"ok": True, "planner": planner}


class _Handler(BaseHTTPRequestHandler):
    server_version = "Lumine2SteeringHud/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass  # the game client's terminal belongs to the step log

    def _send(self, status, body, content_type):
        self.send_response(status)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "connect-src 'self'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        if isinstance(payload.get("error"), str):
            payload = dict(payload, error=self.server.backend.redact(payload["error"]))
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _host_allowed(self):
        return host_allowed(self.headers.get_all("Host") or [], self.server.allowed_hosts,
                            self.server.any_address)

    def _discard_body(self):
        """Take a refused request's body off the socket, then end the connection.

        Closing with the body unread resets the connection on some systems
        before the refusal can be read.
        """
        self.close_connection = True
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if 0 < length <= MAX_BODY_BYTES:
            self.rfile.read(length)

    def _guarded(self, respond):
        try:
            if not self._host_allowed():
                self._discard_body()
                raise HudError(403, "This HUD only answers requests addressed to this computer or to its "
                                    "--hud-host. Open it by IP address, or start it with --hud-host set "
                                    "to the name you use.")
            respond()
        except HudError as exc:
            self._json(exc.status, {"ok": False, "error": str(exc)})
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as exc:
            self._json(502, {"ok": False, "error": str(exc)})

    def do_GET(self):
        def respond():
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(200, self.server.backend.state())
            else:
                raise HudError(404, "Not found")

        self._guarded(respond)

    def do_POST(self):
        def respond():
            backend = self.server.backend
            routes = {"/api/instruction": backend.set_instruction, "/api/pause": backend.pause,
                      "/api/resume": backend.resume, "/api/planner": backend.planner}
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY_BYTES:
                if 0 <= length <= _DRAIN_LIMIT_BYTES:
                    self.rfile.read(length)  # so the browser can read the refusal
                else:
                    self.close_connection = True
                raise HudError(413, "Request body is missing a valid length or is too large")
            raw = self.rfile.read(length)
            handler = routes.get(urlsplit(self.path).path)
            if handler is None:
                raise HudError(404, "Not found")
            # A JSON content type cannot be sent by a plain cross-site form, and
            # a page from another origin is refused outright.
            if self.headers.get_content_type() != "application/json":
                raise HudError(415, "Send JSON with Content-Type: application/json")
            origin = self.headers.get("Origin")
            if origin is not None and urlsplit(origin).netloc != self.headers.get("Host"):
                raise HudError(403, "Cross-origin requests are not accepted")
            try:
                payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except (UnicodeDecodeError, ValueError) as exc:
                raise HudError(400, "Request body is not valid JSON") from exc
            if not isinstance(payload, dict):
                raise HudError(400, "Request body must be a JSON object")
            self._json(200, handler(payload))

        self._guarded(respond)


class SteeringHud:
    """The HUD's HTTP server, run on a background thread."""

    def __init__(self, client, coordinator=None, *, host=DEFAULT_HOST, port=DEFAULT_PORT):
        self.backend = HudBackend(client, coordinator)
        self.host, self.port = host, port
        self._server = None
        self._thread = None

    @property
    def url(self):
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}/"

    def start(self):
        try:
            server = _server_class(self.host)((self.host, self.port), _Handler)
        except OSError as exc:
            raise RuntimeError(f"Cannot start the Web HUD on {self.host}:{self.port}: {exc}. "
                               "Choose another port with --hud-port.") from exc
        server.daemon_threads = True
        server.backend = self.backend
        server.loopback_only = _is_loopback(self.host)
        server.any_address = _is_any_address(self.host)
        # Besides loopback names: the configured name and the address it
        # resolved to. "Every address" names no host; see host_allowed().
        server.allowed_hosts = frozenset() if server.any_address else frozenset(
            name.rstrip(".").lower() for name in (self.host, str(server.server_address[0])))
        if not server.loopback_only:
            print(f"Warning: the Web HUD on {self.host} has no login; anyone who can reach this "
                  "address can steer the agent.", flush=True)
        self.port = server.server_address[1]
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1},
                                        name="general-game-web-hud", daemon=True)
        self._thread.start()
        return self

    def close(self):
        server, self._server = self._server, None
        if server is None:
            return
        server.shutdown()
        server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def __enter__(self):
        return self if self._server is not None else self.start()

    def __exit__(self, *_):
        self.close()


def _server_class(host):
    import socket

    class HudServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        # On Windows, address reuse would let a second HUD take a port that is
        # already being served instead of failing.
        allow_reuse_address = sys.platform != "win32"

        def handle_error(self, request, client_address):
            # A browser dropping its connection is not worth a traceback in
            # the game client's terminal.
            if not isinstance(sys.exc_info()[1], ConnectionError):
                super().handle_error(request, client_address)

    return HudServer


PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lumine2 Live Steering HUD</title>
<style>
  :root { color-scheme: dark; --bg:#0e1116; --panel:#171b22; --line:#2a313c; --text:#e6e9ee;
          --dim:#8b95a5; --accent:#5aa9ff; --ok:#3fb97f; --warn:#e0a53a; --bad:#ef6464; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font: 15px/1.5 system-ui, "Segoe UI", "Hiragino Sans", "Yu Gothic UI", "Noto Sans JP", sans-serif; }
  main { max-width: 980px; margin: 0 auto; padding: 20px 16px 40px; }
  header { display:flex; flex-wrap:wrap; align-items:center; gap:12px; margin-bottom:16px; }
  h1 { font-size: 18px; margin:0; font-weight:600; flex:1 1 auto; }
  h2 { font-size: 12px; margin:0 0 8px; font-weight:600; color:var(--dim); letter-spacing:.04em; }
  .grid { display:grid; gap:12px; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }
  section { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; min-width:0; }
  .wide { grid-column: 1 / -1; }
  .value { font-size:16px; overflow-wrap:anywhere; white-space:pre-wrap; }
  .dim { color:var(--dim); font-size:13px; overflow-wrap:anywhere; }
  .badge { display:inline-block; padding:2px 10px; border-radius:999px; border:1px solid var(--line);
           font-size:13px; white-space:nowrap; }
  .ok { color:var(--ok); border-color:var(--ok); } .warn { color:var(--warn); border-color:var(--warn); }
  .bad { color:var(--bad); border-color:var(--bad); }
  button, select, textarea { font: inherit; color:var(--text); background:#0f1319; border:1px solid var(--line);
           border-radius:8px; }
  button { padding:8px 14px; cursor:pointer; }
  button:hover:not(:disabled) { border-color:var(--accent); }
  button:disabled { opacity:.5; cursor:default; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#06121f; font-weight:600; }
  button:focus-visible, select:focus-visible, textarea:focus-visible { outline:2px solid var(--accent); outline-offset:1px; }
  select { padding:8px; max-width:100%; }
  textarea { width:100%; min-height:92px; padding:10px; resize:vertical; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:10px; }
  label { font-size:13px; color:var(--dim); }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
  .chip { padding:4px 10px; border-radius:999px; font-size:13px; max-width:100%; overflow:hidden;
          text-overflow:ellipsis; white-space:nowrap; }
  #message { min-height:1.5em; font-size:13px; margin-top:8px; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Lumine2 Live Steering HUD <span class="dim">ライブ操縦パネル</span></h1>
    <span id="link" class="badge">接続中… / Connecting…</span>
    <button id="pause" class="primary" disabled>一時停止 / Pause</button>
  </header>
  <div class="grid">
    <section>
      <h2>エンジン / ENGINE BACKEND</h2>
      <div id="backend" class="value">–</div>
      <div id="plane" class="dim"></div>
    </section>
    <section>
      <h2>状態 / AGENT STATUS</h2>
      <div><span id="paused" class="badge">–</span></div>
      <div class="dim" style="margin-top:8px">スタック検出 / Stuck detector: <span id="stuck">–</span></div>
    </section>
    <section class="wide">
      <h2>現在の目標 / ACTIVE OBJECTIVE</h2>
      <div id="objective" class="value">–</div>
      <div id="objectiveMeta" class="dim"></div>
    </section>
    <section class="wide">
      <h2>プランナーのサブゴール / ACTIVE PLANNER SUB-GOAL</h2>
      <div id="subgoal" class="value">–</div>
      <div id="plannerMeta" class="dim"></div>
    </section>
    <section class="wide">
      <h2>新しい指示 / LIVE INSTRUCTION</h2>
      <textarea id="instruction" maxlength="4096" spellcheck="false"
        placeholder="例: 右の建物に入ってアイテムを回収して / e.g. Enter the shop on the right and buy ammo"></textarea>
      <div class="row">
        <button id="send" class="primary">送信 / Send (Ctrl+Enter)</button>
        <label><input type="checkbox" id="forceThinking" checked> すぐ考え直す / Force thinking</label>
        <label><input type="checkbox" id="resetSession"> セッションをリセット / Reset session</label>
      </div>
      <div id="chips" class="chips" aria-label="履歴 / History"></div>
      <div id="message" role="status" aria-live="polite"></div>
    </section>
    <section class="wide">
      <h2>モデル構成 / QUICK PRESET</h2>
      <div class="row" style="margin-top:0">
        <select id="preset" aria-label="Quick preset"></select>
        <label for="strength">reasoning_strength (MuseGlimmer)</label>
        <select id="strength"></select>
        <button id="applyPreset">適用 / Apply</button>
        <button id="replan">今すぐ再計画 / Replan now</button>
      </div>
      <div class="dim" style="margin-top:8px">エンジンバックエンド自体はサーバー起動時に決まります。ここではプランナーを切り替えます。 /
        The engine backend is fixed when the server starts; these presets configure its planner.</div>
    </section>
  </div>
</main>
<script>
"use strict";
const $ = id => document.getElementById(id);
const HISTORY_KEY = "lumine2.hud.history";
let paused = false, optionsReady = false, busy = false;

function localHistory() {
  try { const v = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); return Array.isArray(v) ? v.filter(x => typeof x === "string") : []; }
  catch (e) { return []; }
}
function remember(text) {
  const items = [text, ...localHistory().filter(x => x !== text)].slice(0, 12);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); } catch (e) {}
}
function say(text, kind) { const m = $("message"); m.textContent = text; m.style.color = kind === "bad" ? "var(--bad)" : "var(--dim)"; }
function badge(el, text, kind) { el.textContent = text; el.className = "badge " + (kind || ""); }

async function api(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await fetch(path, options);
  let data = {};
  try { data = await response.json(); } catch (e) {}
  if (!response.ok || data.ok === false) throw new Error(data.error || ("HTTP " + response.status));
  return data;
}

function renderChips(serverHistory) {
  const seen = new Set(), items = [];
  for (const text of [...localHistory(), ...[...serverHistory].reverse()]) {
    if (!seen.has(text)) { seen.add(text); items.push(text); }
  }
  const box = $("chips");
  box.replaceChildren(...items.slice(0, 10).map(text => {
    const chip = document.createElement("button");
    chip.className = "chip"; chip.type = "button"; chip.textContent = text; chip.title = text;
    chip.addEventListener("click", () => sendInstruction(text));
    return chip;
  }));
}

function render(data) {
  const s = data.state, p = s.planner || {};
  if (!optionsReady) {
    for (const [value, label] of Object.entries(data.quick_presets)) $("preset").add(new Option(label, value));
    for (const value of data.reasoning_strengths) $("strength").add(new Option(value, value));
    $("strength").value = "medium";
    optionsReady = true;
  }
  badge($("link"), data.ok ? "接続済み / Connected" : "サーバーエラー / Server error", data.ok ? "ok" : "bad");
  if (!data.ok && data.error) say(data.error, "bad");
  $("backend").textContent = s.engine_backend || "–";
  $("plane").textContent = data.control_plane
    ? "コントロールプレーン有効: 指示はメモリを保ったまま反映 / Control plane: updates keep server memory"
    : "旧サーバー: 指示はシステムプロンプトを作り直して反映 / Legacy server: updates rebuild the system prompt";
  paused = !!s.paused;
  badge($("paused"), paused ? "一時停止中 / Paused" : "実行中 / Running", paused ? "warn" : "ok");
  $("pause").textContent = paused ? "再開 / Resume" : "一時停止 / Pause";
  $("pause").disabled = busy;
  const d = s.stuck_detector;
  $("stuck").textContent = !d ? "–" : (d.is_stuck ? "スタック中 / STUCK" : "正常 / OK")
    + " (stagnant_steps=" + (d.stagnant_steps ?? "–") + ", repeat_ratio=" + (d.repeat_ratio ?? "–") + ")";
  $("stuck").style.color = d && d.is_stuck ? "var(--bad)" : "";
  $("objective").textContent = s.instruction || "–";
  $("objectiveMeta").textContent = [s.instruction_version != null ? "v" + s.instruction_version : "",
    s.instruction_source ? "source: " + s.instruction_source : "",
    s.pending_directive ? "次のターンで反映 / pending next turn" : ""].filter(Boolean).join(" · ");
  $("subgoal").textContent = p.subgoal || (p.enabled ? "(計画中 / planning…)" : "(プランナー無効 / planner off)");
  $("plannerMeta").textContent = [p.enabled == null ? "" : (p.enabled ? "enabled" : "disabled"), p.preset, p.model,
    p.reasoning_strength ? "reasoning_strength=" + p.reasoning_strength : "",
    p.interval_steps ? "every " + p.interval_steps + " steps" : "",
    p.last_latency_ms != null ? Math.round(p.last_latency_ms) + " ms" : "",
    p.inflight ? "in flight" : "", p.last_error ? "error: " + p.last_error : ""].filter(Boolean).join(" · ");
  if (document.activeElement !== $("preset") && s.quick_preset) $("preset").value = s.quick_preset;
  if (document.activeElement !== $("strength") && p.reasoning_strength) $("strength").value = p.reasoning_strength;
  for (const id of ["applyPreset", "replan", "preset", "strength"]) $(id).disabled = !data.control_plane;
  renderChips(s.history || []);
}

async function refresh() {
  try { render(await api("/api/state")); }
  catch (e) { badge($("link"), "切断 / Disconnected", "bad"); }
}
async function act(work, done) {
  if (busy) return;
  busy = true;
  try { await work(); if (done) say(done); }
  catch (e) { say(e.message, "bad"); }
  finally { busy = false; await refresh(); }
}
function sendInstruction(text) {
  text = (text || "").trim();
  if (!text) { say("指示を入力してください / Enter an instruction", "bad"); return; }
  act(async () => {
    await api("/api/instruction", { instruction: text, force_thinking: $("forceThinking").checked,
                                    reset_session: $("resetSession").checked });
    remember(text); $("instruction").value = ""; $("resetSession").checked = false;
  }, "送信しました / Sent: " + text);
}
$("send").addEventListener("click", () => sendInstruction($("instruction").value));
$("instruction").addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); sendInstruction($("instruction").value); }
});
$("pause").addEventListener("click", () => act(() => api(paused ? "/api/resume" : "/api/pause", {}),
  paused ? "再開しました / Resumed" : "一時停止しました / Paused"));
$("applyPreset").addEventListener("click", () => {
  const body = { quick_preset: $("preset").value };
  if (body.quick_preset !== "sash_only") body.reasoning_strength = $("strength").value;
  act(() => api("/api/planner", body), "プリセットを適用しました / Preset applied");
});
$("replan").addEventListener("click", () => act(() => api("/api/planner", { trigger_now: true }),
  "再計画を依頼しました / Replan requested"));
refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""
