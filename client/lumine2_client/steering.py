"""Live steering: change the instruction, pause and resume while the agent plays.

A control-plane server (``"control_plane": true`` in /health) takes a new
instruction through POST /v1/control/instruction and injects it into the next
turn without resetting its memory. A legacy server has no such route, so the
client rebuilds its system prompt from the prompt template instead.
"""

from collections import deque
import os
from pathlib import Path
import tempfile
import threading
import time

from lumine2_client.model.client import ControlPlaneUnavailable

MAX_INSTRUCTION_CHARS = 4096       # the server refuses longer instructions
DEFAULT_WATCH_INTERVAL = 0.25      # seconds between instruction file checks
PAUSE_POLL_INTERVAL = 0.5          # a paused agent sends no completions, so it asks
RETRY_INTERVAL = 2.0               # a file instruction the server could not take
HISTORY_LIMIT = 50


def clean_instruction(text):
    """Return the trimmed instruction, or raise ValueError if it cannot be sent."""
    if not isinstance(text, str):
        raise ValueError("instruction must be text")
    text = text.strip()
    if not text:
        raise ValueError("instruction must not be empty")
    if len(text) > MAX_INSTRUCTION_CHARS:
        raise ValueError(f"instruction must be at most {MAX_INSTRUCTION_CHARS} characters")
    return text


def write_instruction_file(path, instruction):
    """Replace the file in one step, so a watcher never reads half an instruction."""
    path = Path(path)
    text = clean_instruction(instruction)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as fout:
            fout.write(text + "\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return text


class InstructionFileWatcher:
    """Report a new instruction when the file's content changes; never blocks."""

    def __init__(self, path, *, interval=DEFAULT_WATCH_INTERVAL, clock=time.monotonic):
        self.path = Path(path)
        self.interval = max(0.0, float(interval))
        self.clock = clock
        self.last_instruction = None
        self.last_problem = None
        self._seen = None
        self._next_poll = 0.0

    def _signature(self):
        try:
            status = self.path.stat()
        except OSError:
            return None
        return status.st_mtime_ns, status.st_size

    def prime(self):
        """Take the present content as the starting point and return it, if any."""
        self.poll(force=True)
        return self.last_instruction

    def poll(self, *, force=False):
        """Return the new instruction, or None when there is nothing new to apply."""
        now = self.clock()
        if not force and now < self._next_poll:
            return None
        self._next_poll = now + self.interval
        signature = self._signature()
        if signature is None or signature == self._seen:
            return None
        try:
            raw = self.path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            # Mid-write or not UTF-8 yet: leave the signature unseen and try again.
            self.last_problem = f"{type(exc).__name__}: {exc}"
            return None
        self._seen = signature
        text = raw.strip()
        if not text:
            return None  # an editor truncating the file is not an instruction
        if len(text) > MAX_INSTRUCTION_CHARS:
            self.last_problem = f"instruction file is longer than {MAX_INSTRUCTION_CHARS} characters"
            return None
        self.last_problem = None
        if text == self.last_instruction:
            return None
        self.last_instruction = text
        return text


class LiveSteeringCoordinator:
    """Owns the live instruction and pause state shared by the loop, HUD and watcher.

    apply_instruction(), pause() and resume() may be called from any thread.
    The evaluation loop calls observe_control() with the state piggybacked on
    completions, drain_events() to log what changed, and request_context() for
    the instruction and system prompt of the next request.
    """

    def __init__(self, client, instruction, *, system_prompt=None, rebuild_prompt=None,
                 watcher=None, clock=time.monotonic):
        self.client = client
        self.watcher = watcher
        self.clock = clock
        self._rebuild_prompt = rebuild_prompt
        # _update_lock orders updates and is held across their HTTP calls.
        # _lock guards the state itself and is only ever held briefly, so the
        # evaluation loop never waits for the network.
        self._update_lock = threading.Lock()
        self._lock = threading.RLock()
        self._instruction = instruction
        self._system_prompt = system_prompt
        self._events = deque(maxlen=256)
        self._history = deque([instruction] if instruction else [], maxlen=HISTORY_LIMIT)
        self._known_version = None
        self._seen_control = None
        self._seen_completion = None
        self._server_paused = False
        self._local_paused = False
        self._retry = None
        self._next_pause_poll = 0.0
        self._thread = None
        self._stopping = threading.Event()

    # ---- state -----------------------------------------------------------

    @property
    def control_plane(self):
        return getattr(self.client, "server_control_plane", None) is True

    @property
    def current_instruction(self):
        return self._instruction

    @property
    def system_prompt(self):
        return self._system_prompt

    @property
    def paused(self):
        return self._local_paused or self._server_paused

    def request_context(self):
        """Instruction and system prompt for the next request, read together."""
        with self._lock:
            return self._instruction, self._system_prompt

    def snapshot(self):
        backend = getattr(self.client, "engine_backend", None)
        with self._lock:
            return {
                "control_plane": self.control_plane,
                "engine_backend": backend if isinstance(backend, str) else None,
                "instruction": self._instruction,
                "instruction_version": self._known_version,
                "paused": self.paused,
                "local_paused": self._local_paused,
                "history": list(self._history),
            }

    def drain_events(self):
        events = []
        while True:
            try:
                events.append(self._events.popleft())
            except IndexError:
                return events

    def _publish(self, kind, **fields):
        event = {"type": kind, "timestamp": time.time(), **fields}
        self._events.append(event)
        return event

    def _remember(self, instruction):
        if instruction in self._history:
            self._history.remove(instruction)
        self._history.append(instruction)

    # ---- instruction -----------------------------------------------------

    def apply_instruction(self, text, *, source="client", force_thinking=True, reset_session=False):
        """Make this the live instruction now and return the event that records it."""
        instruction = clean_instruction(text)
        with self._update_lock:
            fields = dict(source=source, instruction=instruction, previous_instruction=self._instruction,
                          force_thinking=bool(force_thinking), reset_session=bool(reset_session))
            state = None
            if self.control_plane:
                try:
                    state = self.client.update_instruction(
                        instruction, source=source, force_thinking=force_thinking, reset_session=reset_session)
                except ControlPlaneUnavailable:
                    state = None  # the flag on the client is now False: fall back below
                except Exception as exc:
                    return self._publish("instruction_update", applied=False, mode="control_plane",
                                         error=str(exc), **fields)
            try:
                if state is None:
                    if self._rebuild_prompt is None:
                        raise ValueError("the server has no live control plane and there is no prompt template "
                                         "to rebuild")
                    prompt = self._rebuild_prompt(instruction)
                    mode = "prompt_rebuild"
                else:
                    # A zero-reset update leaves the system prompt alone, so the
                    # server keeps its cache. After a session reset nothing is
                    # cached, and the prompt should name the new objective.
                    prompt = (self._rebuild_prompt(instruction)
                              if reset_session and self._rebuild_prompt is not None else self._system_prompt)
                    mode = "control_plane"
            except Exception as exc:
                return self._publish("instruction_update", applied=False, mode="prompt_rebuild",
                                     error=str(exc), **fields)
            with self._lock:
                self._instruction, self._system_prompt = instruction, prompt
                self._remember(instruction)
                if state is not None:
                    self._seen_control = state
                    self._absorb(state, announce_instruction=False)
                    if type(state.get("instruction_version")) is int:
                        fields["instruction_version"] = state["instruction_version"]
                return self._publish("instruction_update", applied=True, mode=mode, **fields)

    def on_session_reset(self):
        """The server forgot its history: the next prompt names the live instruction."""
        with self._lock:
            self._known_version = None
            self._seen_completion = getattr(self.client, "last_control_state", None)
            if self._rebuild_prompt is not None and self._instruction:
                try:
                    self._system_prompt = self._rebuild_prompt(self._instruction)
                except Exception:
                    pass  # keep the prompt that was valid at startup

    # ---- control state reported by the server ----------------------------

    def observe_completion(self, control):
        """Take in the state attached to the latest completion, once per reply.

        The loop offers the same object on every pass. It must count only the
        first time, or a reply from before a resume would pause the agent again.
        """
        if control is self._seen_completion:
            return
        self._seen_completion = control
        self.observe_control(control)

    def observe_control(self, control):
        """Take in a control state the server just reported."""
        if not isinstance(control, dict) or control is self._seen_control:
            return
        with self._lock:
            self._seen_control = control
            self._absorb(control, announce_instruction=True)

    def _absorb(self, control, *, announce_instruction):
        paused = control.get("paused")
        if isinstance(paused, bool) and paused != self._server_paused:
            self._server_paused = paused
            self._publish("pause" if paused else "resume", source="server")
        version = control.get("instruction_version")
        if type(version) is not int:
            return
        if self._known_version is None or not announce_instruction:
            # The first state seen is only a baseline: an instruction left over
            # from an earlier run must not replace the one this run started with.
            self._known_version = version if self._known_version is None else max(version, self._known_version)
            return
        if version <= self._known_version:
            return  # a reply that left the server before a newer update
        self._known_version = version
        instruction = control.get("active_instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            return
        instruction = instruction.strip()
        if instruction == self._instruction:
            return
        source = control.get("instruction_source")
        self._publish("instruction_update", applied=True, mode="server_observed",
                      source=source if isinstance(source, str) else "server",
                      instruction=instruction, previous_instruction=self._instruction,
                      instruction_version=version)
        self._instruction = instruction
        self._remember(instruction)

    # ---- pause -----------------------------------------------------------

    def pause(self, *, source="client"):
        """Pause on the server when it can, otherwise only in this client."""
        with self._update_lock:
            if self.control_plane:
                try:
                    state = self.client.pause_agent()
                except ControlPlaneUnavailable:
                    pass
                else:
                    self.observe_control(state)
                    return state
            with self._lock:
                if not self._local_paused:
                    self._local_paused = True
                    self._publish("pause", source=source)
            return None

    def resume(self, *, source="client", force_thinking=False):
        with self._update_lock:
            state = None
            if self.control_plane:
                try:
                    state = self.client.resume_agent(force_thinking=force_thinking)
                except ControlPlaneUnavailable:
                    state = None
                else:
                    self.observe_control(state)
            with self._lock:
                if self._local_paused:
                    self._local_paused = False
                    self._publish("resume", source=source)
            return state

    # ---- background work -------------------------------------------------

    def process_pending(self):
        """One round of background work: the watched file, retries, pause polling."""
        text = self.watcher.poll() if self.watcher is not None else None
        now = self.clock()
        if text is None and self._retry is not None and now >= self._retry[1]:
            text = self._retry[0]
        if text is not None:
            event = self.apply_instruction(text, source="instruction_file")
            self._retry = None if event["applied"] else (text, now + RETRY_INTERVAL)
        if self._server_paused and self.control_plane and now >= self._next_pause_poll:
            # Nothing is piggybacked while no completions are sent.
            self._next_pause_poll = now + PAUSE_POLL_INTERVAL
            try:
                self.observe_control(self.client.get_control_state())
            except Exception:
                pass  # still paused; ask again shortly

    def start(self, interval=0.05):
        if self._thread is not None:
            return self
        self._stopping.clear()

        def work():
            while not self._stopping.wait(interval):
                try:
                    self.process_pending()
                except Exception as exc:  # steering must never end the run
                    self._publish("steering_error", error=f"{type(exc).__name__}: {exc}")

        self._thread = threading.Thread(target=work, name="general-game-steering", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        thread, self._thread = self._thread, None
        self._stopping.set()
        if thread is not None:
            thread.join(timeout=2)


def describe_event(event):
    """One terminal line for a steering event."""
    kind = event.get("type")
    source = event.get("source", "client")
    if kind == "instruction_update":
        version = event.get("instruction_version")
        label = f" v{version}" if version is not None else ""
        if not event.get("applied"):
            return (f"[Steering] Instruction update from {source} was NOT applied: "
                    f"{event.get('error', 'unknown error')}")
        how = {"control_plane": "live directive, server memory kept",
               "prompt_rebuild": "legacy server, system prompt rebuilt",
               "server_observed": "changed on the server"}.get(event.get("mode"), event.get("mode"))
        return f"[Steering] Instruction{label} from {source} ({how}): {event.get('instruction')}"
    if kind == "pause":
        return f"[Steering] Paused by {source}."
    if kind == "resume":
        return f"[Steering] Resumed by {source}."
    return f"[Steering] {kind}: {event.get('error', '')}"


def summarize_state(state):
    """Flatten a control state, a completion's control object or /health for display."""
    state = state if isinstance(state, dict) else {}
    planner = state.get("planner") if isinstance(state.get("planner"), dict) else {}
    stuck = state.get("stuck_detector") if isinstance(state.get("stuck_detector"), dict) else None
    history = []
    for entry in state.get("instruction_history") or []:
        text = entry.get("instruction") if isinstance(entry, dict) else entry
        if isinstance(text, str) and text.strip():
            history.append(text.strip())
    return {
        "engine_backend": state.get("engine_backend"),
        "paused": state.get("paused"),
        "instruction": state.get("active_instruction"),
        "instruction_version": state.get("instruction_version"),
        "instruction_source": state.get("instruction_source"),
        "pending_directive": state.get("pending_directive"),
        "planner": {
            "enabled": planner.get("enabled", state.get("planner_enabled")),
            "preset": planner.get("preset", state.get("planner_preset")),
            "model": planner.get("model"),
            "api_url": planner.get("api_url"),
            "interval_steps": planner.get("interval_steps"),
            "reasoning_strength": planner.get("reasoning_strength"),
            "subgoal": planner.get("active_subgoal", state.get("planner_subgoal")),
            "subgoal_version": planner.get("subgoal_version"),
            "last_latency_ms": planner.get("last_latency_ms"),
            "last_error": planner.get("last_error"),
            "inflight": planner.get("inflight"),
        },
        "stuck_detector": None if stuck is None else {
            "is_stuck": stuck.get("is_stuck"),
            "stagnant_steps": stuck.get("stagnant_steps"),
            "repeat_ratio": stuck.get("repeat_ratio"),
        },
        "history": history,
    }
