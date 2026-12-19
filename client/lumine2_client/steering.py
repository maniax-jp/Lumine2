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
SPECIAL_TOKEN_MARKER = "<|"        # opens the model's special tokens; the server refuses it
# UTF-8 needs at most four bytes per character; anything larger is not read at all.
MAX_INSTRUCTION_FILE_BYTES = 4 * MAX_INSTRUCTION_CHARS + 1024
DEFAULT_WATCH_INTERVAL = 0.25      # seconds between instruction file checks
PAUSE_POLL_INTERVAL = 0.5          # a paused agent sends no completions, so it asks
RETRY_INTERVAL = 2.0               # a file instruction a server failure kept from applying
REPLACE_ATTEMPTS = 5               # Windows refuses to replace a file while a watcher reads it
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
    if SPECIAL_TOKEN_MARKER in text:
        # The server answers this with HTTP 400; sending it could never work.
        raise ValueError(f"instruction must not contain {SPECIAL_TOKEN_MARKER!r}, "
                         "which marks the model's special tokens")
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
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(0.02)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return text


class InstructionFileWatcher:
    """Report a new instruction when the file's content changes; never blocks.

    The content itself is compared on every poll. Size and modification time
    cannot be trusted for this: a file replaced by one of the same length
    within the file system's timestamp resolution looks unchanged.
    """

    def __init__(self, path, *, interval=DEFAULT_WATCH_INTERVAL, clock=time.monotonic):
        self.path = Path(path)
        self.interval = max(0.0, float(interval))
        self.clock = clock
        self.last_instruction = None
        self.last_problem = None
        self._seen = None          # the bytes examined last
        self._next_poll = 0.0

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
        try:
            size = self.path.stat().st_size
        except OSError:
            return None
        if size > MAX_INSTRUCTION_FILE_BYTES:
            self.last_problem = f"instruction file must be at most {MAX_INSTRUCTION_CHARS} characters"
            return None
        try:
            data = self.path.read_bytes()
        except OSError as exc:
            # Mid-replace: nothing was examined, so the next poll reads it again.
            self.last_problem = f"{type(exc).__name__}: {exc}"
            return None
        if data == self._seen:
            return None
        self._seen = data
        try:
            text = data.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            self.last_problem = f"instruction file is not UTF-8 text ({type(exc).__name__}: {exc})"
            return None
        if not text:
            return None  # an editor truncating the file is not an instruction
        try:
            text = clean_instruction(text)
        except ValueError as exc:
            self.last_problem = f"instruction file: {exc}"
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

    steering_generation counts the changes that make earlier work obsolete: a
    pause beginning or ending, and every applied instruction. The loop tags
    each request with it and discards replies and actions from an older one.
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
        self._generation = 0
        # The client's control_sequence when this coordinator's latest own
        # write was answered. A state from a request that began earlier may
        # predate that write and must not undo it.
        self._control_floor = 0
        self._retry = None             # (instruction, due) of a file instruction to send again
        self._reported_problem = None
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

    @property
    def steering_generation(self):
        return self._generation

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
            return self._apply(instruction, source, force_thinking, reset_session)

    def _apply(self, instruction, source, force_thinking, reset_session, *, retry=False):
        """Apply a clean instruction; _update_lock is held by the caller."""
        with self._lock:
            self._retry = None  # whatever waited to be sent again is superseded by this one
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
                # Only a failure that may pass (no reply, 408, 429, 5xx) is worth
                # sending again; the server refuses the same text the same way.
                retryable = getattr(exc, "transient", False) is True
                if retry and retryable:
                    with self._lock:
                        self._retry = (instruction, self.clock() + RETRY_INTERVAL)
                return self._publish("instruction_update", applied=False, mode="control_plane",
                                     error=str(exc), retryable=retryable, will_retry=retry and retryable,
                                     **fields)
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
                                 error=str(exc), retryable=False, will_retry=False, **fields)
        with self._lock:
            self._instruction, self._system_prompt = instruction, prompt
            self._remember(instruction)
            self._generation += 1
            if state is not None:
                self._adopt_reply(state, announce_instruction=False)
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
            sequence = getattr(control, "sequence", None)
            if type(sequence) is int and sequence < self._control_floor:
                # Its request began before this client's latest pause, resume or
                # instruction update was answered. It may show the server as it
                # was before, and would undo that write here.
                return
            self._absorb(control, announce_instruction=True)

    def _adopt_reply(self, state, *, announce_instruction=True):
        """Take in the reply to this client's own control write; it outranks replies in flight."""
        with self._lock:
            sequence = getattr(self.client, "control_sequence", None)
            if type(sequence) is int:
                self._control_floor = max(self._control_floor, sequence)
            self._seen_control = state
            self._absorb(state, announce_instruction=announce_instruction)

    def _set_paused(self, *, local=None, server=None):
        """Record a pause flag; a change of the effective state starts a new generation."""
        before = self.paused
        if local is not None:
            self._local_paused = local
        if server is not None:
            self._server_paused = server
        if self.paused != before:
            self._generation += 1

    def _absorb(self, control, *, announce_instruction):
        paused = control.get("paused")
        if isinstance(paused, bool) and paused != self._server_paused:
            self._set_paused(server=paused)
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
        self._generation += 1
        self._retry = None  # a newer instruction than the one waiting to be sent again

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
                    self._adopt_reply(state)
                    return state
            with self._lock:
                if not self._local_paused:
                    self._set_paused(local=True)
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
                    self._adopt_reply(state)
            with self._lock:
                if self._local_paused:
                    self._set_paused(local=False)
                    self._publish("resume", source=source)
            return state

    # ---- background work -------------------------------------------------

    def _report_file_problem(self):
        """Publish what is wrong with the watched file, once for each problem."""
        problem = self.watcher.last_problem
        if problem == self._reported_problem:
            return
        self._reported_problem = problem
        if problem:
            with self._lock:
                self._retry = None  # the file no longer holds the instruction that was waiting
            self._publish("instruction_update", applied=False, mode="instruction_file",
                          source="instruction_file", instruction=None, error=problem,
                          retryable=False, will_retry=False)

    def process_pending(self):
        """One round of background work: the watched file, retries, pause polling."""
        text = None
        if self.watcher is not None:
            text = self.watcher.poll()
            self._report_file_problem()
        now = self.clock()
        retry = self._retry
        if text is not None or (retry is not None and now >= retry[1]):
            with self._update_lock:
                if text is None and self._retry is retry:
                    text = retry[0]  # still the latest instruction: nothing has superseded it
                if text is not None:
                    self._apply(text, "instruction_file", True, False, retry=True)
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
            if event.get("will_retry"):
                outcome = f"was NOT applied (trying again in {RETRY_INTERVAL:g}s)"
            elif event.get("retryable") is False:
                outcome = "was NOT applied and will not be tried again"
            else:
                outcome = "was NOT applied"
            return f"[Steering] Instruction update from {source} {outcome}: {event.get('error', 'unknown error')}"
        how = {"control_plane": "live directive, server memory kept",
               "prompt_rebuild": "legacy server, system prompt rebuilt",
               "server_observed": "changed on the server"}.get(event.get("mode"), event.get("mode"))
        return f"[Steering] Instruction{label} from {source} ({how}): {event.get('instruction')}"
    if kind == "pause":
        return f"[Steering] Paused by {source}."
    if kind == "resume":
        return f"[Steering] Resumed by {source}."
    return f"[Steering] {kind}: {event.get('error', '')}"


# What a server that runs the planning model itself reports about it, in
# planner.runtime_status of a control state and in nextgen_runtime of /health.
# The process id and listen address are of no use to a person steering the agent.
RUNTIME_STATUS_FIELDS = ("state", "mode", "active_mode", "preset", "model_file", "mmproj_file", "fit_strategy",
                         "speculative", "ctx_len", "vram_total_mib", "vram_free_before_mib", "vram_budget_mib",
                         "game_vram_reserve_mib", "sysram_total_mib", "sysram_avail_mib", "last_error")


def summarize_runtime_status(status):
    """The displayed fields of a runtime_status, or None when the server sent none."""
    if not isinstance(status, dict):
        return None
    return {key: status.get(key) for key in RUNTIME_STATUS_FIELDS}


def summarize_state(state):
    """Flatten a control state, a completion's control object or /health for display."""
    state = state if isinstance(state, dict) else {}
    planner = state.get("planner") if isinstance(state.get("planner"), dict) else {}
    # Servers from before the local runtime send neither; /health has it at the top.
    runtime_status = summarize_runtime_status(planner.get("runtime_status", state.get("nextgen_runtime")))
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
            "runtime": planner.get("runtime"),
            "game_vram_reserve_mib": planner.get("game_vram_reserve_mib"),
            "ctx_len": planner.get("ctx_len"),
            "runtime_status": runtime_status,
        },
        "stuck_detector": None if stuck is None else {
            "is_stuck": stuck.get("is_stuck"),
            "stagnant_steps": stuck.get("stagnant_steps"),
            "repeat_ratio": stuck.get("repeat_ratio"),
        },
        "history": history,
    }
