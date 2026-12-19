"""Command line, prompt loading, and startup for the evaluation loop."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import threading

from lumine2_client.config import CONFIG_PATH, apply_config
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.paths import PROMPT_ROOT

DEFAULT_HUD_HOST = "127.0.0.1"
DEFAULT_HUD_PORT = 8765
PLANNER_PRESETS = ("qwen4", "muse_glimmer_1_5", "generic_vlm")
REASONING_STRENGTHS = ("low", "medium", "high", "xhigh")
PLANNER_RUNTIMES = ("auto", "local_llamacpp", "external")
DEFAULT_GAME_VRAM_RESERVE_MIB = 10240
GAME_VRAM_RESERVE_MIB_RANGE = (0, 28672)
PLANNER_CTX_LEN_RANGE = (2048, 1048576)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Manually open a game and run real-time evaluation. Press Ctrl+F12 to stop.")
    parser.add_argument("--instruction",
                        help="Task instruction; overrides games.<game>.instruction and "
                             "default_instruction in config.json")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--process-name",
                        help="Running game executable name, e.g. GTA5.exe (used to focus the game window); "
                             "overrides games.<game>.process_name in config.json")
    target.add_argument("--window-id", type=window_id,
                        help="Handle of the open game window to focus and control: an HWND on Windows, "
                             "an X11 window id on Linux (decimal or 0x hex); process_name in "
                             "config.json is ignored")
    parser.add_argument("--game", help="Prompt name in prompts/games/; omit to choose interactively")
    parser.add_argument("--start-delay", type=float, default=5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+F12")
    parser.add_argument("--frame-size", default=None,
                        help="Max model input resolution WxH (e.g. 1280x720, 960x540, 864x480, 640x360, or auto; capped at 1920x1080; overrides LUMINE_FRAME_SIZE, default: 1280x720)")
    parser.add_argument("--no-crop-window", action="store_true",
                        help="Capture the full monitor instead of cropping to the focused game window")
    parser.add_argument("--user-mouse-pause-ms", type=float, default=0.0,
                        help="Pause agent for N ms after physical user mouse input (0 disables; try 750 when enabling; default: %(default)s)")
    parser.add_argument("--execution-data-path", type=Path)
    parser.add_argument("--config", type=Path,
                        help=f"JSON config file (default: {CONFIG_PATH.name} in the client directory)")
    parser.add_argument("--model-api-url", metavar="URL",
                        help="Use a compatible model service for this run; overrides MODEL_API_URL and MODEL_BASE_URL")
    parser.add_argument("--stop-on-stdin-close", action="store_true",
                        help="Stop as soon as standard input closes, so that a program which started "
                             "the client (a launcher) can stop it on any system; requires --game")
    steering = parser.add_argument_group(
        "live steering", "Change the instruction, pause and resume while the agent plays")
    steering.add_argument("--instruction-file", type=Path, metavar="PATH",
                          help="Watch a UTF-8 text file and apply its content as the new instruction "
                               "whenever it changes during gameplay")
    steering.add_argument("--web-hud", action="store_true",
                          help="Serve the local Live Web Steering HUD during gameplay")
    steering.add_argument("--hud-host", default=DEFAULT_HUD_HOST, metavar="HOST",
                          help="Address the HUD listens on (default: %(default)s)")
    steering.add_argument("--hud-port", type=int, default=DEFAULT_HUD_PORT, metavar="PORT",
                          help="Port the HUD listens on (default: %(default)s)")
    planner = parser.add_argument_group(
        "next-gen planner", "Configure the server's planner before the countdown; needs a "
                            "control-plane server")
    planner.add_argument("--planner-preset", choices=PLANNER_PRESETS,
                         help="Enable the planner with this model preset")
    planner.add_argument("--planner-api-url", metavar="URL",
                         help="OpenAI-compatible chat completions URL of the planner model")
    planner.add_argument("--planner-model", metavar="MODEL", help="Planner model name")
    planner.add_argument("--planner-reasoning-strength", choices=REASONING_STRENGTHS,
                         help="Planner reasoning effort")
    planner.add_argument("--planner-runtime", choices=PLANNER_RUNTIMES,
                         help="Where the planning model runs: on the server's own GPU through llama.cpp "
                              "(local_llamacpp), at --planner-api-url (external), or local when the "
                              "server has the model files (auto)")
    planner.add_argument("--game-vram-reserve-mib", type=int, metavar="MIB",
                         help="VRAM the server leaves free for the game when it sizes a local model, "
                              f"{GAME_VRAM_RESERVE_MIB_RANGE[0]}..{GAME_VRAM_RESERVE_MIB_RANGE[1]} MiB "
                              f"(server default: {DEFAULT_GAME_VRAM_RESERVE_MIB})")
    planner.add_argument("--planner-ctx-len", type=int, metavar="TOKENS",
                         help="Context length of a local planning model, "
                              f"{PLANNER_CTX_LEN_RANGE[0]}..{PLANNER_CTX_LEN_RANGE[1]} tokens")
    args = parser.parse_args(argv)
    from lumine2_client.web_hud import clean_hud_address

    try:
        args.hud_host = clean_hud_address(args.hud_host, args.hud_port)
    except ValueError as exc:
        parser.error(str(exc))
    if args.instruction_file is not None and args.instruction_file.is_dir():
        parser.error("--instruction-file must be a file, not a directory")
    if args.planner_api_url is not None:
        from urllib.parse import urlsplit

        args.planner_api_url = args.planner_api_url.strip()
        url = urlsplit(args.planner_api_url)
        if url.scheme not in {"http", "https"} or not url.hostname:
            parser.error("--planner-api-url must be an HTTP or HTTPS URL")
    if args.planner_model is not None:
        args.planner_model = args.planner_model.strip()
        if not args.planner_model:
            parser.error("--planner-model must not be empty")
    for option, value, (low, high) in (
            ("--game-vram-reserve-mib", args.game_vram_reserve_mib, GAME_VRAM_RESERVE_MIB_RANGE),
            ("--planner-ctx-len", args.planner_ctx_len, PLANNER_CTX_LEN_RANGE)):
        if value is not None and not low <= value <= high:
            parser.error(f"{option} must be between {low} and {high}")
    if args.stop_on_stdin_close:
        try:
            args.stop_descriptor = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            parser.error("--stop-on-stdin-close needs an open standard input")
        if args.game is None:
            parser.error("--stop-on-stdin-close needs --game")
    if args.model_api_url is not None:
        from lumine2_client.model.client import normalize_endpoint

        try:
            args.model_api_url = normalize_endpoint(args.model_api_url)
        except ValueError as exc:
            parser.error(f"--model-api-url: {exc}")
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if not 0 <= args.user_mouse_pause_ms < float("inf"):
        parser.error("--user-mouse-pause-ms must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    args.frame_size = args.frame_size or os.environ.get("LUMINE_FRAME_SIZE") or DEFAULT_FRAME_SIZE
    try:
        parse_frame_size(args.frame_size)
    except ValueError as exc:
        parser.error(f"--frame-size: {exc}")
    return args


def window_id(text):
    """Parse a window handle given in decimal or 0x hexadecimal notation."""
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a window id: {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("a window id must be positive")
    return value


def stop_when_closed(descriptor, stop_event):
    """Set the stop event once the input behind this file descriptor ends.

    The process that started the client holds the other end. It stops the
    client by closing it, and the client also stops if that process dies.
    The descriptor is read directly: a daemon thread left waiting inside
    sys.stdin would abort the interpreter when the client exits on its own.
    """
    def watch():
        try:
            while os.read(descriptor, 4096):
                pass
        except OSError:
            pass  # a broken input is a closed one
        stop_event.set()

    threading.Thread(target=watch, name="general-game-stop-stream", daemon=True).start()


# prompts/games/<game>.txt holds everything up to the mode section and is shared by
# both modes; prompts/modes/<mode>[.en].txt supplies the mode-specific ending.
# Games whose name ends in "_en" (or "-en") use the English mode endings.
GAME_ROOT = PROMPT_ROOT / "games"
MODE_ROOT = PROMPT_ROOT / "modes"


def prompt_language(game):
    """Prompt language: "en" for games named "*_en" (or "*-en"), otherwise "zh"."""
    return "en" if game.endswith(("_en", "-en")) else "zh"


def list_games():
    """Prompt names in prompts/games/, which are also the game names in config.json."""
    return sorted((path.stem for path in GAME_ROOT.glob("*.txt")), key=str.casefold)


def select_game(args, games):
    """Resolve --game, or ask for it, before connecting to the model server."""
    if not games:
        raise ValueError(f"No game prompts found in {GAME_ROOT}")
    if args.game is None:
        print(f"Select a game prompt ({GAME_ROOT}):", flush=True)
        for index, game in enumerate(games, 1):
            print(f"  {index}. {game}")
        while True:
            try:
                choice = input("Enter a game number or full game name: ").strip()
            except EOFError as exc:
                raise ValueError("Cannot choose interactively; pass --game with a prompt name.") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(games):
                args.game = games[int(choice) - 1]
                break
            print("Invalid choice; enter a number or full game name from the list.", flush=True)
    if args.game not in games:
        raise ValueError(f"No prompt for game {args.game!r}; omit --game to list and choose one.")
    return args.game


def load_prompt(game, mode):
    """Join the shared game prompt with the ending for the server-selected mode."""
    game_path = GAME_ROOT / f"{game}.txt"
    suffix = "" if prompt_language(game) == "zh" else f".{prompt_language(game)}"
    mode_path = MODE_ROOT / f"{mode}{suffix}.txt"
    body = game_path.read_text(encoding="utf-8-sig").rstrip()
    if not body:
        raise ValueError(f"Empty system prompt: {game_path}")
    ending = mode_path.read_text(encoding="utf-8-sig").strip()
    print(f"Using game prompt ({mode} mode): {game_path} + {mode_path.name}", flush=True)
    return body + "\n\n" + ending


def build_system_prompt(template, instruction, history_rounds=None):
    """Fill the runtime placeholders of a complete system prompt template."""
    if "<instruction>" not in template:
        raise ValueError("System prompt template is missing the <instruction> placeholder")
    if "<history_rounds>" in template:
        if history_rounds is None:
            raise ValueError("Template contains <history_rounds>, but the server did not report reasoning_history_rounds")
        template = template.replace("<history_rounds>", str(history_rounds))
    return template.replace("<instruction>", instruction)


def planner_settings(args):
    """Planner fields requested on the command line; empty when none was given.

    Choosing a model (preset, address, name or reasoning effort) also enables
    the planner. The runtime, the game's VRAM reserve and the context length
    only say how the server runs a local model, and leave "enabled" as it is.
    """
    fields = {"preset": args.planner_preset, "api_url": args.planner_api_url, "model": args.planner_model,
              "reasoning_strength": args.planner_reasoning_strength}
    fields = {key: value for key, value in fields.items() if value is not None}
    if fields:
        fields = {"enabled": True, **fields}
    runtime = {"runtime": args.planner_runtime, "game_vram_reserve_mib": args.game_vram_reserve_mib,
               "ctx_len": args.planner_ctx_len}
    fields.update((key, value) for key, value in runtime.items() if value is not None)
    return fields


def configure_planner(client, args, call=None):
    """Send the --planner-* and --game-vram-reserve-mib options; a legacy server only gets a warning."""
    from lumine2_client.model.client import ControlPlaneUnavailable

    fields = planner_settings(args)
    if not fields:
        return None
    try:
        if client.server_control_plane is False:
            raise ControlPlaneUnavailable("The server does not advertise a live control plane in /health.")
        state = (call or (lambda function, **kwargs: function(**kwargs)))(client.update_planner_config, **fields)
    except ControlPlaneUnavailable as exc:
        reserve = " and --game-vram-reserve-mib" if args.game_vram_reserve_mib is not None else ""
        print(f"Warning: --planner-* options{reserve} ignored: {exc}", flush=True)
        return None
    planner = state.get("planner") if isinstance(state.get("planner"), dict) else {}
    print(f"Next-Gen Planner: enabled={planner.get('enabled')}, preset={planner.get('preset')}, "
          f"model={planner.get('model')}, reasoning_strength={planner.get('reasoning_strength')}", flush=True)
    from lumine2_client.steer_cli import format_runtime
    from lumine2_client.steering import summarize_state

    lines = format_runtime(summarize_state(state)["planner"])
    if lines:
        print("\n".join(lines), flush=True)
    elif any(key in fields for key in ("runtime", "game_vram_reserve_mib", "ctx_len")):
        print("Warning: the server reports no local runtime; --planner-runtime, --game-vram-reserve-mib "
              "and --planner-ctx-len may have had no effect.", flush=True)
    return state


def run_evaluation(run_loop, argv=None):
    args = parse_args(argv)
    games = list_games()
    select_game(args, games)
    from lumine2_client.steering import InstructionFileWatcher, LiveSteeringCoordinator

    watcher = None
    if args.instruction_file is not None:
        watcher = InstructionFileWatcher(args.instruction_file)
        # Content already in the file is the starting instruction unless
        # --instruction names one; only later changes count as updates.
        initial = watcher.prime()
        if args.instruction is None and initial:
            args.instruction = initial
        print(f"Watching instruction file: {args.instruction_file.resolve()}", flush=True)
    apply_config(args, games)
    print(f"Instruction: {args.instruction}", flush=True)
    print(f"Keys released at batch handoff: {', '.join(sorted(args.handoff_release_keys)) or '(none)'}", flush=True)
    from lumine2_client.env.game_env import CAPTURE_BEFORE_COUNTDOWN, GeneralGameEnv
    from lumine2_client.model.client import make_model_client
    from lumine2_client.model.inference import set_target_frame_size
    resolved_size = set_target_frame_size(args.frame_size)
    size_label = f"{resolved_size[0]}x{resolved_size[1]}" if resolved_size else "auto (capped at 1920x1080)"
    # Window cropping is implemented for Windows only; Linux captures the monitor.
    crop_to_window = not args.no_crop_window and sys.platform == "win32"
    print(f"Capture: {'game window crop' if crop_to_window else 'full monitor'} -> model input {size_label}", flush=True)
    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    print("Press Ctrl+F12 to stop at any time (Ctrl+C also works).", flush=True)
    try:
        with StopController() as stop, make_model_client(endpoint=args.model_api_url) as client:
            if args.stop_on_stdin_close:
                stop_when_closed(args.stop_descriptor, stop.event)
            server_config = stop.call(client.check_server_config, log_path=save_path)
            prompt = load_prompt(args.game, client.mode)

            def rebuild_prompt(instruction):
                return build_system_prompt(prompt, instruction, server_config.get("reasoning_history_rounds"))

            system_prompt = rebuild_prompt(args.instruction)
            model = InterruptibleModel(client, stop)
            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()
            if client.server_control_plane:
                print(f"Live control plane: available (engine backend: {client.engine_backend or 'unknown'}); "
                      "instruction updates keep server memory.", flush=True)
            else:
                print("Live control plane: not offered by this server; instruction updates rebuild "
                      "the system prompt.", flush=True)
            configure_planner(client, args, stop.call)
            steering = LiveSteeringCoordinator(client, args.instruction, system_prompt=system_prompt,
                                               rebuild_prompt=rebuild_prompt, watcher=watcher)
            hud = None
            if args.web_hud:
                from lumine2_client.web_hud import SteeringHud

                hud = SteeringHud(client, steering, host=args.hud_host, port=args.hud_port).start()
                print(f"Live Web Steering HUD: {hud.url}", flush=True)

            def open_game():
                return GeneralGameEnv(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                                      monitor_index=args.monitor_index, stop_event=stop.event,
                                      process_name=args.process_name, window_id=args.window_id,
                                      crop_to_window=crop_to_window)

            # Linux asks for screen-sharing consent, which must not eat into the
            # countdown or cover the game; Windows starts capture afterwards.
            game = open_game() if CAPTURE_BEFORE_COUNTDOWN else None
            try:
                if args.window_id is not None:
                    print(f"Model ready; focusing game window {args.window_id:#x} in {args.start_delay:g}s.", flush=True)
                elif args.process_name:
                    print(f"Model ready; focusing game process {args.process_name} in {args.start_delay:g}s.", flush=True)
                else:
                    print(f"Model ready; switch to the open game within {args.start_delay:g}s.", flush=True)
                stop.wait(args.start_delay)
                if game is None:
                    game = open_game()
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model, args, fout, system_prompt=system_prompt, steering=steering)
            finally:
                try:
                    if hud is not None:
                        hud.close()
                finally:
                    if game is not None:
                        game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)
