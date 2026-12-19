"""lumine2-steer: steer a running Lumine2 agent from another terminal or tool.

  lumine2-steer status
  lumine2-steer set "右の建物に入ってアイテムを回収して"
  lumine2-steer pause | resume
  lumine2-steer planner --enable --preset muse_glimmer_1_5 --reasoning-strength high
  lumine2-steer planner --runtime local_llamacpp --game-vram-reserve-mib 10240
  lumine2-steer hud

Talks to the model server's /v1/control/* routes. The bearer token is
LUMINE_CONTROL_API_KEY when it is set, otherwise MODEL_API_KEY.
"""

import argparse
import json
import os
from pathlib import Path
import sys

from lumine2_client.model.client import (ControlPlaneUnavailable, DEFAULT_GAME_VRAM_RESERVE_MIB,
                                         GAME_VRAM_RESERVE_MIB_RANGE, PLANNER_CTX_LEN_RANGE, PLANNER_PRESETS,
                                         PLANNER_RUNTIMES, REASONING_STRENGTHS, _load_dotenv, make_model_client,
                                         normalize_endpoint)
from lumine2_client.steering import clean_instruction, summarize_state, write_instruction_file

DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
EXIT_ERROR = 1
EXIT_NO_CONTROL_PLANE = 3


def build_parser():
    def shared(**defaults):
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument("--server-url", metavar="URL", **defaults,
                             help=f"Model server (default: MODEL_API_URL, MODEL_BASE_URL or {DEFAULT_SERVER_URL})")
        options.add_argument("--json", action="store_true", **defaults,
                             help="Print the server's JSON reply instead of a summary")
        return options

    # Both positions are accepted: before and after the command. A value given
    # before the command must survive the command's own (absent) default.
    common = shared(default=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(
        prog="lumine2-steer", parents=[shared()],
        description="Change the instruction, pause, resume and configure the planner of a running agent.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    commands.add_parser("status", parents=[common], help="Show the engine, instruction, pause and planner state")

    setter = commands.add_parser("set", parents=[common], help="Set the live instruction now")
    setter.add_argument("instruction", nargs="+", help="New instruction, in any language")
    setter.add_argument("--no-force-thinking", action="store_true",
                        help="Do not force a reasoning turn for the new instruction")
    setter.add_argument("--reset-session", action="store_true",
                        help="Also reset the server session (clears its memory)")
    setter.add_argument("--source", default="external", help="Label recorded with the update (default: %(default)s)")
    setter.add_argument("--write-file", type=Path, metavar="PATH",
                        help="Write the instruction to this file, which a client watches with "
                             "--instruction-file, instead of calling the server")

    commands.add_parser("pause", parents=[common], help="Pause the agent; held inputs are released")
    resume = commands.add_parser("resume", parents=[common], help="Resume the agent")
    resume.add_argument("--force-thinking", action="store_true", help="Start with a reasoning turn")

    planner = commands.add_parser("planner", parents=[common],
                                  help="Show or change the Next-Gen Planner (no option: show)")
    switch = planner.add_mutually_exclusive_group()
    switch.add_argument("--enable", action="store_true")
    switch.add_argument("--disable", action="store_true")
    planner.add_argument("--preset", choices=PLANNER_PRESETS)
    planner.add_argument("--model")
    planner.add_argument("--api-url", metavar="URL", help="OpenAI-compatible chat completions URL")
    planner.add_argument("--interval-steps", type=int, metavar="N")
    planner.add_argument("--reasoning-strength", choices=REASONING_STRENGTHS)
    planner.add_argument("--trigger-now", action="store_true", help="Plan a new sub-goal immediately")
    planner.add_argument("--runtime", choices=PLANNER_RUNTIMES,
                         help="Where the planning model runs: on the server's own GPU (local_llamacpp), at "
                              "--api-url (external), or local when the server has the model files (auto)")
    planner.add_argument("--game-vram-reserve-mib", type=int, metavar="MIB",
                         help="VRAM the server leaves free for the game when it sizes a local model, "
                              f"{GAME_VRAM_RESERVE_MIB_RANGE[0]}..{GAME_VRAM_RESERVE_MIB_RANGE[1]} MiB "
                              f"(server default: {DEFAULT_GAME_VRAM_RESERVE_MIB})")
    planner.add_argument("--ctx-len", type=int, metavar="TOKENS",
                         help="Context length of a local model, "
                              f"{PLANNER_CTX_LEN_RANGE[0]}..{PLANNER_CTX_LEN_RANGE[1]} tokens")

    hud = commands.add_parser("hud", parents=[common],
                              help="Serve the Live Web Steering HUD without a game client")
    hud.add_argument("--hud-host", default="127.0.0.1", metavar="HOST")
    hud.add_argument("--hud-port", type=int, default=8765, metavar="PORT")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _load_dotenv()
    url = args.server_url or os.environ.get("MODEL_API_URL") or os.environ.get("MODEL_BASE_URL") or DEFAULT_SERVER_URL
    try:
        args.server_url = normalize_endpoint(url)
    except ValueError as exc:
        parser.error(f"server URL: {exc}")
    if args.command == "set":
        try:
            args.instruction = clean_instruction(" ".join(args.instruction))
        except ValueError as exc:
            parser.error(str(exc))
    if args.command == "planner" and args.interval_steps is not None and args.interval_steps < 1:
        parser.error("--interval-steps must be at least 1")
    if args.command == "planner":
        for option, value, (low, high) in (
                ("--game-vram-reserve-mib", args.game_vram_reserve_mib, GAME_VRAM_RESERVE_MIB_RANGE),
                ("--ctx-len", args.ctx_len, PLANNER_CTX_LEN_RANGE)):
            if value is not None and not low <= value <= high:
                parser.error(f"{option} must be between {low} and {high}")
    if args.command == "hud":
        from lumine2_client.web_hud import clean_hud_address

        try:
            args.hud_host = clean_hud_address(args.hud_host, args.hud_port)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def planner_fields(args):
    fields = {"preset": args.preset, "model": args.model, "api_url": args.api_url,
              "interval_steps": args.interval_steps, "reasoning_strength": args.reasoning_strength,
              "runtime": args.runtime, "game_vram_reserve_mib": args.game_vram_reserve_mib,
              "ctx_len": args.ctx_len}
    fields = {key: value for key, value in fields.items() if value is not None}
    if args.enable:
        fields["enabled"] = True
    if args.disable:
        fields["enabled"] = False
    if args.trigger_now:
        fields["trigger_now"] = True
    return fields


def _text(value, missing="-"):
    return missing if value is None or value == "" else str(value)


def _mib(value):
    return f"{value} MiB" if type(value) in (int, float) else "-"


def format_runtime(planner):
    """Lines about the server's local planning model; none for a server that reports nothing."""
    status = planner.get("runtime_status")
    configured = (planner.get("runtime"), planner.get("game_vram_reserve_mib"), planner.get("ctx_len"))
    if status is None and all(value is None for value in configured):
        return []
    status = status or {}
    runtime = planner.get("runtime") if planner.get("runtime") is not None else status.get("mode")
    reserve = status.get("game_vram_reserve_mib")
    if reserve is None:
        reserve = planner.get("game_vram_reserve_mib")
    ctx_len = status.get("ctx_len") if status.get("ctx_len") is not None else planner.get("ctx_len")
    lines = [
        f"Local runtime:   {_text(status.get('state'))}, runtime={_text(runtime)}, "
        f"active_mode={_text(status.get('active_mode'))}, model_file={_text(status.get('model_file'))}, "
        f"fit_strategy={_text(status.get('fit_strategy'))}, speculative={_text(status.get('speculative'))}",
        f"VRAM budget:     model {_mib(status.get('vram_budget_mib'))}, game reserve {_mib(reserve)}, "
        f"GPU total {_mib(status.get('vram_total_mib'))}, ctx_len={_text(ctx_len)}",
    ]
    if status.get("last_error"):
        lines.append(f"Runtime error:   {status['last_error']}")
    return lines


def format_status(summary, *, server_url, control_plane=True):
    """The lines printed by ``status`` and after every change."""
    planner = summary["planner"]
    version = summary["instruction_version"]
    label = f"v{version} " if version is not None else ""
    source = f"[{summary['instruction_source']}] " if summary["instruction_source"] else ""
    paused = {True: "yes", False: "no"}.get(summary["paused"], "-")
    enabled = {True: "enabled", False: "disabled"}.get(planner["enabled"], "-")
    lines = [
        f"Server:          {server_url}",
        f"Engine backend:  {_text(summary['engine_backend'])}",
        f"Instruction:     {label}{source}{_text(summary['instruction'])}",
        f"Paused:          {paused}",
        f"Planner:         {enabled}, preset={_text(planner['preset'])}, model={_text(planner['model'])}, "
        f"reasoning_strength={_text(planner['reasoning_strength'])}, "
        f"interval_steps={_text(planner['interval_steps'])}",
    ]
    subgoal_version = f"v{planner['subgoal_version']} " if planner["subgoal_version"] is not None else ""
    lines.append(f"Sub-goal:        {subgoal_version if planner['subgoal'] else ''}{_text(planner['subgoal'])}")
    if planner["last_error"]:
        lines.append(f"Planner error:   {planner['last_error']}")
    lines.extend(format_runtime(planner))
    stuck = summary["stuck_detector"]
    if stuck is None:
        lines.append("Stuck detector:  -")
    else:
        state = "STUCK" if stuck["is_stuck"] else "ok"
        lines.append(f"Stuck detector:  {state} (stagnant_steps={_text(stuck['stagnant_steps'])}, "
                     f"repeat_ratio={_text(stuck['repeat_ratio'])})")
    if not control_plane:
        lines.append("Note: this server has no live control plane (/v1/control/*). Only /health is shown. "
                     "Use `set --write-file` with the client's --instruction-file to change the instruction.")
    return "\n".join(lines)


def _report(args, state, out, *, control_plane=True):
    if args.json:
        print(json.dumps(state, ensure_ascii=False, indent=2), file=out)
    else:
        print(format_status(summarize_state(state), server_url=args.server_url, control_plane=control_plane),
              file=out)


def run(args, client, out=None):
    out = out or sys.stdout
    if args.command == "status":
        try:
            state = client.get_control_state()
        except ControlPlaneUnavailable:
            _report(args, client.get_health(), out, control_plane=False)
            return 0
        _report(args, state, out)
    elif args.command == "set":
        state = client.update_instruction(args.instruction, source=args.source,
                                          force_thinking=not args.no_force_thinking,
                                          reset_session=args.reset_session)
        _report(args, state, out)
    elif args.command == "pause":
        _report(args, client.pause_agent(), out)
    elif args.command == "resume":
        _report(args, client.resume_agent(force_thinking=args.force_thinking), out)
    elif args.command == "planner":
        fields = planner_fields(args)
        state = client.update_planner_config(**fields) if fields else client.get_planner_config()
        if "planner" not in state and not args.json:
            # A server may answer GET /v1/control/planner with the planner alone.
            state = {"planner": state}
        _report(args, state, out)
    elif args.command == "hud":
        return serve_hud(args, client, out)
    return 0


def serve_hud(args, client, out):
    import time

    from lumine2_client.web_hud import SteeringHud

    with SteeringHud(client, host=args.hud_host, port=args.hud_port) as hud:
        print(f"Live Web Steering HUD: {hud.url} (Ctrl+C to stop)", file=out, flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        # A console that cannot show a character must not fail the command.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args(argv)
    if args.command == "set" and args.write_file is not None:
        try:
            write_instruction_file(args.write_file, args.instruction)
        except OSError as exc:
            print(f"lumine2-steer: cannot write {args.write_file}: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print(f"Wrote instruction to {args.write_file}")
        return 0
    try:
        with make_model_client(endpoint=args.server_url) as client:
            return run(args, client)
    except ControlPlaneUnavailable as exc:
        print(f"lumine2-steer: {exc}\nThis server cannot be steered directly. Start the client with "
              "--instruction-file PATH and use `lumine2-steer set --write-file PATH \"...\"`.", file=sys.stderr)
        return EXIT_NO_CONTROL_PLANE
    except (RuntimeError, ValueError) as exc:
        print(f"lumine2-steer: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
