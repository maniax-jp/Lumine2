<h1 align="center">Client Configuration</h1>
<p align="center">Connection, game settings, command line, prompts and live steering</p>
<p align="center"><strong>English</strong> · <a href="CONFIGURATION.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Client</a> · <a href="INSTALL.md">Installation</a></p>

[A. Connection](#connection) · [B. Game settings](#games) · [C. Command line](#command-line) · [D. Modes](#modes) · [E. Prompts](#prompts) · [F. Live steering and Next-Gen models](#steering)

<a id="connection"></a>

## A. Connection

The default address is `http://localhost:8000` on the same PC: the game and Client run on Windows, and Server runs in local WSL2. Windows can reach WSL2 networking applications through `localhost`; see [Microsoft's WSL networking guide](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost).

<details>
<summary>Remote hosts and connection troubleshooting</summary>

- **Separate GPU host:** set `MODEL_BASE_URL` to `http://<server-address>:8000` and make sure its listening port is reachable from the client.
- **Local connection fails:** first run `curl -s http://localhost:8000/health` inside WSL2 to confirm readiness, then check the same URL from Windows. For WSL networking issues, use the official guide above to check localhost forwarding or connect through the WSL instance address.
- **Existing settings:** `MODEL_API_URL` overrides `MODEL_BASE_URL`. Update or remove an old full API URL when switching deployments.

</details>

Use `--model-api-url URL` to select a compatible service for one run. The client checks the flag, then `MODEL_API_URL`, then `MODEL_BASE_URL`, and finally uses `http://localhost:8000`. It loads `.env` from `client/` and the current working directory, with existing environment variables taking precedence over `.env`.

All three settings accept a server root, a `/v1` root, or a complete `/v1/chat/completions` or `/chat/completions` URL. A mount prefix is preserved. With `https://example.org/lumine/v1/chat/completions` as the endpoint, the client sends health and reset requests to `https://example.org/lumine/health` and `https://example.org/lumine/reset`. The legacy `https://example.org/lumine/chat/completions` URL uses the same health and reset routes.

When `MODEL_API_KEY` is set, the client sends a bearer credential on health, reset, and completion requests. Use the final URL because redirect responses are treated as errors. The client warns when a key is configured for a non-loopback HTTP endpoint. Use HTTPS to protect the credential in transit.

A server started with `CONTROL_API_KEY` requires that token for control writes (`POST /v1/control/*`). Set `LUMINE_CONTROL_API_KEY` to the same value: the client, `lumine2-steer` and the Web HUD then send it on every `/v1/control/*` request. When `LUMINE_CONTROL_API_KEY` is not set, `MODEL_API_KEY` is sent there instead.

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">Environment variable</th>
    <th width="50%" align="left">Meaning</th>
    <th width="24%" align="left">Default</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>BASE_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Server base URL</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>http:/<wbr>/<wbr>localhost:8000</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Server or chat endpoint URL. Takes precedence over <code>MODEL_<wbr>BASE_<wbr>URL</code>.</td>
      <td valign="top" style="overflow-wrap: anywhere;">Unset</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>NAME</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Model name</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>Lumine2</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>KEY</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">API key</td>
      <td valign="top" style="overflow-wrap: anywhere;">Unset</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>MAX_<wbr>TOKENS</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Maximum generated tokens per request</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>512</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>TIMEOUT</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Request timeout in seconds</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>60</code></td>
    </tr>
  </tbody>
</table>

`POINTER_CONFINE=0` disables best-effort cursor confinement to the selected game window during injected input (supported on Windows and Linux).

The service configures temperature and top-p. It must expose the selected chat endpoint and its companion `/health` and `/reset` routes, with context and reasoning settings reported by `/health`. [Lumine API](../../server/docs/API.md)

<a id="games"></a>

## B. Game Settings

The configuration file is required. It defaults to `config.json` in `client/`; use `--config` to select another path. Defaults for these configuration fields live in that file rather than being built into the code.

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="30%" align="left">Field</th>
    <th width="22%" align="left">Location</th>
    <th width="48%" align="left">Meaning</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Top level only, required</td>
      <td valign="top" style="overflow-wrap: anywhere;">Default task objective, substituted for <code>&lt;instruction&gt;</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>games.&lt;game&gt;</code> only, optional</td>
      <td valign="top" style="overflow-wrap: anywhere;">Per-game objective; overrides <code>default_<wbr>instruction</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Top level only, required</td>
      <td valign="top" style="overflow-wrap: anywhere;">Keys released immediately during a batch handoff</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>games.&lt;game&gt;</code> only, optional</td>
      <td valign="top" style="overflow-wrap: anywhere;">Replaces the entire default handoff-key list for that game</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>games.&lt;game&gt;</code> only, optional</td>
      <td valign="top" style="overflow-wrap: anywhere;">Executable name for automatic window focus; omit to switch manually</td>
    </tr>
  </tbody>
</table>

Precedence is **CLI arguments** (`--instruction`, `--process-name`) **> per-game settings > top-level settings**. The `games` object is optional. Its keys must exactly match prompt filenames in `prompts/games/` without `.txt`, including the `_cn` / `_en` suffix; the English version is a separate game entry. Unmatched names produce a warning, and the game uses the top-level defaults.

`process_name` is the executable name shown in Task Manager's Details tab. It can differ between releases: the Chinese Genshin Impact client uses `YuanShen.exe`, while the international client uses `GenshinImpact.exe`. If a process name is configured, the game must already be running; otherwise startup fails because no matching window is found. On Linux, a Proton/Wine game keeps the same Windows executable name, and a native game uses the name of its binary; see the [Linux notes](INSTALL.md#linux).

```json
{
  "default_instruction": "推进游戏主线剧情",
  "default_handoff_release_keys": ["W", "A", "S", "D"],
  "games": {
    "genshin_impact_cn": {"instruction": "推进游戏主线剧情，逐步探索和解锁地图"},
    "cyberpunk_2077_cn": {"process_name": "Cyberpunk2077.exe"},
    "my_game_en": {"handoff_release_keys": ["Up", "Down", "Left", "Right"]}
  }
}
```

**Batch-handoff keys** (`default_handoff_release_keys` / `handoff_release_keys`): if an action batch finishes while the next batch is still being inferred, these keys are released immediately. Movement keys are typical choices to prevent continued movement. Other held keys remain pressed for up to another 100 ms while awaiting the next batch. If the next batch is already ready, no keys are released early.

Key names follow `FORMAT_MAPPING` in `lumine2_client/model/action_protocol.py` and are case-insensitive, for example `Up`, `Shift`, `Space` and `LB`. Unknown settings, incorrect types and unsupported key names cause startup errors.

<a id="adaptive-handoff"></a>

### Adaptive movement handoff

Set `action_continuity.mode` to `adaptive` at the top level of `config.json` and assign an `action_profile` under `games.<game>` to opt in. The default `mode` is `default`, which uses the batch-handoff keys above. An empty action profile allows no adaptive holds.

| Setting | Default | Meaning |
| --- | --- | --- |
| `action_continuity.max_extension_ms` | `180` | Integer from 0 to 250. The hold ends at the earlier of this limit from the last slice and the predicted action reply time. Set 0 to skip the adaptive wait. |
| `action_continuity.visual_feedback` | `true` | Require evidence of motion in the existing capture and release on a scene change or a stall. A fresh frame and unchanged foreground window are required in either setting. |
| `games.<game>.action_profile` | `{}` | Map protocol key names to `continuous`, `pulse`, `model_timed`, `relative_motion`, or `unknown`. Only keyboard movement explicitly marked `continuous` can be extended. |

An extension can hold a movement key only when it is still down and present in both final slices. Other inputs follow model timing. A stop, focus loss, expired deadline, failed request, or incompatible reply ends the hold. The client excludes replies with an inline thought from the action latency estimate and releases held movement when it receives one.

For comparisons across modes, use `action_slices_finished_monotonic` or `action_slices_duration_ms` for the six model slices. `action_overrun_ms` uses the slice duration. `action_finished_monotonic` marks worker return after any handoff. Adaptive logs record the held duration and reason under `action_continuity`.

<a id="command-line"></a>

## C. Command-Line Arguments

`lumine2-client`, `python run.py` and `python -m lumine2_client` accept the same arguments. Every argument is optional:

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">Argument</th>
    <th width="50%" align="left">Meaning</th>
    <th width="24%" align="left">Default</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--model-api-url URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Compatible inference service for this run. Overrides <code>MODEL_<wbr>API_<wbr>URL</code> and <code>MODEL_<wbr>BASE_<wbr>URL</code>.</td>
      <td valign="top" style="overflow-wrap: anywhere;">Use the environment or the official local Server address</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Prompt filename under <code>prompts/<wbr>games/<wbr></code>, without <code>.txt</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Choose interactively from the available games</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Task instruction; overrides <code>config.json</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Read from <code>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--process-name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Game executable name, such as <code>GTA5.exe</code>, for automatic window focus; overrides <code>process_<wbr>name</code> in the config</td>
      <td valign="top" style="overflow-wrap: anywhere;">Read from <code>config.json</code>; if absent, switch to the game manually</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--window-id</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Handle of the open game window to focus and control: an HWND on Windows, an X11 window id on Linux, decimal or <code>0x</code> hexadecimal. For launchers that let the operator pick a window; <code>process_<wbr>name</code> in the config is ignored. Cannot be combined with <code>--process-name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Find the window by process name</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--start-delay</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Seconds to wait before controlling the game</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>5</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--monitor-index</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Display to capture, numbered from 1</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--max-steps</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Maximum inference steps; 0 runs continuously</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--frame-size</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Maximum model input resolution <code>WxH</code> (e.g. <code>960x540</code>) or <code>auto</code> (capped at <code>1920x1080</code>); smaller cropped windows are never upscaled. Overrides <code>LUMINE_FRAME_SIZE</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1280x720</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--no-crop-window</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Capture the full monitor instead of cropping to the focused game window client area. Windows only; Linux always captures the full monitor</td>
      <td valign="top" style="overflow-wrap: anywhere;">Off</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--user-mouse-pause-ms</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Opt-in: pause agent for N ms after physical user mouse input (ignores injected <code>SendInput</code>); <code>0</code> disables, try <code>750</code> when enabling. Windows only</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--execution-data-path</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">JSONL log path</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>execution_<wbr>data/<wbr>general_<wbr>game_<wbr>async_<wbr>&lt;timestamp&gt;.jsonl</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--config</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Configuration file path</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>client/<wbr>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--stop-on-stdin-close</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Stop, releasing held inputs, as soon as standard input closes. A program that started the client stops it this way on Windows and Linux alike, and the client also stops if that program ends. Requires <code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Off</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--instruction-file PATH</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Watch a UTF-8 text file and apply its content as the new instruction whenever it changes during gameplay. Content already in the file at startup is the starting instruction unless <code>--instruction</code> is given. See <a href="#steering">live steering</a></td>
      <td valign="top" style="overflow-wrap: anywhere;">Off</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--web-hud</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Serve the Live Web Steering HUD during gameplay</td>
      <td valign="top" style="overflow-wrap: anywhere;">Off</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--hud-host HOST</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Address the HUD listens on. The HUD has no login; keep the default unless the network is trusted</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>127.0.0.1</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--hud-port PORT</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Port the HUD listens on</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>8765</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-preset</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Enable the server's Next-Gen Planner with a model preset: <code>qwen4</code>, <code>muse_<wbr>glimmer_<wbr>1_<wbr>5</code> or <code>generic_<wbr>vlm</code>. Sent once, before the countdown</td>
      <td valign="top" style="overflow-wrap: anywhere;">Leave the planner as the server has it</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-api-url URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">OpenAI-compatible chat completions URL of the planner model</td>
      <td valign="top" style="overflow-wrap: anywhere;">The preset's address on the server</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-model MODEL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Planner model name</td>
      <td valign="top" style="overflow-wrap: anywhere;">The preset's model</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-reasoning-strength</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Planner reasoning effort: <code>low</code>, <code>medium</code>, <code>high</code> or <code>xhigh</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">The server's setting</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-runtime</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Where the planning model runs: <code>local_<wbr>llamacpp</code> (the server starts it on its own GPU), <code>external</code> (the endpoint in <code>--planner-api-url</code>) or <code>auto</code> (local when the server has the model files). See <a href="#local-runtime">local execution</a></td>
      <td valign="top" style="overflow-wrap: anywhere;">The server's setting</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--game-vram-reserve-mib MIB</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">VRAM in MiB that the server leaves free for the game when it sizes a local model, <code>0</code> to <code>28672</code>. Does not enable the planner by itself</td>
      <td valign="top" style="overflow-wrap: anywhere;">The server's setting (<code>10240</code>)</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-ctx-len TOKENS</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Context length of a local planning model, <code>2048</code> to <code>1048576</code> tokens</td>
      <td valign="top" style="overflow-wrap: anywhere;">The server's setting</td>
    </tr>
  </tbody>
</table>

Capture covers an entire display, not a single window. With multiple displays, use `--monitor-index` to select the one containing the game. Windows determines the numbering; display 1 is usually the primary display. On Linux, a Wayland session lets you pick the display in its screen-sharing dialog and ignores `--monitor-index`; an X11 session numbers the primary display 1.

<a id="modes"></a>

## D. Operating Modes

The server's `/health` response selects the mode through its `reasoning` field, controlled by `--reasoning` / `--no-reasoning`. No client-side mode flag is needed.

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="28%" align="left">Server mode</th>
    <th width="22%" align="left">Client mode</th>
    <th width="50%" align="left">Prompt ending</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>reasoning: true</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Reasoning</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>prompts/<wbr>modes/<wbr>reasoning.txt</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>reasoning: false</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Instant</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>prompts/<wbr>modes/<wbr>instant.txt</code></td>
    </tr>
  </tbody>
</table>

**Reasoning**

Adaptive Thinking produces thoughts and actions when replanning is needed, and actions only otherwise. The server retains the latest `reasoning_history_rounds` thoughts. By default, `force_thinking_steps` and `action_window_frames` are both 120: after 119 frames without a thought, frame 120 forces one and clears all action frames, producing a sawtooth reset. If forced thinking is disabled (`--force-thinking-steps -1`) or its interval exceeds the action window, excess frames slide out; any new thought clears the action frames. Responses must include `reasoning_context`.

**Instant**

Instant produces actions only, with no retained thought history. The server keeps the latest `action_window_frames` frames and evicts the oldest when full. Requests carry `action_only: true`; the server blocks thought markers during decoding.

Both modes require `/health` to provide `reasoning`, `force_thinking_steps`, `action_window_frames` and `max_len`. Reasoning mode additionally requires `reasoning_history_rounds`. Invalid server configuration causes an error at startup.

<a id="prompts"></a>

## E. Prompts and New Games

The system prompt has two parts:

- `prompts/games/<game>.txt` is shared by both modes and contains the mode description, output format, controls, and gameplay instructions (ending before the `**Operating Mode**` / `**运行模式**` section). Built-in prompts follow the `<game>_en.txt` / `<game>_cn.txt` convention (e.g., `cyberpunk_2077_en.txt`, `genshin_impact_cn.txt`, `spider_man_2_en.txt`).
- `prompts/modes/<mode>.txt` supplies the mode-specific ending: operating mode, objective, and—for Adaptive Thinking (`reasoning`)—history instructions. Prompts ending in `_en` automatically pair with `<mode>.en.txt`.

After joining them, `<instruction>` is replaced with the task objective and `<history_rounds>` with the server's `reasoning_history_rounds`.

**Adding or customizing prompts:** To add a new game, copy an existing file in `prompts/games/` to `prompts/games/<game>_en.txt` (or `_cn.txt`) and adapt its controls and gameplay section. We recommend matching the system prompt language to the game's in-game language. You can also freely customize or expand any system prompt—for example, by adding game-specific knowledge, mechanics, tips, or strategies—to steer the agent's behavior and improve its performance.

<a id="steering"></a>
<a id="next-gen"></a>

## F. Live Steering and Next-Gen Models

You can change the instruction, pause, resume and reconfigure the planner while the agent is playing, without restarting the client.

### What the server must offer

A server with the live control plane reports `"control_plane": true` in `/health` and serves `/v1/control/*`. The client prints which case applies at startup:

| Server | A new instruction is applied by | Server memory |
|---|---|---|
| Control plane | `POST /v1/control/instruction`: the server injects the new objective into the next turn | Kept |
| Legacy (no `/v1/control/*`) | The client rebuilds its system prompt from the game prompt with the new instruction | The server starts a new context for the changed prompt |

Pause, resume and the planner settings need the control plane, with one exception: the Web HUD of a running client can also pause that client when the server is a legacy one.

### Three ways to steer

| Tool | Start it with | Works with a legacy server |
|---|---|---|
| Instruction file | `--instruction-file PATH` on the client | Yes |
| Live Web Steering HUD | `--web-hud` on the client, or `lumine2-steer hud` | Instruction and pause only, and only with `--web-hud` |
| `lumine2-steer` | A second terminal, or any orchestrator | Only `status` and `set --write-file` |

**Instruction file.** The client checks the file every 250 ms. When its content changes, the trimmed text becomes the instruction. An empty file and a save that does not change the text are ignored. The file must be UTF-8 and at most 4096 characters, and must not contain `<|`, which marks the model's special tokens. The client compares the content itself, so a file replaced by one of the same size and modification time is still noticed.

If the file cannot be used, or the server refuses its text (an HTTP 4xx reply other than 408 and 429), the client prints one warning and does not send that text again; save a corrected instruction to continue. Only failures that may pass are sent again, every 2 seconds: no reply, HTTP 408, 429 or 5xx. An instruction that arrives in the meantime, from the file, the Web HUD or another tool, cancels the one waiting to be sent again.

```powershell
python run.py --game cyberpunk_2077_en --instruction-file .\instruction.txt
# in another terminal, at any time:
Set-Content -Encoding utf8 .\instruction.txt "Enter the shop on the right and buy ammo"
```

**Live Web Steering HUD.** `--web-hud` serves a control panel at `http://127.0.0.1:8765/` for as long as the client runs. It shows the engine backend, the active objective, the planner's sub-goal and the stuck detector. It also has a **Local Runtime & RTX 5090 Memory Budget** card with the state of the server's local model (a badge: green `ready`, pulsing amber `starting`, neutral `stopped`, red `error`), the loaded GGUF file, the offload strategy, the speculative decoder, the VRAM budget, a `runtime` selector and a Game VRAM Reserve field (MiB, `10240` by default); see [local execution](#local-runtime). It has a Pause/Resume button, a planner preset selector, a `reasoning_strength` selector and an instruction box: `Ctrl+Enter` sends the text, and the chips below it send an earlier instruction again. Labels are in Japanese and English. The page uses only the Python standard library and talks only to the client, which forwards to the model server.

The HUD has no login. It listens on `127.0.0.1` by default. If you set `--hud-host` to another address, anyone who can reach it can steer the agent.

On every address, the HUD refuses requests from other web pages and checks the `Host` header of each request, so that another site cannot reach it by pointing its own domain at this computer (DNS rebinding). It answers to `localhost` and loopback addresses, and to the name or address given with `--hud-host`. With `--hud-host 0.0.0.0` (or `::`) it answers to any IP address but to no other name: open it as `http://<IP address>:8765/`, or pass the name you want to use as `--hud-host`. Bearer tokens and URL query strings are removed from server error text before the page shows it. From a local runtime's error the page also removes the user name in home directory paths, access tokens and keys given as `name=value` or as a command-line option, and it shows model files by name only. A planner endpoint's `api_key` cannot be set from the page.

The planner presets in the HUD send these settings:

| HUD preset | Planner setting |
|---|---|
| SASH Only (planner off) | `enabled: false` |
| Hybrid: SASH + local Qwen4-35B-A3B (RTX 5090 + 64GB RAM) | `enabled: true`, `preset: qwen4`, `runtime: auto` |
| Hybrid: SASH + local MuseGlimmer 1.5 (RTX 5090 + 64GB RAM) | `enabled: true`, `preset: muse_glimmer_1_5`, `runtime: auto` |
| External VLM endpoint (generic_vlm) | `enabled: true`, `preset: generic_vlm`, `runtime: external` |

The engine backend itself (`sash`, `hybrid` or `nextgen_vlm`) is chosen when the server starts and cannot be changed from the client. With the `nextgen_vlm` backend the two local presets are labelled `Direct: local Qwen4-35B-A3B (RTX 5090, draft-mtp)` and `Direct: local MuseGlimmer 1.5 (RTX 5090, draft-dflash)`; they send the same settings. The last preset was named Direct VLM before.

**`lumine2-steer`.** Installed with the client; `python steer.py` is the same program. It reads the server address from `--server-url`, then `MODEL_API_URL`, then `MODEL_BASE_URL`, then `http://127.0.0.1:8000`. Its bearer token is `LUMINE_CONTROL_API_KEY` when that is set, otherwise `MODEL_API_KEY`.

```powershell
lumine2-steer status
lumine2-steer set "右の建物に入ってアイテムを回収して"
lumine2-steer pause
lumine2-steer resume
lumine2-steer planner --enable --preset muse_glimmer_1_5 --reasoning-strength high
lumine2-steer planner --runtime local_llamacpp --game-vram-reserve-mib 10240
```

| Command | Options | Effect |
|---|---|---|
| `status` | | Engine backend, instruction and its version, pause state, planner preset, model and sub-goal, the local runtime and its VRAM budget when the server reports them, stuck detector |
| `set "<instruction>"` | `--no-force-thinking`, `--reset-session`, `--source NAME`, `--write-file PATH` | Set the instruction now, in any language. `--write-file` writes the text to a file watched with `--instruction-file` instead of calling the server |
| `pause` / `resume` | `resume --force-thinking` | Pause or resume the agent |
| `planner` | `--enable` / `--disable`, `--preset`, `--model`, `--api-url`, `--interval-steps`, `--reasoning-strength`, `--trigger-now`, `--runtime`, `--game-vram-reserve-mib`, `--ctx-len` | Change the planner; with no option, show it |
| `hud` | `--hud-host`, `--hud-port` | Serve the Web HUD without a game client. Both options are checked as on the client |

Every command accepts `--server-url URL` and `--json` (print the server's reply). The exit code is `0` on success, `1` on an error and `3` when the server has no control plane.

### Pausing

While paused, the client finishes the action batch in progress, releases every key and mouse button the model holds, and sends no further frames. Screen capture stays open, so resuming continues at once with a fresh frame. A pause set by any tool is seen by the client: on the reply to its next frame, or at once when it comes from that client's own Web HUD.

A pause, a resume and every new instruction start a new steering generation. Replies and actions from an earlier generation are discarded (`"action_status": "discarded"` with `"discard_reason": "steering_generation"` in the log), and a batch that was running when the change arrived keeps no key held for its successor. The next action always comes from a frame captured after the change. A reply that was already on its way when the client paused, resumed or changed the instruction cannot undo that change: the client ignores control state from any request that began before its own latest control request was answered.

### Next-Gen models

The Next-Gen Planner is a second, larger vision-language model on the server. It breaks a high-level instruction into short sub-goals for the Lumine2 action model. The model runs on the server, either started by the server itself on its own GPU or at an external endpoint; the client only selects and configures it.

| Preset | Models | Notes |
|---|---|---|
| `qwen4` | `Qwen/Qwen4-35B-A3B-FP8`, `Qwen/Qwen4-35B-A3B`, `qwen4-max`; locally `Qwen4-35B-A3B-UD-IQ4_XS` (GGUF) | Local speculative decoder: `draft-mtp` |
| `muse_glimmer_1_5` | `meta-models/Muse-Glimmer-1.5-30B`, `meta-models/Muse-Glimmer-30B`; locally `Muse-Glimmer-1.5-30B-INT4-Q4_K` (GGUF) | Uses `reasoning_strength`: `low`, `medium`, `high` or `xhigh`. Local speculative decoder: `draft-dflash` |
| `generic_vlm` | Any OpenAI-compatible vision-language endpoint | Give `--planner-api-url` and `--planner-model`; always external |

Set the planner at startup with the `--planner-*` arguments, or at any time with `lumine2-steer planner` or the Web HUD. With a legacy server the `--planner-*` arguments and `--game-vram-reserve-mib` are ignored with a warning.

<a id="local-runtime"></a>

### Local execution on an RTX 5090 (32 GB VRAM) and 64 GB of system RAM

A server with the local runtime starts `Qwen4-35B-A3B` and `MuseGlimmer 1.5` itself, through `llama-server` on its own GPU, from GGUF files in its models directory. No second machine and no cloud endpoint is needed: the game, the Lumine2 server and the model share one RTX 5090 (32 GB VRAM) and 64 GB of system RAM. The server's engine backend decides which of two modes applies:

| Mode | Server backend | What is in VRAM | How the local model is placed |
|---|---|---|---|
| **Hybrid** | `hybrid` or `sash`, with the planner enabled | The game (about 10 GiB), the SASH action model (about 14.5 GiB) and the planning model | The model gets the 4.5 to 6 GiB of VRAM that remain and the rest of it goes to system RAM (`fit_strategy: hybrid_vram_sysram_offload`). No speculative decoder is loaded |
| **Direct** | `nextgen_vlm` | The game (about 10 GiB) and the model, which plays the game itself. SASH is not loaded | The model is fully or almost fully on the GPU with its speculative decoder: `draft-mtp` for Qwen4, `draft-dflash` for MuseGlimmer 1.5 (`fit_strategy: gpu_resident_speculative`, or `gpu_resident` when the budget is too small for the decoder) |

In Hybrid mode the SASH action model keeps the 200 ms action budget and the planning model only sets sub-goals every few steps, so a model that is partly in system RAM is fast enough. In Direct mode every action comes from the model, which is why it is kept on the GPU.

**Game VRAM reserve.** The server measures the free VRAM, sets `game_vram_reserve_mib` aside for the game and gives the rest to the model as its VRAM budget. The default is `10240` MiB (10 GiB). Raise it when the game stutters or runs out of VRAM, and lower it for a light game to put more of the model on the GPU. The range is `0` to `28672` MiB. Changing it may restart the local model, which takes some seconds; the runtime state is `starting` until it is `ready` again.

```powershell
# at startup
python run.py --game cyberpunk_2077_en --planner-preset qwen4 --planner-runtime auto --game-vram-reserve-mib 10240
# at any time
lumine2-steer planner --game-vram-reserve-mib 12288
lumine2-steer planner --enable --preset muse_glimmer_1_5 --runtime local_llamacpp --ctx-len 16384
```

| Setting | Startup argument | `lumine2-steer planner` | Values |
|---|---|---|---|
| `runtime` | `--planner-runtime` | `--runtime` | `auto`: local when the server has the model files, otherwise the external endpoint. `local_llamacpp`: always local. `external`: always the endpoint in `api_url` |
| `game_vram_reserve_mib` | `--game-vram-reserve-mib` | `--game-vram-reserve-mib` | `0` to `28672` MiB; server default `10240` |
| `ctx_len` | `--planner-ctx-len` | `--ctx-len` | `2048` to `1048576` tokens |

The client checks these values before sending them. `--planner-runtime`, `--game-vram-reserve-mib` and `--planner-ctx-len` alone do not enable the planner: they only say how a local model is run. The Web HUD has the same runtime selector and reserve field in its **Local Runtime & RTX 5090 Memory Budget** card. If the server sets `CONTROL_API_KEY`, or the request does not come from the server's own computer, changing these three settings needs the control token, like `api_url`: set `LUMINE_CONTROL_API_KEY`.

**Runtime status.** `lumine2-steer status`, `lumine2-steer planner` and the Web HUD show what the server reports in `planner.runtime_status`:

```text
Local runtime:   ready, runtime=auto, active_mode=local_llamacpp, model_file=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, fit_strategy=hybrid_vram_sysram_offload, speculative=none
VRAM budget:     model 4410 MiB, game reserve 10240 MiB, GPU total 32607 MiB, ctx_len=16384
```

| Field | Meaning |
|---|---|
| `state` | `stopped`, `starting`, `ready`, `external` (an external endpoint is in use) or `error` |
| `active_mode` | What `runtime` resolved to: `local_llamacpp` or `external` |
| `model_file` | The GGUF file that is loaded |
| `fit_strategy` | `gpu_resident_speculative`, `gpu_resident`, `hybrid_vram_sysram_offload` or `external` |
| `speculative` | `draft-mtp`, `draft-dflash` or `none` |
| `vram_budget_mib` | VRAM the model may use: the free VRAM minus `game_vram_reserve_mib` |
| `last_error` | Why the runtime failed, when `state` is `error`; printed as a `Runtime error:` line |

A server from before the local runtime reports no `runtime_status`. The two lines are then left out, the HUD card says that the server does not report a local runtime, and such a server ignores the three settings; at startup the client prints a warning when you gave one of them.

### What is logged

Each change is printed in the client terminal as a `[Steering]` line. It is also stored as `steering_events` in the JSONL record of the first step that follows it, with the instruction, its source, how it was applied and the time.
