<h1 align="center">客户端配置附录</h1>
<p align="center">连接、游戏配置、命令行、提示词与实时操控</p>
<p align="center"><a href="CONFIGURATION.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">客户端首页</a> · <a href="INSTALL.zh-CN.md">安装指南</a></p>

[A. 连接](#connection) · [B. 游戏配置](#games) · [C. 命令行](#command-line) · [D. 运行模式](#modes) · [E. 提示词](#prompts) · [F. 实时操控与 Next-Gen 模型](#steering)

<a id="connection"></a>

## A. 连接服务

默认连接同一台电脑的 `http://localhost:8000`：游戏与 Client 在 Windows 中运行，Server 在本机 WSL2 中运行。Windows 可通过 `localhost` 访问 WSL2 内的网络服务，见 [Microsoft WSL 网络说明](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost)。

<details>
<summary>分机部署与连接排查</summary>

- **使用另一台 GPU 主机**：将 `MODEL_BASE_URL` 改为 `http://<服务端地址>:8000`，并确认客户端能访问该主机的监听端口。
- **本机连不上**：先在 WSL2 中运行 `curl -s http://localhost:8000/health`，确认服务已就绪，再在 Windows 中检查同一地址。WSL 网络设置异常时，按上方官方说明检查 localhost 转发或使用 WSL 实例地址。
- **已有配置**：`MODEL_API_URL` 优先于 `MODEL_BASE_URL`。切换部署方式时，应同步更新或清除旧的完整 API 地址。

</details>

使用 `--model-api-url URL` 可以为本次运行选择兼容的推理服务。客户端依次检查命令行参数、`MODEL_API_URL` 和 `MODEL_BASE_URL`，最后使用 `http://localhost:8000`。客户端会加载 `client/` 目录和当前工作目录的 `.env`，已有环境变量优先于 `.env`。

三种配置都接受服务根地址、`/v1` 根地址，以及完整的 `/v1/chat/completions` 或 `/chat/completions` 地址。客户端保留反向代理的路径前缀。例如，`https://example.org/lumine/v1/chat/completions` 对应 `https://example.org/lumine/health` 和 `https://example.org/lumine/reset`。旧格式 `https://example.org/lumine/chat/completions` 使用相同的健康检查和重置地址。

设置 `MODEL_API_KEY` 后，客户端为健康检查、重置和推理请求都携带 Bearer 凭据。请填写最终地址，客户端将重定向视为错误。若向非回环 HTTP 地址配置令牌，客户端会发出提示。使用 HTTPS 可以保护传输中的凭据。

服务端设置了 `CONTROL_API_KEY` 时，控制写入（`POST /v1/control/*`）需要该令牌。请把 `LUMINE_CONTROL_API_KEY` 设为相同的值：客户端、`lumine2-steer` 和网页面板会在所有 `/v1/control/*` 请求中发送它。未设置 `LUMINE_CONTROL_API_KEY` 时，这些请求改为发送 `MODEL_API_KEY`。

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">环境变量</th>
    <th width="50%" align="left">说明</th>
    <th width="24%" align="left">默认值</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>BASE_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务地址</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>http:/<wbr>/<wbr>localhost:8000</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务根地址或完整推理地址，优先于 <code>MODEL_<wbr>BASE_<wbr>URL</code>。</td>
      <td valign="top" style="overflow-wrap: anywhere;">无</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>NAME</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">模型名</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>Lumine2</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>KEY</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">API Key</td>
      <td valign="top" style="overflow-wrap: anywhere;">无</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>MAX_<wbr>TOKENS</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">单次生成的最大 token 数</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>512</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>TIMEOUT</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">请求超时（秒）</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>60</code></td>
    </tr>
  </tbody>
</table>

设置 `POINTER_CONFINE=0` 可关闭在注入输入期间将鼠标指针尽力限制在所选游戏窗口内的保护（Windows 与 Linux 均支持）。

采样参数（temperature、top-p）由服务端配置。服务需要提供所选推理地址及对应的 `/health`、`/reset`，并在 `/health` 中返回上下文与思考配置。[Lumine API](../../server/docs/API.zh-CN.md)

<a id="games"></a>

## B. 游戏配置

启动时必须读取到配置文件：默认是 `client/` 目录的 `config.json`，也可以用 `--config` 指定其他路径。所有默认值都只写在配置文件里，代码中没有内置默认值。

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="30%" align="left">配置项</th>
    <th width="22%" align="left">位置</th>
    <th width="48%" align="left">说明</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅顶层（必填）</td>
      <td valign="top" style="overflow-wrap: anywhere;">默认任务指令，替换提示词中的 <code>&lt;instruction&gt;</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">该游戏的任务指令，覆盖 <code>default_<wbr>instruction</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅顶层（必填）</td>
      <td valign="top" style="overflow-wrap: anywhere;">默认的批次交接时先松开的按键</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">该游戏的交接按键，整个替换 <code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏进程名，用于自动聚焦窗口；不写则需手动切回游戏</td>
    </tr>
  </tbody>
</table>

优先级：命令行参数（`--instruction`、`--process-name`）> `games.<游戏>` > 顶层。`games` 可以省略；它的键必须与 `prompts/games/` 下的文件名完全一致（不含 `.txt`，`_cn` / `_en` 后缀也要一致，中英文版为独立条目）。名字对不上时只打印警告，该游戏使用顶层默认值。

`process_name` 是任务管理器“详细信息”里的 exe 名，同一游戏的不同版本可能不同，例如原神国服为 `YuanShen.exe`、国际服为 `GenshinImpact.exe`。填写后游戏必须已经打开，否则启动时报错找不到窗口。在 Linux 上，Proton/Wine 游戏沿用同一个 Windows exe 名，原生游戏则填写其二进制文件名，见 [Linux 说明](INSTALL.zh-CN.md#linux)。示例：

```json
{
  "default_instruction": "推进游戏主线剧情",
  "default_handoff_release_keys": ["W", "A", "S", "D"],
  "games": {
    "genshin_impact_cn": {"instruction": "推进游戏主线剧情，逐步探索和解锁地图"},
    "cyberpunk_2077_cn": {"process_name": "Cyberpunk2077.exe"},
    "my_game_cn": {"handoff_release_keys": ["Up", "Down", "Left", "Right"]}
  }
}
```

交接按键（`default_handoff_release_keys` / `handoff_release_keys`）：一批动作执行完、下一批还在推理时，这些按键会立即松开（一般填移动键，避免角色继续走）；其他仍按住的按键最多再保持 100 ms，等下一批接手。下一批已经推理好时，不会提前松开任何按键。按键名与模型动作协议相同（见 `lumine2_client/model/action_protocol.py` 的 `FORMAT_MAPPING`，不区分大小写），例如 `Up`、`Shift`、`Space`、`LB`。

配置项名写错、类型不对或按键名不支持时，启动时会直接报错。

<a id="adaptive-handoff"></a>

### 自适应移动续接

在 `config.json` 顶层将 `action_continuity.mode` 设为 `adaptive`，并在对应的 `games.<game>` 中配置 `action_profile`，即可启用。默认模式 `default` 沿用上面的批次交接按键。动作配置为空时不会自适应延长任何按键。

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `action_continuity.max_extension_ms` | `180` | 0 至 250 的整数。续接最晚在最后一片结束后的设定时限或预测动作回复时刻停止，以较早者为准。设为 0 可跳过续接等待。 |
| `action_continuity.visual_feedback` | `true` | 检查现有捕获画面是否显示持续运动，遇到场景突变或停滞时松键。开启或关闭都要求画面仍然新鲜，且前台窗口没有变化。 |
| `games.<game>.action_profile` | `{}` | 将动作协议中的按键映射为 `continuous`、`pulse`、`model_timed`、`relative_motion` 或 `unknown`。只有明确标记为 `continuous` 的键盘移动键可以续接。 |

续接只保持最后两片动作都包含且仍按住的移动键。其他输入遵循模型时序。收到停止指令、失去焦点、超时、请求失败或收到不兼容的回复时会松键。带内联思考的回复不参与动作延迟估计，收到后松开续接的移动键。

比较不同模式时，用 `action_slices_finished_monotonic` 或 `action_slices_duration_ms` 统计模型六片动作的执行时间。`action_overrun_ms` 也按六片动作计算。`action_finished_monotonic` 标记包含交接在内的工作线程返回时间。自适应续接时长和结束原因记录在 `action_continuity` 中。

<a id="command-line"></a>

## C. 命令行参数

`lumine2-client`、`python run.py` 和 `python -m lumine2_client` 接受相同参数。所有参数都可省略：

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">参数</th>
    <th width="50%" align="left">说明</th>
    <th width="24%" align="left">默认值</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--model-api-url URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">本次运行的兼容推理服务，优先于 <code>MODEL_<wbr>API_<wbr>URL</code> 和 <code>MODEL_<wbr>BASE_<wbr>URL</code>。</td>
      <td valign="top" style="overflow-wrap: anywhere;">读取环境变量或使用官方本机服务地址</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏名，即 <code>prompts/<wbr>games/<wbr></code> 下的文件名（不含 <code>.txt</code>）</td>
      <td valign="top" style="overflow-wrap: anywhere;">不传时列出所有游戏供选择</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">任务指令，覆盖 <code>config.json</code> 中的指令</td>
      <td valign="top" style="overflow-wrap: anywhere;">使用 <code>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--process-name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏进程名（如 <code>GTA5.exe</code>），用于自动聚焦窗口，覆盖 <code>config.json</code> 中的 <code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">使用 <code>config.json</code>；都没有时手动切回游戏</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--window-id</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">要聚焦并控制的已打开游戏窗口的句柄：Windows 上为 HWND，Linux 上为 X11 窗口 ID，可用十进制或 <code>0x</code> 十六进制。供让用户自行选择窗口的启动器使用；此时忽略 <code>config.json</code> 中的 <code>process_<wbr>name</code>。不能与 <code>--process-name</code> 同时使用</td>
      <td valign="top" style="overflow-wrap: anywhere;">按进程名查找窗口</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--start-delay</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">启动后等待多少秒再开始控制游戏</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>5</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--monitor-index</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">截图的显示器编号，从 1 开始；只有一块屏幕时不用设置</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--max-steps</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">最多推理次数，<code>0</code> 表示持续运行</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--frame-size</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">模型输入最大分辨率 <code>WxH</code>（如 <code>960x540</code>）或 <code>auto</code>（上限 <code>1920x1080</code>）；小于该尺寸的裁剪窗口不会放大。会覆盖环境变量 <code>LUMINE_FRAME_SIZE</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1280x720</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--no-crop-window</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">截取整个显示器画面，而不是自动裁剪到当前游戏窗口客户区。仅限 Windows；Linux 始终捕获整个显示器</td>
      <td valign="top" style="overflow-wrap: anywhere;">关闭</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--user-mouse-pause-ms</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">可选：检测到用户物理移动/点击鼠标后暂停代理 N 毫秒（忽略程序注入的 <code>SendInput</code>）；<code>0</code> 表示禁用，启用时推荐 <code>750</code>。仅限 Windows</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--execution-data-path</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">JSONL 日志路径</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>execution_<wbr>data/<wbr>general_<wbr>game_<wbr>async_<wbr>&lt;时间&gt;.jsonl</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--config</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">配置文件路径</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>client/<wbr></code> 目录的 <code>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--stop-on-stdin-close</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">标准输入关闭后立即停止并松开所有按键。启动客户端的程序可用这种方式在 Windows 和 Linux 上统一停止客户端；该程序退出时客户端也会停止。需要同时指定 <code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">关闭</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--instruction-file PATH</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">监视一个 UTF-8 文本文件；游戏过程中文件内容变化时，将其作为新的任务指令。启动时文件中已有的内容会作为初始指令（除非指定了 <code>--instruction</code>）。见<a href="#steering">实时操控</a></td>
      <td valign="top" style="overflow-wrap: anywhere;">关闭</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--web-hud</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏过程中提供实时网页操控面板（Live Web Steering HUD）</td>
      <td valign="top" style="overflow-wrap: anywhere;">关闭</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--hud-host HOST</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">面板监听的地址。面板没有登录验证，除非网络可信，否则请保持默认值</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>127.0.0.1</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--hud-port PORT</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">面板监听的端口</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>8765</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-preset</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">用指定的模型预设启用服务端的 Next-Gen Planner：<code>qwen4</code>、<code>muse_<wbr>glimmer_<wbr>1_<wbr>5</code> 或 <code>generic_<wbr>vlm</code>。在倒计时之前发送一次</td>
      <td valign="top" style="overflow-wrap: anywhere;">沿用服务端当前的设置</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-api-url URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">规划模型的 OpenAI 兼容 chat completions 地址</td>
      <td valign="top" style="overflow-wrap: anywhere;">服务端该预设的地址</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-model MODEL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">规划模型名称</td>
      <td valign="top" style="overflow-wrap: anywhere;">该预设的模型</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-reasoning-strength</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">规划模型的推理强度：<code>low</code>、<code>medium</code>、<code>high</code> 或 <code>xhigh</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务端的设置</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-runtime</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">规划模型的运行位置：<code>local_<wbr>llamacpp</code>（由服务端在自己的 GPU 上启动）、<code>external</code>（使用 <code>--planner-api-url</code> 指定的接口）或 <code>auto</code>（服务端有模型文件时本地运行）。见<a href="#local-runtime">本地运行</a></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务端的设置</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--game-vram-reserve-mib MIB</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务端为本地模型分配显存时留给游戏的显存，单位 MiB，范围 <code>0</code> 到 <code>28672</code>。单独使用时不会启用规划模型</td>
      <td valign="top" style="overflow-wrap: anywhere;">服务端的设置（<code>10240</code>）</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--planner-ctx-len TOKENS</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">本地规划模型的上下文长度，范围 <code>2048</code> 到 <code>1048576</code> 个 token</td>
      <td valign="top" style="overflow-wrap: anywhere;">服务端的设置</td>
    </tr>
  </tbody>
</table>

截图截的是整块显示器，不是单个窗口；多块屏幕时用 `--monitor-index` 选游戏所在的那块（编号顺序由 Windows 决定，通常 1 是主显示器）。在 Linux 上，Wayland 会话在屏幕共享对话框中选择显示器，`--monitor-index` 不起作用；X11 会话中主显示器编号为 1。

<a id="modes"></a>

## D. 运行模式

评测模式由服务端 `/health` 返回的 `reasoning`（服务端启动参数 `--reasoning` / `--no-reasoning`）决定，客户端不需要传模式参数：

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="28%" align="left">服务端模式</th>
    <th width="22%" align="left">客户端模式</th>
    <th width="50%" align="left">提示词结尾</th>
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

Adaptive Thinking：需要重新规划时输出思考与动作，其他帧只输出动作。服务端保留最近 `reasoning_history_rounds` 轮思考；默认 `force_thinking_steps` 与 `action_window_frames` 均为 `120`，连续 119 帧未思考时在第 120 帧强制思考并清空全部动作帧（锯齿式重置）；若关闭强制思考（`--force-thinking-steps -1`）或设为大于 `action_window_frames`，超出的动作帧在窗口内滑动，出现新的思考时清空。响应中必须包含 `reasoning_context`。

**Instant**

只输出动作，不保留历史思考。服务端按 `action_window_frames` 维护最近帧的滑动窗口，满了就淘汰最旧的一帧。请求带 `action_only: true`，由服务端在解码时禁止思考标记，保证只输出动作。

两种模式下 `/health` 都需要提供 `reasoning`、`force_thinking_steps`、`action_window_frames` 和 `max_len`；Reasoning 模式还需要 `reasoning_history_rounds`。配置不符合要求时会在启动时直接报错。

<a id="prompts"></a>

## E. 提示词与新增游戏

系统提示词由两部分组成：

- `prompts/games/<游戏>.txt` 是两种模式共用的部分（模式说明、输出格式、按键和玩法），写到 `**运行模式**`（英文模板为 `**Operating Mode**`）之前为止。内置提示词采用 `<game>_cn.txt` / `<game>_en.txt` 命名（如 `cyberpunk_2077_cn.txt`、`genshin_impact_en.txt`、`spider_man_2_cn.txt`）。
- `prompts/modes/<模式>.txt` 是对应模式的结尾（运行模式、目标，以及 Adaptive Thinking / `reasoning` 模式的历史思考说明）。文件名以 `_en` 结尾时自动匹配英文结尾 `<模式>.en.txt`。

拼接后只替换占位符：`<instruction>` 替换为任务目标，`<history_rounds>` 替换为服务端返回的 `reasoning_history_rounds`。

**新增与自定义提示词：** 新增游戏时，复制 `prompts/games/` 中已有的文件为 `prompts/games/<game>_cn.txt`（或 `_en.txt`），修改按键与玩法部分即可。推荐使 system prompt 的语言与游戏内使用的语言保持一致。你也可以自由添加或修改任意游戏的 system prompt，例如补充游戏背景知识、机制说明、注意事项或游玩策略，来引导模型行为并进一步提升其能力。

<a id="steering"></a>
<a id="next-gen"></a>

## F. 实时操控与 Next-Gen 模型

智能体运行期间，可以随时更换任务指令、暂停、恢复以及重新配置规划模型，无需重启客户端。

### 对服务端的要求

支持实时控制面的服务端会在 `/health` 中返回 `"control_plane": true`，并提供 `/v1/control/*` 接口。客户端启动时会打印当前属于哪种情况：

| 服务端 | 新指令的生效方式 | 服务端记忆 |
|---|---|---|
| 支持控制面 | `POST /v1/control/instruction`：服务端把新目标注入下一轮 | 保留 |
| 旧版（没有 `/v1/control/*`） | 客户端用新指令重新生成系统提示词 | 服务端会为变化后的提示词开始新的上下文 |

暂停、恢复和规划模型设置需要控制面。唯一的例外：正在运行的客户端的网页面板，在旧版服务端上也可以暂停该客户端。

### 三种操控方式

| 工具 | 启动方式 | 旧版服务端可用 |
|---|---|---|
| 指令文件 | 客户端加 `--instruction-file PATH` | 可用 |
| 网页面板 | 客户端加 `--web-hud`，或运行 `lumine2-steer hud` | 仅指令和暂停，且仅限 `--web-hud` |
| `lumine2-steer` | 另开一个终端，或由任意编排程序调用 | 仅 `status` 和 `set --write-file` |

**指令文件。** 客户端每 250 ms 检查一次文件。内容变化时，去掉首尾空白后的文本成为新指令；空文件和内容未变的保存会被忽略。文件必须是 UTF-8，不超过 4096 个字符，且不能包含 `<|`（模型特殊标记的起始符）。客户端比较的是文件内容本身，因此即使替换后的文件大小和修改时间都相同，也能发现变化。

如果文件无法使用，或服务端拒绝了其中的文本（除 408 和 429 之外的 HTTP 4xx），客户端只提示一次，不会再次发送该文本；保存修正后的指令即可继续。只有可能恢复的失败才会每 2 秒重发一次：没有收到回复、HTTP 408、429 或 5xx。在此期间到达的新指令（来自文件、网页面板或其他工具）会取消等待重发的那一条。

```powershell
python run.py --game cyberpunk_2077_cn --instruction-file .\instruction.txt
# 在另一个终端中，随时执行：
Set-Content -Encoding utf8 .\instruction.txt "进入右边的商店购买弹药"
```

**网页面板。** `--web-hud` 在客户端运行期间于 `http://127.0.0.1:8765/` 提供控制面板，显示引擎后端、当前目标、规划模型的子目标和卡住检测状态，还有一张 **Local Runtime & RTX 5090 Memory Budget** 卡片，显示服务端本地模型的状态（徽标：绿色 `ready`、闪烁的琥珀色 `starting`、中性色 `stopped`、红色 `error`）、已加载的 GGUF 文件、卸载策略、推测解码器和显存预算，并提供 `runtime` 选择和预留显存输入框（单位 MiB，默认 `10240`），见[本地运行](#local-runtime)。面板还提供暂停/恢复按钮、规划模型预设选择、`reasoning_strength` 选择和指令输入框：按 `Ctrl+Enter` 发送，点击下方的历史标签可再次发送之前的指令。界面标签为日文和英文。页面只使用 Python 标准库，并且只与客户端通信，由客户端转发给模型服务端。

面板没有登录验证。默认只监听 `127.0.0.1`。如果把 `--hud-host` 设为其他地址，任何能访问该地址的人都可以操控智能体。

无论监听哪个地址，面板都会拒绝来自其他网页的请求，并检查每个请求的 `Host` 头，防止其他网站把自己的域名指向本机来访问面板（DNS 重绑定）。面板接受 `localhost` 和回环地址，以及 `--hud-host` 指定的名称或地址。使用 `--hud-host 0.0.0.0`（或 `::`）时，面板接受任意 IP 地址，但不接受其他主机名：请用 `http://<IP 地址>:8765/` 打开，或者把要使用的名称作为 `--hud-host` 传入。服务端错误信息在显示到页面之前，会去掉其中的 Bearer 令牌和 URL 查询字符串。对于本地运行时的错误信息，页面还会去掉主目录路径中的用户名、访问令牌以及以 `名称=值` 或命令行选项形式给出的密钥，模型文件只显示文件名。规划模型接口的 `api_key` 不能从页面设置。

面板中的预设对应以下规划模型设置：

| 面板预设 | 规划模型设置 |
|---|---|
| SASH Only (planner off) | `enabled: false` |
| Hybrid: SASH + local Qwen4-35B-A3B (RTX 5090 + 64GB RAM) | `enabled: true`，`preset: qwen4`，`runtime: auto` |
| Hybrid: SASH + local MuseGlimmer 1.5 (RTX 5090 + 64GB RAM) | `enabled: true`，`preset: muse_glimmer_1_5`，`runtime: auto` |
| External VLM endpoint (generic_vlm) | `enabled: true`，`preset: generic_vlm`，`runtime: external` |

引擎后端本身（`sash`、`hybrid` 或 `nextgen_vlm`）在服务端启动时确定，客户端无法更改。后端为 `nextgen_vlm` 时，两个本地预设显示为 `Direct: local Qwen4-35B-A3B (RTX 5090, draft-mtp)` 和 `Direct: local MuseGlimmer 1.5 (RTX 5090, draft-dflash)`，发送的设置相同。最后一个预设以前叫 Direct VLM。

**`lumine2-steer`。** 随客户端一起安装，`python steer.py` 是同一个程序。服务端地址依次取自 `--server-url`、`MODEL_API_URL`、`MODEL_BASE_URL`、`http://127.0.0.1:8000`。Bearer 令牌优先使用 `LUMINE_CONTROL_API_KEY`，未设置时使用 `MODEL_API_KEY`。

```powershell
lumine2-steer status
lumine2-steer set "进入右边的商店购买弹药"
lumine2-steer pause
lumine2-steer resume
lumine2-steer planner --enable --preset muse_glimmer_1_5 --reasoning-strength high
lumine2-steer planner --runtime local_llamacpp --game-vram-reserve-mib 10240
```

| 命令 | 选项 | 作用 |
|---|---|---|
| `status` | | 引擎后端、指令及其版本、暂停状态、规划模型的预设、模型和子目标、本地运行时及其显存预算（服务端报告时）、卡住检测 |
| `set "<指令>"` | `--no-force-thinking`、`--reset-session`、`--source NAME`、`--write-file PATH` | 立即设置指令，支持任意语言。`--write-file` 不调用服务端，而是把文本写入由 `--instruction-file` 监视的文件 |
| `pause` / `resume` | `resume --force-thinking` | 暂停或恢复智能体 |
| `planner` | `--enable` / `--disable`、`--preset`、`--model`、`--api-url`、`--interval-steps`、`--reasoning-strength`、`--trigger-now`、`--runtime`、`--game-vram-reserve-mib`、`--ctx-len` | 修改规划模型；不带选项时只显示 |
| `hud` | `--hud-host`、`--hud-port` | 不启动游戏客户端，单独提供网页面板。这两个选项的检查方式与客户端相同 |

所有命令都接受 `--server-url URL` 和 `--json`（打印服务端的原始回复）。退出码：成功为 `0`，出错为 `1`，服务端没有控制面为 `3`。

### 暂停

暂停时，客户端会执行完当前的动作批次，释放模型按住的所有按键和鼠标按钮，并停止发送画面。屏幕捕获保持打开，恢复后立即用新画面继续。任何工具设置的暂停，客户端都会在下一帧的回复中得知；来自该客户端自己的网页面板时立即生效。

暂停、恢复和每一条新指令都会开始新的一代操控（steering generation）。更早一代的回复和动作会被丢弃（日志中为 `"action_status": "discarded"` 和 `"discard_reason": "steering_generation"`），变更到达时正在执行的批次不会为后续批次保留任何按键。下一个动作总是来自变更之后捕获的画面。客户端暂停、恢复或更改指令时已经在途的回复无法撤销这次变更：对于在客户端最近一次控制请求得到应答之前就已发出的请求，客户端会忽略其中携带的控制状态。

### Next-Gen 模型

Next-Gen Planner 是服务端上的第二个、更大的视觉语言模型，它把高层指令拆成简短的子目标，交给 Lumine2 动作模型执行。模型运行在服务端：由服务端自己在 GPU 上启动，或者使用外部接口；客户端只负责选择和配置。

| 预设 | 模型 | 说明 |
|---|---|---|
| `qwen4` | `Qwen/Qwen4-35B-A3B-FP8`、`Qwen/Qwen4-35B-A3B`、`qwen4-max`；本地为 `Qwen4-35B-A3B-UD-IQ4_XS`（GGUF） | 本地推测解码器：`draft-mtp` |
| `muse_glimmer_1_5` | `meta-models/Muse-Glimmer-1.5-30B`、`meta-models/Muse-Glimmer-30B`；本地为 `Muse-Glimmer-1.5-30B-INT4-Q4_K`（GGUF） | 使用 `reasoning_strength`：`low`、`medium`、`high` 或 `xhigh`。本地推测解码器：`draft-dflash` |
| `generic_vlm` | 任意 OpenAI 兼容的视觉语言模型接口 | 需要给出 `--planner-api-url` 和 `--planner-model`；始终为外部接口 |

可以在启动时用 `--planner-*` 参数设置，也可以随时用 `lumine2-steer planner` 或网页面板设置。连接旧版服务端时，`--planner-*` 参数和 `--game-vram-reserve-mib` 会被忽略并给出警告。

<a id="local-runtime"></a>

### 在 RTX 5090（32 GB 显存）和 64 GB 内存上本地运行

带本地运行时的服务端会自己启动 `Qwen4-35B-A3B` 和 `MuseGlimmer 1.5`：通过 `llama-server` 在自己的 GPU 上加载模型目录中的 GGUF 文件。不需要第二台机器，也不需要云端接口：游戏、Lumine2 服务端和模型共用一块 RTX 5090（32 GB 显存）和 64 GB 内存。服务端的引擎后端决定使用以下两种模式中的哪一种：

| 模式 | 服务端后端 | 显存中的内容 | 本地模型的放置方式 |
|---|---|---|---|
| **Hybrid** | `hybrid` 或 `sash`，并启用规划模型 | 游戏（约 10 GiB）、SASH 动作模型（约 14.5 GiB）和规划模型 | 模型使用剩余的 4.5 到 6 GiB 显存，其余部分放入内存（`fit_strategy: hybrid_vram_sysram_offload`）。不加载推测解码器 |
| **Direct** | `nextgen_vlm` | 游戏（约 10 GiB）和模型，由模型直接玩游戏。不加载 SASH | 模型全部或几乎全部放在 GPU 上，并带推测解码器：Qwen4 用 `draft-mtp`，MuseGlimmer 1.5 用 `draft-dflash`（`fit_strategy: gpu_resident_speculative`；显存预算不足以加载解码器时为 `gpu_resident`） |

Hybrid 模式下，SASH 动作模型保证 200 ms 的动作预算，规划模型只是每隔若干步设定一次子目标，因此部分放在内存中的模型也足够快。Direct 模式下每个动作都由该模型产生，所以它必须留在 GPU 上。

**为游戏预留的显存。** 服务端先测量空闲显存，留出 `game_vram_reserve_mib` 给游戏，其余部分作为模型的显存预算。默认值为 `10240` MiB（10 GiB）。游戏卡顿或显存不足时调大；游戏较轻时调小，让模型更多地放在 GPU 上。范围是 `0` 到 `28672` MiB。修改它可能会重启本地模型，需要若干秒；在此期间运行时状态为 `starting`，完成后回到 `ready`。

```powershell
# 启动时
python run.py --game cyberpunk_2077_cn --planner-preset qwen4 --planner-runtime auto --game-vram-reserve-mib 10240
# 随时执行
lumine2-steer planner --game-vram-reserve-mib 12288
lumine2-steer planner --enable --preset muse_glimmer_1_5 --runtime local_llamacpp --ctx-len 16384
```

| 设置 | 启动参数 | `lumine2-steer planner` | 取值 |
|---|---|---|---|
| `runtime` | `--planner-runtime` | `--runtime` | `auto`：服务端有模型文件时本地运行，否则使用外部接口。`local_llamacpp`：始终本地运行。`external`：始终使用 `api_url` 指定的接口 |
| `game_vram_reserve_mib` | `--game-vram-reserve-mib` | `--game-vram-reserve-mib` | `0` 到 `28672` MiB；服务端默认 `10240` |
| `ctx_len` | `--planner-ctx-len` | `--ctx-len` | `2048` 到 `1048576` 个 token |

客户端在发送之前会检查这些值。单独使用 `--planner-runtime`、`--game-vram-reserve-mib` 和 `--planner-ctx-len` 不会启用规划模型：它们只说明本地模型如何运行。网页面板的 **Local Runtime & RTX 5090 Memory Budget** 卡片中有同样的运行方式选择和预留显存输入框。如果服务端设置了 `CONTROL_API_KEY`，或者请求不是来自服务端本机，修改这三项设置和修改 `api_url` 一样需要控制令牌：请设置 `LUMINE_CONTROL_API_KEY`。

**运行时状态。** `lumine2-steer status`、`lumine2-steer planner` 和网页面板会显示服务端在 `planner.runtime_status` 中报告的内容：

```text
Local runtime:   ready, runtime=auto, active_mode=local_llamacpp, model_file=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, fit_strategy=hybrid_vram_sysram_offload, speculative=none
VRAM budget:     model 4410 MiB, game reserve 10240 MiB, GPU total 32607 MiB, ctx_len=16384
```

| 字段 | 含义 |
|---|---|
| `state` | `stopped`、`starting`、`ready`、`external`（正在使用外部接口）或 `error` |
| `active_mode` | `runtime` 实际解析成的方式：`local_llamacpp` 或 `external` |
| `model_file` | 已加载的 GGUF 文件 |
| `fit_strategy` | `gpu_resident_speculative`、`gpu_resident`、`hybrid_vram_sysram_offload` 或 `external` |
| `speculative` | `draft-mtp`、`draft-dflash` 或 `none` |
| `vram_budget_mib` | 模型可以使用的显存：空闲显存减去 `game_vram_reserve_mib` |
| `last_error` | `state` 为 `error` 时运行时失败的原因；显示为 `Runtime error:` 一行 |

没有本地运行时的旧服务端不报告 `runtime_status`。这时上面两行不会显示，面板卡片会说明服务端不报告本地运行时，这样的服务端也会忽略这三项设置；启动时如果给出了其中任何一项，客户端会打印一条警告。

### 日志

每次变化都会在客户端终端打印一行 `[Steering]`，并以 `steering_events` 记录在其后第一个步骤的 JSONL 记录中，包含指令、来源、生效方式和时间。
