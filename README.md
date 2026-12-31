# XavierClaw

**SO-100 robotic arm simulation with local language control and live Foxglove telemetry**

XavierClaw is a local, safety-bounded natural-language controller for an SO-100-style robotic arm simulation. It combines MuJoCo, a Flask robot API, a local Ollama agent, optional Telegram control, and Foxglove. The MuJoCo viewer shows the simulation; Foxglove receives the live scene, robot state, camera feeds, perception, and interaction events.

The project is simulation-first. It does not need a cloud AI API, ROS, a database, Docker, or external message brokers.

> **Safety note:** This project can issue physical-style movement commands. Treat Telegram access as control access. Run it only on a trusted machine and network, and review commands before adapting it to real hardware.

## Demo

https://github.com/user-attachments/assets/7d1f27ab-bded-40cc-8e15-72538dea701c

https://github.com/user-attachments/assets/8ae0ae33-2a7a-4435-b125-439b94f109e6

https://github.com/user-attachments/assets/98cbb9ba-5e85-4c6d-8ff6-d63ec3b410b7

## What it includes

- MuJoCo SO-100 simulation with a desktop viewer, cameras, pick/place routines, and collision inspection.
- Flask API for robot actions, state, camera perception, and idle mood control.
- Local Ollama agent with tool schemas, reachable-envelope checks, bounded tool calls, per-chat serial processing, and automatic prompt compaction.
- Camera-based picking: the overhead RGB-D camera and AprilTags locate targets for the normal pick and stacking routines.
- Persistent graph memory for lasting facts, with matching memories recalled into conversation and a live Foxglove visualization.
- On-demand top and laptop camera snapshots, topic inspection, and scoped project-file reading.
- Staged file edits that show a diff and require a one-time approval command before writing.
- Idle personality motion, including breathing, looking around, slumping, and short wrist taps.
- Heartbeat scheduler that restores the calm mood on activity and can send periodic Telegram nudges after long idle periods.
- Foxglove bridge with live telemetry, camera feeds, point cloud, and MCAP recording.
- Terminal console and optional Telegram bot.
- Bounded Telegram retry/reconnect handling that never reruns an agent turn after a delivery failure.
- Experimental MCP server for external model hosts.

## Prerequisites

- Windows 10/11 with a desktop session (the MuJoCo server opens a viewer).
- Python 3.10 or newer. Python 3.11 is the tested version.
- [Ollama](https://ollama.com/download) installed and available on `PATH`.
- [Foxglove](https://foxglove.dev/download) for live telemetry.
- A Telegram bot token, only if you want Telegram control.

All Python packages are listed in `requirements.txt`. The MuJoCo model and mesh assets are included in `simulation/so_arm100/`; there are no submodules and no extra asset downloads.

## Quick start

1. Install Python 3.11 or newer, Ollama, and Foxglove.
2. Pull the configured model in a terminal: `ollama pull qwen3.5:4b`.
3. Double-click `launch.bat`. On first run it creates `.venv` and installs the required Python packages, then starts the MuJoCo viewer, the XavierClaw console, the Foxglove bridge, and MCAP recording.
4. In Foxglove, connect to **`ws://localhost:8766`**.
5. In Foxglove, add a 3D panel and a Raw Messages panel (useful topics are listed below).

Use the `robot>` console to give commands, for example `pick up the blue sphere`. Type `/help` for console commands and `/exit` for a clean shutdown. Foxglove recordings are saved under `logs/` as MCAP files; agent turn records go to `data/turns.jsonl`.

### Manual setup (PowerShell)

If you prefer not to use `launch.bat`:

```powershell
git clone https://github.com/Ahmed-Xavier/OpenClaw-Robotic-Arm.git
cd OpenClaw-Robotic-Arm

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

ollama pull qwen3.5:4b

# Optional: enable Telegram.
Copy-Item "XavierClaw\.env.example" "XavierClaw\.env"

python launcher.py
```

`launch.bat` is the shortcut for `python launcher.py`. The launcher checks Ollama, starts the Flask/MuJoCo service, creates the agent, and starts Telegram when a token is set.

### Terminal-only robot API

To run only the simulation API and the MuJoCo viewer:

```powershell
python simulation/server.py
```

To use the simulation's direct menu without the agent:

```powershell
python simulation/robot_api.py
```

## Console commands

At the `robot>` prompt:

```text
/help                 Show console commands
/status               Show robot, Ollama, Flask, and Telegram state
/telegram             Show Telegram diagnostics
/telegram connect     Retry starting Telegram polling
/quiet                Mute heartbeat Telegram messages
/unquiet              Unmute heartbeat Telegram messages
/approve CODE         Apply a staged project-file edit
/deny CODE            Discard a staged project-file edit
/new                  Reset the terminal conversation
/exit                 Shut down cleanly
```

Example requests:

```text
pick up the sphere
place it on the right pad
show me the camera
```

## Configuration

`XavierClaw/.env` is created from the safe template on first launch. The default path works without edits. Blank values use the defaults below. Keep secrets in the local `.env` and never commit it.

| Setting | Default | Purpose |
|---|---:|---|
| `TELEGRAM_BOT_TOKEN` | unset | Enables Telegram when provided. |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama server. |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Model used for planning and replies. |
| `FLASK_URL` | `http://127.0.0.1:8765` | Robot API endpoint used by the agent. |
| `OLLAMA_TIMEOUT_SECONDS` | `60` | Per-request Ollama timeout. |
| `FLASK_TIMEOUT_SECONDS` | `60` | Physical-action API timeout. |
| `MAX_AGENT_ROUNDS` | `6` | Maximum model reasoning rounds per request. |
| `MAX_TOOL_CALLS_PER_TURN` | `4` | Maximum robot tool calls per request. |
| `MAX_HISTORY_TURNS` | `6` | Conversation history kept per chat. |
| `XAVIERCLAW_NUM_CTX` | `16384` | Ollama context window used for each request. |
| `XAVIERCLAW_BREATHING` | `1` | Enable subtle idle breathing motion. Set to `0` to disable. |
| `XAVIERCLAW_MOODS` | `1` | Enable idle personality poses. Set to `0` to disable. |
| `XAVIERCLAW_HB_BORED_S` | `180` | Idle seconds before the scheduler marks Army bored. |
| `XAVIERCLAW_HB_REACH_S` | `300` | Idle seconds before heartbeat nudges become eligible. |
| `XAVIERCLAW_HB_LOOK_S` | `30` | Duration of the look-around mood before slumping. |
| `XAVIERCLAW_HB_NUDGE_S` | `300` | Minimum idle seconds between heartbeat nudges. |
| `XAVIERCLAW_HB_QUIET` | `23:00-08:00` | Local quiet-hours window for Telegram nudges. |

Ports:

- **8765** — robot API
- **8766** — Foxglove WebSocket
- **8767** — local Foxglove event intake

The robot API has no authentication. Do not expose these ports to an untrusted network.

## Telegram setup (optional)

1. Create a bot with Telegram's BotFather and copy its token.
2. Put the token in `XavierClaw/.env` as `TELEGRAM_BOT_TOKEN`.
3. Run `launch.bat` (or `python launcher.py`).
4. In the console, run `/telegram` to check DNS, HTTPS, authentication, and polling status.

Without a token, the terminal workflow still works fully. The bot uses one polling loop and handles commands one at a time per chat. Short polling failures reconnect with backoff; outbound delivery retries never recompute the robot action.

## Foxglove topics

- `/robot/state` — joint values, contact count, busy and holding state.
- `/tf` and `/scene/static` — live robot frames and scene geometry.
- `/camera/wrist/live/compressed` — live wrist camera.
- `/camera/top/live/compressed` — live overhead camera.
- `/camera/top_depth/live/compressed` — depth visualization.
- `/perception/raw_cloud` — live point cloud.
- `/army/launcher_events` — conversation and agent lifecycle/tool events.
- `/army/api_calls` — robot API requests and responses.
- `/army/llm_request` — complete Ollama request body: messages, system prompt, tool definitions, model, and options.
- `/army/llm_response` — complete Ollama response: assistant text, thinking (if returned), tool calls, and raw timing/token data.
- `/army/context_usage` — input/output/total token counts, context limit, durations, and output tokens per second. Request, response, and usage messages share a `request_id` and include `chat_id` and model round.
- `/army/chat` — readable user/assistant conversation.
- `/army/tools` — tool calls and results.
- `/army/memory_graph` — persistent fact links rendered beside the arm.

### Inspecting model input, output, and tokens

In Foxglove, add a **Raw Messages** panel and select `/army/llm_request`, `/army/llm_response`, or `/army/context_usage`:

- Expand `data.request.messages` to see the exact ordered context sent to Ollama, including the system prompt and chat history. Expand `data.request.tools` for the tool schemas and `data.request.options` for generation settings.
- Expand `data.response.message` for the model's content, thinking, and tool calls. `data.response` also holds Ollama's raw response metadata.
- In `data`, `input_tokens` is Ollama's prompt token count, `output_tokens` is its generated token count, and `total_tokens` is their sum for that model round. `output_tokens_per_second` and the duration fields show speed and timing. These values are per request/round, not one total for a whole multi-round user turn.
- Match request, response, and usage entries by `data.request_id`. Use `data.chat_id` and `data.round` to follow a conversation and its model rounds.

For a live token chart, add a **Plot** panel and plot `/army/context_usage.data.input_tokens`, `.output_tokens`, or `.total_tokens`. See the [Plot panel guide](https://docs.foxglove.dev/docs/visualization/panels/plot).

Full model requests and responses are stored in the local MCAP recordings under `logs/`, including the system prompt and conversation text.

### Conversation history and prompt compaction

Each chat keeps up to `MAX_HISTORY_TURNS` recent user turns. Before a model request, the agent estimates the prompt size, including tool schemas. If it exceeds 60% of the configured context window, the agent shortens bulky results and replies from earlier turns. If that is not enough during a multi-step tool turn, it folds older tool exchanges into a compact action summary while keeping the current request and latest tool-call batch intact. The summary reminds the model to use live `state` for current physical facts. `/new` clears the chat history; saved graph memories remain in `data/memory_graph.json`.

### Persistent graph memory

Army can save lasting facts about people, preferences, and projects through the `remember` tool. Facts are stored as subject-relation-object links in `data/memory_graph.json`, survive `/new` and restarts, and are recalled when a later message mentions a linked name. The graph is published to Foxglove on `/army/memory_graph` and shown beside the arm in a 3D panel. The tool is intended for lasting facts, not current object positions or one-off commands; use the `state` tool for live physical truth.

## HTTP API

`server.py` exposes these local endpoints on port 8765:

| Method | Path | Description |
|---|---|---|
| `POST` | `/move_to` | Move to `{"x": ..., "y": ..., "z": ...}`. |
| `POST` | `/pick` | Pick `cube` or `sphere`; optional `{"target": "sphere"}`. |
| `POST` | `/place` | Place at `{"x": ..., "y": ..., "z": ...}`. |
| `POST` | `/gripper` | Set gripper openness. |
| `GET` | `/state` | Read concise robot state. |
| `GET` | `/state/full` | Read MuJoCo debug telemetry. |
| `GET` | `/camera` | Save and return a wrist-camera image path. |
| `GET` | `/camera/top` | Capture and return a one-shot top-camera image path. |
| `GET` | `/topics` | List topics observed by the running Foxglove bridge. |
| `POST` | `/reset_home` | Return to the home pose. |
| `GET` | `/collisions` | Report current contact pairs. |
| `POST` | `/scenario` | Run scenario `A`, `B`, or `C`. |
| `*` | `/perceive` | Run top-camera perception and publish detections to Foxglove. |

Run only one `server.py` instance at a time. It owns one global MuJoCo viewer and robot state; the Flask reloader is turned off on purpose.

## Object perception and coordinates

The top-camera perception pipeline combines RGB and depth images to estimate object positions. AprilTags calibrate the camera to the workspace grid and give the camera-to-robot transform. Object X/Y coordinates are found in that calibrated grid; Z is measured from the depth image and transformed into robot coordinates. The `/perceive` endpoint publishes detections and perception data for Foxglove.

The normal deterministic `pick` routine gets its target coordinates from this camera, not from MuJoCo object coordinates. It folds the arm into a compact Z shape above its base with the jaws pointing down (the look pose, in `tools/look_pose.json`), calibrates against the AprilTags, and detects the object's centre from RGB and depth. `stack` and `build_tower` also use camera observations to locate the tower base and the other objects. MuJoCo still supplies physics and is used to verify that a grasp lifted the object and that a tower is centred and at the expected height. `XAVIERCLAW_PICK_SOURCE=mujoco` remains available as a legacy comparison override; the default is camera localization.

## Idle personality and heartbeat

When the arm is idle, its simulation loop adds subtle breathing motion after a short pause. The mood controller supports `calm`, `look`, `slump`, and `tap` poses, blending transitions smoothly and removing idle offsets before commanded movement. The `/mood` API can read or set the current pose.

The heartbeat scheduler tracks console and Telegram activity. New activity returns the mood to calm. After the configured bored threshold it looks around briefly, then slumps; after the reach-out threshold it can queue an in-character Telegram message to the saved owner chat. Nudges respect the configured quiet hours and `/quiet` and `/unquiet` controls. Delivery requires Telegram to be configured and polling online. The heartbeat is enabled by default; set `XAVIERCLAW_HEARTBEAT=0` to disable it.

## Camera, topics, and project files

Army can take an on-demand image from the simulation's top camera. It can also take one still image from the laptop camera, but only after the user explicitly asks for the laptop camera or webcam. Camera images are sent to the configured local Ollama model for visual analysis and are not added to Foxglove request logs. Snapshots are saved under `data/captures/` and are sent back in Telegram when the request came from Telegram. A local model with vision support is required for visual descriptions.

Army can list the topics observed by the running Foxglove bridge and read UTF-8 project text/source files under `XavierClaw/`. File tools reject paths outside that folder, symbolic links, binary files, and `.env` secrets.

When asked to change a file, Army prepares a diff and gives a short approval code. Review the diff, then send `/approve CODE` to apply it or `/deny CODE` to discard it. If exactly one edit is pending in that chat, `/approve` and `/deny` also work without the code. A new edit to the same file replaces that chat's older pending edit. Approval is one-time, tied to the chat that requested the edit, expires after five minutes, and fails if the original file changed after the diff was prepared. Writes replace existing files only.

## MCP server (experimental)

The optional `mcp_arm_server.py` exposes XavierClaw robot controls through the Model Context Protocol (MCP), so a compatible external model host can discover and call tools such as `state`, `move_to`, `pick`, `place`, and `camera`. It is a separate stdio process managed by the MCP host; it is not a second robot server.

To connect an MCP host:

1. Start XavierClaw with `launch.bat` so the robot API is available on port 8765.
2. In the host's MCP configuration, set the command to this project's `.venv\Scripts\python.exe` and the argument to the full path of `XavierClaw\mcp_arm_server.py`.
3. Set the working directory to the XavierClaw project root. If needed, set `ARM_API_URL` to `http://127.0.0.1:8765`.
4. Restart or refresh the MCP host so it starts the server and lists its tools.

Use with external models and hosts is experimental; client setup and behavior are not validated across all hosts. MCP tools control the running simulation through the local robot API, so only connect a trusted host and review its requested actions.

## Tests

Install the test dependency, then run the full mocked suite:

```powershell
python -m pip install pytest
python -m pytest -q "XavierClaw"
```

Tests do not need a real Telegram token, Ollama service, or MuJoCo viewer.

## Folder layout

```text
XavierClaw/
├── launch.bat                 First-run setup and application launcher
├── launcher.py                Service lifecycle and interactive console
├── README.md                  Project guide
├── requirements.txt           Python dependencies
├── Notes.txt                  Project notes
├── XavierClaw/                Agent, bot, configuration and runtime helpers
├── simulation/                Server, robot API, perception and SO-100 model
├── studio/                    Foxglove perception message definitions
├── tools/                     Camera look pose configuration
├── data/                      Agent turn history and memory
└── logs/                      Server log, MCAP recordings and repair_mcap.py
```

## Troubleshooting

- **`ollama did not start within 20s`:** Start Ollama manually, check that `ollama list` works, and make sure `qwen3.5:4b` was pulled. Telegram can still poll while Ollama recovers, but agent requests need Ollama to answer.
- **Telegram shows authenticated but polling offline:** Run `/telegram connect`. If startup stopped before Telegram started, restart with the current launcher.
- **No MuJoCo viewer, or a stale viewer:** Make sure only one `server.py` process is listening on port 8765, then restart the launcher.
- **Foxglove cannot connect:** Check that XavierClaw is running and that you connect to `ws://localhost:8766`.
- **PowerShell blocks virtual-environment activation:** Run `Set-ExecutionPolicy -Scope Process Bypass` in the current terminal, then activate `.venv` again.

## Limits and notes

- Run one XavierClaw instance at a time. The robot API owns the MuJoCo model and viewer.
- This is a local simulation and development API, not a production robot-control system. It has no user authentication, durable job queue, or restart deduplication.
- The arm is a simulation. The included controls are not approved for real hardware. Do not connect it to a physical arm without a separate hardware safety review, emergency-stop design, access control, and physical validation.

## Roadmap / To do

### Expressive, interactive character

- Make the arm look toward the user while they speak and follow their position during conversation.
- Add a simple beeping sound as a voice or audio feedback style.

### Voice interaction

- Add real-time audio streaming for voice chat.

### Learning and memory

- Reinforcement learning remains experimental and is not included in this repository.

### Multi-robot coordination

- Develop XavierClaw as a leader that can coordinate and assign tasks to other robots or subordinate agents ("minions"). This capability is planned, not implemented.
- Continue development of the leader arm; it is in progress.
- Extend control to additional robot types.
