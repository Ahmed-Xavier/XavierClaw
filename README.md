# XavierClaw

**SO-100 robotic arm simulation with local language control and live Foxglove telemetry**

XavierClaw combines MuJoCo, a Flask robot API, a local Ollama agent, and Foxglove. The MuJoCo viewer shows the simulation; Foxglove receives the live scene, robot state, camera feeds, perception, and interaction events.

## Demo

[Watch the XavierClaw demo](docs/xavierclaw-demo.mp4)
https://github.com/user-attachments/assets/7d1f27ab-bded-40cc-8e15-72538dea701c

## Quick start

1. Install Python 3.11 or newer, [Ollama](https://ollama.com/download), and [Foxglove](https://foxglove.dev/download).
2. Pull the configured model in a terminal: `ollama pull qwen3.5:4b`.
3. Double-click `launch.bat`. On first run it creates `.venv` and installs required Python packages automatically, then starts the MuJoCo viewer, XavierClaw console, Foxglove bridge, and MCAP recording.
4. In Foxglove, connect to **`ws://localhost:8766`**.
5. In Foxglove, add a 3D panel and Raw Messages panel. Useful topics:
   - `/robot/state` — joint values, contact count, busy and holding state.
   - `/tf` and `/scene/static` — live robot frames and scene geometry.
   - `/camera/wrist/live/compressed` — live wrist camera.
   - `/camera/top/live/compressed` — live overhead camera.
   - `/camera/top_depth/live/compressed` — depth visualization.
   - `/perception/raw_cloud` — live point cloud.
   - `/army/launcher_events` — conversation and agent lifecycle/tool events.
   - `/army/api_calls` — robot API requests and responses.
   - `/army/llm_request` - complete Ollama request body: conversation messages, system prompt, tool definitions, model, and options.
   - `/army/llm_response` - complete Ollama response, including assistant text, thinking (if returned), tool calls, and raw timing/token metadata.
   - `/army/context_usage` - input/output/total token counts, context limit, durations, and output tokens per second. Request, response, and usage messages share a `request_id` and include `chat_id` and model round.
   - `/army/chat` - readable user/assistant conversation; `/army/tools` - tool calls and results.

Use the `robot>` console to issue commands, for example `pick up the blue sphere`. Type `/help` for console commands and `/exit` for clean shutdown. Foxglove recordings are saved under `logs/` as MCAP files; agent turn records go to `data/turns.jsonl`.

### Inspecting model input, output, and tokens

In Foxglove, add a **Raw Messages** panel and select `/army/llm_request`, `/army/llm_response`, or `/army/context_usage`:

- Expand `data.request.messages` to inspect the exact ordered context sent to Ollama, including the system prompt and chat history. Expand `data.request.tools` for the tool schemas and `data.request.options` for generation settings.
- Expand `data.response.message` for the model's returned content, thinking, and tool calls. `data.response` also contains Ollama's raw response metadata.
- In `data`, `input_tokens` is Ollama's prompt token count, `output_tokens` is its generated token count, and `total_tokens` is their sum for that model round. `output_tokens_per_second` and the duration fields show generation speed and timing. These are per request/round, not one aggregate for an entire multi-round user turn.
- Match request, response, and usage entries by `data.request_id`. Use `data.chat_id` and `data.round` to follow a conversation and its model rounds.

For a live token chart, add a **Plot** panel and plot `/army/context_usage.data.input_tokens`, `/army/context_usage.data.output_tokens`, or `/army/context_usage.data.total_tokens`. Foxglove's Plot panel accepts numeric fields from topics. [Plot panel guide](https://docs.foxglove.dev/docs/visualization/panels/plot).

Full model requests and responses are included in local Foxglove MCAP recordings under `logs/`, including the system prompt and conversation text.

## Folder layout

```text
XavierClaw/
├── launch.bat                 First-run setup and application launcher
├── launcher.py                Service lifecycle and interactive console
├── server.py                  Local robot REST API
├── robot_api.py               MuJoCo model, motion, grasp and camera logic
├── foxglove_bridge.py         WebSocket, telemetry, camera and MCAP publisher
├── army_log.py                Structured event intake for Foxglove
├── perception.py              Top-camera detection and calibration
├── sim_camera.py              MuJoCo overhead camera wrapper
├── vision_state.py            Observation helper
├── skills.py                  Deterministic robot task routines
├── XavierClaw/                Ollama agent, Telegram client, prompts and tools
├── simulation/so_arm100/      Model XML, mesh assets and license
├── studio/                    Foxglove perception message definitions
├── tools/                     Camera look pose configuration
├── data/                      Agent turn history
└── logs/                      Server log and Foxglove MCAP recordings
```

## Configuration

`XavierClaw/.env` is created from the safe template on first launch. The default path works without edits. The optional `TELEGRAM_BOT_TOKEN` enables Telegram control. Keep secrets in the local `.env`; do not send it in a public repository.

The local robot API uses port **8765**, Foxglove uses WebSocket port **8766**, and the local Foxglove event intake uses port **8767**. The robot API binds to the local machine's interfaces and has no authentication; keep it on a trusted network.

## Object perception and coordinates

The top-camera perception pipeline combines RGB and depth images to estimate object positions. AprilTags calibrate the camera to the workspace grid and establish the camera-to-robot transform. Object X/Y coordinates are determined in that calibrated grid; Z is measured from the depth image and transformed into robot coordinates. The `/perceive` endpoint publishes detections and perception data for Foxglove.

In this simulation, the deterministic `pick` routine currently reads object positions directly from the MuJoCo scene. It does not yet use the `/perceive` output as its pick target; camera-based perception is available as a separate pipeline.

## MCP server - experimental external-model integration

The optional `mcp_arm_server.py` exposes XavierClaw robot controls through the Model Context Protocol (MCP), so a compatible external model host can discover and call tools such as `state`, `move_to`, `pick`, `place`, and `camera`. The MCP server is a separate stdio process managed by the MCP host; it is not launched as a second robot server.

To connect an MCP host:

1. Start XavierClaw with `launch.bat` so the local robot API is available on port 8765.
2. In the host's MCP server configuration, set the command to this project's `.venv\Scripts\python.exe` and the argument to the full path of `mcp_arm_server.py`.
3. Set the MCP server working directory to the XavierClaw project root. If needed, set `ARM_API_URL` to `http://127.0.0.1:8765`.
4. Restart or refresh the MCP host so it launches the server and lists its tools.

Use with external models and hosts is experimental; client configuration and behavior have not been validated across all hosts. MCP tools control the running simulation through the local robot API, so only connect a trusted host and review its requested actions.

## Notes

- Run one XavierClaw instance at a time. The robot API owns the MuJoCo model and viewer.
- The arm is a simulation. The included controls are not approved for real hardware.

## Roadmap / To do

### Expressive, interactive character

- Add natural NPC-like movement, including subtle idle motion and breathing.
- Make the arm look toward the user while they speak and follow their position during conversation.
- Add a simple beeping sound as a voice or audio feedback style.

### Voice interaction

- Add real-time audio streaming for voice chat.

### Learning and memory

- Reinforcement learning remains experimental and is not included in this repository.
- Build a persistent mind-map memory that stores and organizes useful knowledge and interaction context; it is not implemented yet.

### Multi-robot coordination

- Develop XavierClaw as a leader that can coordinate and assign tasks to other robots or subordinate agents ("minions"). This capability is planned, not implemented.
- Continue development of the leader arm; it is in progress.
- Extend control to additional robot types.
