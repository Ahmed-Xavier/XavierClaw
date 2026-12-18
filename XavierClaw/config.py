"""
config.py — Configuration settings for the lightweight Telegram robot-arm agent.
"""

import os
from pathlib import Path

# Base directory for the XavierClaw agent package
BASE_DIR = Path(__file__).resolve().parent

# Automatically load a local .env file if present
ENV_FILE = BASE_DIR / ".env"
if ENV_FILE.exists():
    with open(ENV_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                val = v.strip().strip('"').strip("'")
                if val:
                    os.environ.setdefault(k.strip(), val)

# Telegram Bot Token
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_OWNER_CHAT_ID = os.getenv("TELEGRAM_OWNER_CHAT_ID", "").strip()

# Ollama LLM Service Configuration
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip()
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))
OLLAMA_NUM_CTX = int(os.getenv("XAVIERCLAW_NUM_CTX", "16384"))
# Thinking mode for Ollama models that support it (e.g. qwen3.5). Off by default:
# faster replies and fewer "thinking only, no tool call" empty responses.
# Set XAVIERCLAW_THINK=true in .env to turn it back on.
OLLAMA_THINK = os.getenv("XAVIERCLAW_THINK", "false").strip().lower() in ("1", "true", "yes", "on")
# Sampling temperature. Lower = fewer random mistakes in tool names/arguments.
OLLAMA_TEMPERATURE = float(os.getenv("XAVIERCLAW_TEMPERATURE", "0.3"))

# Optional NVIDIA NIM endpoint with an OpenAI-compatible chat API.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
).rstrip("/")
NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"
).strip()
NVIDIA_TIMEOUT_SECONDS = int(os.getenv("NVIDIA_TIMEOUT_SECONDS", "300"))

# Robot Arm Flask REST Server URL
# Default local 127.0.0.1:8765, or e.g. http://172.21.96.1:8765
FLASK_URL = os.getenv("FLASK_URL", "http://127.0.0.1:8765").rstrip("/")

# Flask timeout — physical actions (pick, place) can take 30-40 s of real time
# in the current simulation.  60 s avoids premature timeout failures.
FLASK_TIMEOUT_SECONDS = int(os.getenv("FLASK_TIMEOUT_SECONDS", "60"))

# stack / build_tower run several pick-and-place cycles in one call (rendered sim is real-time),
# so they need a much longer HTTP timeout than a single move.
FLASK_LONG_TIMEOUT_SECONDS = int(os.getenv("FLASK_LONG_TIMEOUT_SECONDS", "600"))

# Reachable Envelope (physical safety limits in meters)
# Coordinates outside this envelope are strictly REJECTED (never silently clamped).
REACHABLE_ENVELOPE = {
    "x": (-0.30, 0.30),      # lateral range (left/right)
    "y": (-0.35, -0.05),     # forward range (SO-100 reaches forward along negative Y)
    "z": (0.00, 0.35),       # vertical height above tabletop
}

# Gripper range (0.0 = fully open, 1.0 = fully closed)
GRIPPER_RANGE = (0.0, 1.0)

# Valid named scenarios
VALID_SCENARIOS = {"A", "B", "C"}

# Known workspace landmark targets (semantic world model)
# The agent can refer to these by name; resolve_semantic_target() expands them.
KNOWN_POSITIONS = {
    "right_pad":   {"x": 0.15,  "y": -0.18, "z": 0.012},
    "left_pad":    {"x": -0.15, "y": -0.18, "z": 0.012},
    "home_hover":  {"x": 0.0,   "y": -0.20, "z": 0.16},
    "cube":        {"x": 0.0,   "y": -0.22, "z": 0.012},
    "cube_1":      {"x": 0.0,   "y": -0.22, "z": 0.012},
    "red_cube":    {"x": 0.0,   "y": -0.22, "z": 0.012},
    "cube_2":      {"x": -0.110, "y": -0.191, "z": 0.012},
    "green_cube":  {"x": -0.110, "y": -0.191, "z": 0.012},
    "cube_3":      {"x": 0.110,  "y": -0.191, "z": 0.012},
    "yellow_cube": {"x": 0.110,  "y": -0.191, "z": 0.012},
    "sphere":      {"x": 0.190,  "y": -0.110, "z": 0.014},
    "blue_sphere": {"x": 0.190,  "y": -0.110, "z": 0.014},
}

# ---------------------------------------------------------------------------
# Agent loop limits
# ---------------------------------------------------------------------------
# MAX_AGENT_ROUNDS: emergency safety ceiling for Ollama reasoning invocations
# per user request. Allows deep observe-act-verify-correct loops without
# prematurely stopping physical tasks, while guarding against infinite loops.
MAX_AGENT_ROUNDS = int(os.getenv("MAX_AGENT_ROUNDS", "25"))

# MAX_TOOL_CALLS_PER_TURN / MAX_PHYSICAL_ACTIONS: emergency safety ceiling for
# physical motor actions (move_to, pick, place, gripper, reset_home, scenario).
# Read-only observation calls (state, camera, collisions) do NOT count against this.
MAX_TOOL_CALLS_PER_TURN = int(os.getenv("MAX_TOOL_CALLS_PER_TURN", "15"))
MAX_PHYSICAL_ACTIONS = MAX_TOOL_CALLS_PER_TURN

# Kept for backward compatibility with any code that may reference the old name.
MAX_TOOL_STEPS = MAX_AGENT_ROUNDS

# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
TOOLS_SCHEMA_PATH = BASE_DIR / "tools_schema.json"
SOUL_FILE_PATH = BASE_DIR / "SOUL.md"
LOG_FILE_PATH = BASE_DIR.parent / "data" / "turns.jsonl"
