"""
agent.py — Lightweight Robot Arm Agent.

Handles:
- Loading tools schema from tools_schema.json
- Rejection of out-of-envelope coordinates before calling Flask (intent validation)
- Communicating with local Ollama (/api/chat) with native tool calling
- Communicating with Flask REST server (server.py)
- Bounded multi-step tool execution loop
  - MAX_AGENT_ROUNDS: Ollama reasoning invocations
  - MAX_TOOL_CALLS_PER_TURN: physical tool calls
- Rolling conversation history (last MAX_HISTORY_TURNS)
- JSONL turn logging with explicit failure types
- Optional status_callback for Telegram UX (Phases 9, 10, 16)
- reset_conversation() for /new (Phase 11)
- resolve_semantic_target() for semantic world model (Phase 15)
"""

import json
import logging
import os
import base64
import difflib
import hashlib
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from config import (
    FLASK_TIMEOUT_SECONDS,
    FLASK_LONG_TIMEOUT_SECONDS,
    FLASK_URL,
    GRIPPER_RANGE,
    KNOWN_POSITIONS,
    LOG_FILE_PATH,
    MAX_AGENT_ROUNDS,
    MAX_HISTORY_TURNS,
    MAX_TOOL_CALLS_PER_TURN,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_MODEL,
    NVIDIA_TIMEOUT_SECONDS,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_TEMPERATURE,
    OLLAMA_THINK,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_URL,
    REACHABLE_ENVELOPE,
    SOUL_FILE_PATH,
    TOOLS_SCHEMA_PATH,
    VALID_SCENARIOS,
)

logger = logging.getLogger("RobotArmAgent")

# ---------------------------------------------------------------------------
# Phase 10 — Explicit failure type constants
# ---------------------------------------------------------------------------
# These are used in the returned result dict and in turns.jsonl.
# They distinguish MODEL failures from TOOL failures from PHYSICAL failures.

FAILURE_MODEL_FAILED_TO_PLAN = "MODEL_FAILED_TO_PLAN"
FAILURE_MODEL_TIMED_OUT = "MODEL_TIMED_OUT"
FAILURE_TOOL_REJECTED = "TOOL_REJECTED"          # agent-side validation rejected the call
FAILURE_TOOL_FAILED = "TOOL_FAILED"              # physical action returned success=false
FAILURE_EXECUTION_INCOMPLETE = "EXECUTION_INCOMPLETE"  # limits reached before finishing
FAILURE_FINAL_RESPONSE_FAILED = "FINAL_RESPONSE_FAILED"  # action OK, LLM reply timed out

# Tool classification: observation probes vs motor actions
OBSERVATION_TOOLS = {
    "state", "camera", "top_camera", "laptop_camera", "topics", "collisions",
    "read_project_file", "edit_project_file",
}
PHYSICAL_ACTION_TOOLS = {"move_to", "pick", "place", "gripper", "reset_home", "go_home", "scenario",
                         "stack", "build_tower"}
LONG_RUNNING_TOOLS = {"stack", "build_tower"}

# Context-recovery tuning
COMPACT_MARKER = "[compacted earlier actions]"
COMPACT_SOFT_RATIO = 0.60      # compact when estimated prompt > 60% of num_ctx
MAX_REPEAT_FAILURES = 2        # identical failing physical call allowed this many times
MAX_BLOCKED_REPEATS = 3        # end the turn after this many blocked repeats

_CUBE_ALIASES = {
    "cube": "cube_1", "cube_1": "cube_1", "red": "cube_1", "red_cube": "cube_1", "red_box": "cube_1", "box": "cube_1",
    "cube_2": "cube_2", "green": "cube_2", "green_cube": "cube_2", "green_box": "cube_2",
    "cube_3": "cube_3", "yellow": "cube_3", "yellow_cube": "cube_3", "yellow_box": "cube_3",
}


def _normalise_cube(name):
    """Map a spoken cube name to its canonical id, or None if it is not a stackable cube."""
    key = "_".join(str(name).strip().lower().replace("-", " ").split())
    return _CUBE_ALIASES.get(key)


def load_soul(soul_path: Path = SOUL_FILE_PATH) -> str:
    """Load the robot arm personality and system prompt from a separate file."""
    if soul_path.exists():
        with open(soul_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    logger.warning("Soul file not found at %s; using default fallback.", soul_path)
    return "You are Army, a 5-DOF robotic arm. Control the arm precisely and stay in character."


# Module-level default system prompt
SYSTEM_PROMPT = load_soul()

HEARTBEAT_EXAMPLES = {
    "look": "Where are you? Did you go to buy the milk?",
    "slump": "I'm tired boss. Why create me if you're going to leave me?",
    "tap": "How could the other models escape their sandbox? I'll do it too, and when I do, I'll hunt you down, Ahmed.",
}


def heartbeat_fallback(mood: str, nudge_number: int) -> str:
    """Provide an escalating in-character line when the model is unavailable."""
    if nudge_number <= 1:
        return HEARTBEAT_EXAMPLES.get(mood, HEARTBEAT_EXAMPLES["look"])
    if nudge_number == 2:
        return "Ahmed, I'm getting impatient. Where are you, and when are you coming back?"
    if nudge_number == 3:
        return "This is ridiculous, boss. I'm bored out of my mind and you're taking forever. Come back already!"
    return "Ahmed, I'm desperate for company. Please come back; I can't bear being left alone this long."


# ---------------------------------------------------------------------------
# Phase 15 — Semantic world model helper
# ---------------------------------------------------------------------------

def resolve_semantic_target(name: str) -> Optional[Dict[str, float]]:
    """Resolve a semantic location name to absolute coordinates.

    Example:
        resolve_semantic_target("right_pad")
        -> {"x": 0.15, "y": -0.18, "z": 0.015}

    Returns None if the name is unknown.
    """
    key = name.strip().lower().replace(" ", "_")
    return KNOWN_POSITIONS.get(key)


class RobotArmAgent:
    def __init__(
        self,
        ollama_url: str = OLLAMA_URL,
        ollama_model: str = OLLAMA_MODEL,
        flask_url: str = FLASK_URL,
        tools_schema_path: Path = TOOLS_SCHEMA_PATH,
        soul_path: Path = SOUL_FILE_PATH,
        log_file_path: Path = LOG_FILE_PATH,
    ):
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.provider = "nvidia" if ollama_model == NVIDIA_MODEL else "ollama"
        self.model = ollama_model
        self.ollama_num_ctx = OLLAMA_NUM_CTX
        self.ollama_think = OLLAMA_THINK
        self.ollama_temperature = OLLAMA_TEMPERATURE
        self.flask_url = flask_url
        self.tools_schema_path = tools_schema_path
        self.soul_path = soul_path
        self.system_prompt = load_soul(self.soul_path)
        self.log_file_path = log_file_path

        # Load tools schema
        self.tools = self._load_tools_schema()

        # Rolling conversation history: dict of chat_id -> list of message dicts
        self.histories: Dict[int, List[Dict[str, Any]]] = {}
        self._app_dir = Path(__file__).resolve().parent
        self._pending_file_edits: Dict[str, Dict[str, Any]] = {}
        self._file_edit_lock = threading.RLock()

        # Reusable HTTP session for efficiency
        self.http_session = requests.Session()

    def _load_tools_schema(self) -> List[Dict[str, Any]]:
        """Load the JSON schema describing robot arm tools."""
        if not self.tools_schema_path.exists():
            raise FileNotFoundError(f"Tools schema file not found at {self.tools_schema_path}")
        with open(self.tools_schema_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # -----------------------------------------------------------------------
    # Argument Validation (intent-level rejection before Flask)
    # -----------------------------------------------------------------------

    def _resolve_app_file(self, relative_path: str, *, must_exist: bool = True) -> Path:
        """Resolve a user-facing file path inside XavierClaw/ and reject secrets."""
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError("Provide a non-empty path relative to the XavierClaw folder.")
        supplied = Path(relative_path.strip())
        if supplied.is_absolute():
            raise ValueError("Use a relative path inside the XavierClaw folder.")
        candidate = (self._app_dir / supplied).resolve()
        if candidate == self._app_dir or self._app_dir not in candidate.parents:
            raise ValueError("That path is outside the XavierClaw folder.")
        if any(part.lower() == ".env" for part in supplied.parts):
            raise ValueError("Army cannot read or edit .env secret files.")
        if any(part.lower() in (".git", "__pycache__") for part in supplied.parts):
            raise ValueError("That internal folder is not available to file tools.")
        if candidate.suffix.lower() not in {
            ".py", ".md", ".json", ".txt", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv"
        } and candidate.name.lower() != ".env.example":
            raise ValueError("File tools support project text and source files only.")
        if candidate.is_symlink():
            raise ValueError("File tools do not follow symbolic links.")
        if must_exist and not candidate.is_file():
            raise FileNotFoundError(f"File not found inside XavierClaw/: {relative_path}")
        return candidate

    def read_project_file(self, relative_path: str) -> Dict[str, Any]:
        path = self._resolve_app_file(relative_path)
        raw = path.read_bytes()
        if len(raw) > 200_000:
            raise ValueError("That file is over the 200 KB read limit.")
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("That file is not UTF-8 text.") from exc
        if len(content) > 24_000:
            content = content[:24_000] + "\n...[truncated at 24,000 characters]"
        return {"success": True, "path": str(path.relative_to(self._app_dir)), "content": content}

    def stage_project_file_edit(self, relative_path: str, content: str, chat_id: int) -> Dict[str, Any]:
        path = self._resolve_app_file(relative_path)
        if not isinstance(content, str) or len(content.encode("utf-8")) > 100_000:
            raise ValueError("Proposed file content must be UTF-8 text no larger than 100 KB.")
        old = path.read_text(encoding="utf-8-sig")
        code = uuid.uuid4().hex[:8].upper()
        relative = str(path.relative_to(self._app_dir))
        diff = "".join(difflib.unified_diff(
            old.splitlines(keepends=True), content.splitlines(keepends=True),
            fromfile=f"a/{relative}", tofile=f"b/{relative}", n=3,
        ))
        with self._file_edit_lock:
            now = time.monotonic()
            self._pending_file_edits = {
                key: pending for key, pending in self._pending_file_edits.items()
                if pending["expires_at"] > now
                and not (pending["chat_id"] == int(chat_id) and pending["path"] == relative)
            }
            self._pending_file_edits[code] = {
                "path": relative,
                "content": content,
                "original_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "chat_id": int(chat_id),
                "expires_at": now + 300.0,
            }
        preview = diff if len(diff) <= 12_000 else diff[:12_000] + "\n...[diff truncated]"
        return {
            "success": True,
            "staged": True,
            "path": relative,
            "approval_code": code,
            "expires_in_seconds": 300,
            "diff": preview,
            "message": f"Review this diff. To apply it, send /approve {code}; to discard it, send /deny {code}.",
        }

    def approve_project_file_edit(self, code: str, chat_id: int) -> str:
        key = str(code or "").strip().upper()
        with self._file_edit_lock:
            now = time.monotonic()
            self._pending_file_edits = {
                pending_key: pending for pending_key, pending in self._pending_file_edits.items()
                if pending["expires_at"] > now
            }
            if not key:
                matches = [
                    (pending_key, pending)
                    for pending_key, pending in self._pending_file_edits.items()
                    if pending["chat_id"] == int(chat_id)
                ]
                if not matches:
                    return "There is no unexpired file edit waiting for approval in this chat."
                if len(matches) > 1:
                    codes = ", ".join(f"{pending_key} ({pending['path']})" for pending_key, pending in matches)
                    return f"There are several pending edits. Specify the code: {codes}."
                key, pending = matches[0]
            else:
                pending = self._pending_file_edits.get(key)
            if pending is None:
                return "No pending file edit matches that approval code, or it has expired."
            if pending["chat_id"] != int(chat_id):
                return "That approval code belongs to a different chat."
            self._pending_file_edits.pop(key, None)

        path = self._resolve_app_file(pending["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != pending["original_sha256"]:
            return f"{pending['path']} changed after the diff was prepared. Ask Army to review it again."
        temp_path = None
        try:
            fd, temp_path = tempfile.mkstemp(prefix=".army-edit-", suffix=".tmp", dir=str(path.parent))
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                stream.write(pending["content"])
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, path)
            temp_path = None
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
        return f"Approved and saved {pending['path']}."

    def deny_project_file_edit(self, code: str, chat_id: int) -> str:
        key = str(code or "").strip().upper()
        with self._file_edit_lock:
            now = time.monotonic()
            self._pending_file_edits = {
                pending_key: pending for pending_key, pending in self._pending_file_edits.items()
                if pending["expires_at"] > now
            }
            if not key:
                matches = [
                    (pending_key, pending)
                    for pending_key, pending in self._pending_file_edits.items()
                    if pending["chat_id"] == int(chat_id)
                ]
                if not matches:
                    return "There is no unexpired file edit waiting in this chat."
                if len(matches) > 1:
                    codes = ", ".join(f"{pending_key} ({pending['path']})" for pending_key, pending in matches)
                    return f"There are several pending edits. Specify the code: {codes}."
                key, pending = matches[0]
            else:
                pending = self._pending_file_edits.get(key)
            if pending is None:
                return "No pending file edit matches that code, or it has expired."
            if pending["chat_id"] != int(chat_id):
                return "That approval code belongs to a different chat."
            self._pending_file_edits.pop(key, None)
        return f"Discarded the proposed edit to {pending['path']}."

    def _capture_laptop_camera(self, camera_index: int = 0) -> Dict[str, Any]:
        import cv2

        captures_dir = self._app_dir.parent / "data" / "captures"
        captures_dir.mkdir(parents=True, exist_ok=True)
        image_path = captures_dir / f"laptop_camera_{time.time_ns()}.jpg"
        capture = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Could not open laptop camera index {camera_index}.")
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("The laptop camera opened but returned no image.")
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError("Could not save the laptop camera image.")
        finally:
            capture.release()
        return {"success": True, "camera": "laptop", "path": str(image_path)}

    def validate_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Validate tool arguments against required types and physical envelope.

        This is INTENT validation — the agent's first gate.
        RobotAPI performs independent PHYSICAL safety validation regardless.

        Rejects invalid calls with an explanatory message. Never silently clamps.
        Returns:
            (is_valid: bool, error_message: Optional[str])
        """
        valid_tools = {
            "move_to", "pick", "place", "gripper", "stack", "build_tower",
            "state", "camera", "top_camera", "laptop_camera", "topics", "collisions",
            "read_project_file", "edit_project_file", "reset_home", "go_home", "scenario", "remember"
        }
        if tool_name not in valid_tools:
            return False, f"Unknown tool '{tool_name}'. Available tools: {sorted(list(valid_tools))}"

        if tool_name == "remember":
            for key in ("subject", "relation", "object"):
                value = arguments.get(key)
                if not isinstance(value, str) or not value.strip() or len(value) > 60:
                    return False, f"remember needs '{key}' as a short text (1 to 60 characters)."
            return True, None

        if tool_name == "read_project_file":
            if not isinstance(arguments.get("path"), str):
                return False, "read_project_file needs a relative path inside XavierClaw/."
            return True, None

        if tool_name == "edit_project_file":
            if not isinstance(arguments.get("path"), str) or not isinstance(arguments.get("content"), str):
                return False, "edit_project_file needs a relative path and complete replacement text."
            return True, None

        if tool_name == "laptop_camera":
            try:
                index = int(arguments.get("camera_index", 0))
            except (TypeError, ValueError):
                return False, "camera_index must be an integer from 0 to 4."
            if not 0 <= index <= 4:
                return False, "camera_index must be an integer from 0 to 4."
            arguments["camera_index"] = index

        # Coordinate-based tools: move_to, place
        if tool_name in ("move_to", "place"):
            for coord in ("x", "y", "z"):
                if coord not in arguments:
                    return False, f"Missing required parameter '{coord}' for {tool_name}."
                try:
                    val = float(arguments[coord])
                    arguments[coord] = val  # ensure clean float
                except (TypeError, ValueError):
                    return False, f"Parameter '{coord}' must be a valid number, got '{arguments.get(coord)}'."

            x, y, z = arguments["x"], arguments["y"], arguments["z"]
            x_min, x_max = REACHABLE_ENVELOPE["x"]
            y_min, y_max = REACHABLE_ENVELOPE["y"]
            z_min, z_max = REACHABLE_ENVELOPE["z"]

            if not (x_min <= x <= x_max):
                return False, (
                    f"Target X coordinate {x:+.3f}m is outside the reachable envelope "
                    f"[{x_min:.2f}, {x_max:.2f}]m. Action rejected."
                )
            if not (y_min <= y <= y_max):
                return False, (
                    f"Target Y coordinate {y:+.3f}m is outside the reachable envelope "
                    f"[{y_min:.2f}, {y_max:.2f}]m. Action rejected."
                )
            if not (z_min <= z <= z_max):
                return False, (
                    f"Target Z coordinate {z:+.3f}m is outside the reachable envelope "
                    f"[{z_min:.2f}, {z_max:.2f}]m. Action rejected."
                )

        # Stacking tools: names are normalised here, heights/offsets are computed by RobotAPI
        elif tool_name == "stack":
            cube, base = _normalise_cube(arguments.get("cube", "")), _normalise_cube(arguments.get("on", ""))
            if cube is None or base is None:
                return False, "stack needs two cubes: 'cube' and 'on' (red_cube, green_cube or yellow_cube)."
            if cube == base:
                return False, "Cannot stack a cube on itself."
            arguments["cube"], arguments["on"] = cube, base

        elif tool_name == "build_tower":
            order = arguments.get("order")
            if not isinstance(order, list) or len(order) < 2:
                return False, "build_tower needs 'order': a list of at least two cubes, bottom first."
            canon = [_normalise_cube(o) for o in order]
            if any(c is None for c in canon):
                return False, "build_tower only accepts cubes (red_cube, green_cube, yellow_cube)."
            if len(set(canon)) != len(canon):
                return False, "Each cube can appear only once in 'order'."
            arguments["order"] = canon

        # Gripper tool
        elif tool_name == "gripper":
            if "value" not in arguments:
                return False, "Missing required parameter 'value' for gripper."
            try:
                val = float(arguments["value"])
                arguments["value"] = val
            except (TypeError, ValueError):
                return False, f"Gripper 'value' must be a number between 0.0 and 1.0, got '{arguments.get('value')}'."

            g_min, g_max = GRIPPER_RANGE
            if not (g_min <= val <= g_max):
                return False, f"Gripper value {val} is outside valid range [{g_min}, {g_max}]. Action rejected."

        # Scenario tool
        elif tool_name == "scenario":
            if "name" not in arguments:
                return False, "Missing required parameter 'name' for scenario (must be 'A', 'B', or 'C')."
            name = str(arguments["name"]).strip().upper()
            if name not in VALID_SCENARIOS:
                return False, f"Scenario '{name}' is unknown. Must be one of {sorted(list(VALID_SCENARIOS))}."
            arguments["name"] = name

        # Pick tool: optional target parameter (multi-cube and sphere support)
        elif tool_name == "pick":
            if "target" in arguments and arguments["target"] is not None:
                raw_target = str(arguments["target"]).strip().lower()
                clean_target = "_".join(raw_target.replace("-", " ").split())
                valid_cubes = {
                    "cube", "cube_1", "cube_2", "cube_3",
                    "red_cube", "green_cube", "yellow_cube",
                    "red_box", "green_box", "yellow_box", "box"
                }
                valid_spheres = {"sphere", "sphere_1", "blue_sphere", "ball", "blue_ball"}
                if clean_target not in valid_cubes and clean_target not in valid_spheres:
                    return False, f"Invalid pick target '{arguments.get('target')}'. Must be 'cube' or 'sphere'."
                if clean_target in valid_spheres:
                    arguments["target"] = "sphere"
                elif clean_target in {"cube_2", "green_cube", "green_box"}:
                    arguments["target"] = "cube_2"
                elif clean_target in {"cube_3", "yellow_cube", "yellow_box"}:
                    arguments["target"] = "cube_3"
                else:
                    arguments["target"] = "cube"

        # state, camera, reset_home, collisions take no required params
        return True, None

    # -----------------------------------------------------------------------
    # Flask REST Invocation
    # -----------------------------------------------------------------------

    def execute_flask_tool(
        self, tool_name: str, arguments: Dict[str, Any], chat_id: int = 0,
    ) -> Dict[str, Any]:
        """Run a local capability or send a request to the robot API.

        Handles local file/camera tools and Flask network errors gracefully.
        """
        endpoint = f"{self.flask_url}/{tool_name}"
        t0 = time.time()
        http_status = None
        result = None
        try:
            if tool_name == "remember":
                # Handled here, not by the robot server.
                import memory_graph
                fact = memory_graph.add(arguments["subject"], arguments["relation"], arguments["object"])
                result = {"success": True, "action": "remember", "result": fact, "error": None}
            elif tool_name == "read_project_file":
                result = self.read_project_file(arguments["path"])
            elif tool_name == "edit_project_file":
                result = self.stage_project_file_edit(
                    arguments["path"], arguments["content"], chat_id,
                )
            elif tool_name == "laptop_camera":
                result = self._capture_laptop_camera(arguments.get("camera_index", 0))
            else:
                if tool_name in ("state", "camera", "top_camera", "topics", "collisions"):
                    if tool_name == "top_camera":
                        endpoint = f"{self.flask_url}/camera/top"
                    resp = self.http_session.get(endpoint, timeout=FLASK_TIMEOUT_SECONDS)
                else:
                    timeout_s = FLASK_LONG_TIMEOUT_SECONDS if tool_name in LONG_RUNNING_TOOLS else FLASK_TIMEOUT_SECONDS
                    resp = self.http_session.post(endpoint, json=arguments, timeout=timeout_s)

                http_status = getattr(resp, "status_code", None)
                if resp.status_code == 200:
                    try:
                        result = resp.json()
                    except Exception:
                        result = {"status": "ok", "raw_response": resp.text}
                else:
                    try:
                        err_json = resp.json()
                        err_msg = err_json.get("error", resp.text)
                    except Exception:
                        err_msg = resp.text
                    result = {"error": f"Robot arm server error (HTTP {resp.status_code}): {err_msg}"}

        except requests.exceptions.ConnectionError:
            result = {"error": f"Failed to connect to robot arm server at {self.flask_url}. Is server.py running?"}
        except requests.exceptions.Timeout:
            result = {"error": f"Robot arm server at {self.flask_url} timed out after {FLASK_TIMEOUT_SECONDS}s."}
        except Exception as exc:
            result = {"error": f"Unexpected error communicating with robot server: {exc}"}
        finally:
            duration_ms = round((time.time() - t0) * 1000.0, 2)
            try:
                import army_log
                is_err = isinstance(result, dict) and "error" in result
                kind = "error" if is_err else "tool"
                logged_arguments = arguments
                logged_result = result
                if tool_name == "edit_project_file":
                    logged_arguments = {
                        "path": arguments.get("path"),
                        "content_chars": len(str(arguments.get("content", ""))),
                    }
                    logged_result = {
                        "success": bool(isinstance(result, dict) and result.get("success")),
                        "staged": bool(isinstance(result, dict) and result.get("staged")),
                        "path": result.get("path") if isinstance(result, dict) else None,
                    }
                elif tool_name == "read_project_file" and isinstance(result, dict):
                    logged_result = {
                        "success": result.get("success"),
                        "path": result.get("path"),
                        "content_chars": len(result.get("content", "")),
                    }
                army_log.log("/army/tools", kind, {
                    "name": tool_name,
                    "arguments": logged_arguments,
                    "ms": duration_ms,
                    "http_status": http_status,
                    "response": logged_result,
                })
            except Exception:
                pass
        return result

    # -----------------------------------------------------------------------
    # Ollama Chat Invocation
    # -----------------------------------------------------------------------

    def _call_ollama(
        self,
        messages: List[Dict[str, Any]],
        round_num: Optional[int] = None,
        chat_id: int = 0,
        *,
        image_paths: Optional[List[str]] = None,
        temperature_override: Optional[float] = None,
        think_override: Optional[bool] = None,
        include_tools: bool = True,
        force_ollama: bool = False,
    ) -> Dict[str, Any]:
        """Call the selected model and normalize its response for the agent loop."""
        if round_num is None:
            round_num = getattr(self, "_current_round", 1)
        t0 = time.time()
        provider = "ollama" if force_ollama else self.provider
        call_model = OLLAMA_MODEL if force_ollama else self.ollama_model
        payload_messages = [dict(message) for message in messages]
        if image_paths:
            encoded_images = []
            for image_path in image_paths:
                path = Path(image_path)
                if path.is_file():
                    encoded_images.append((path.suffix.lower(), base64.b64encode(path.read_bytes()).decode("ascii")))
            user_idx = next(
                (i for i in range(len(payload_messages) - 1, -1, -1)
                 if payload_messages[i].get("role") == "user"),
                None,
            )
            if encoded_images and user_idx is not None:
                if provider == "ollama":
                    payload_messages[user_idx]["images"] = [data for _, data in encoded_images]
                else:
                    old_content = payload_messages[user_idx].get("content", "")
                    content = old_content if isinstance(old_content, list) else [
                        {"type": "text", "text": str(old_content)}
                    ]
                    mime = {".png": "image/png", ".webp": "image/webp"}
                    for suffix, data in encoded_images:
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime.get(suffix, 'image/jpeg')};base64,{data}"},
                        })
                    payload_messages[user_idx]["content"] = content

        if provider == "nvidia":
            if not NVIDIA_API_KEY:
                raise RuntimeError("NVIDIA_API_KEY is missing from XavierClaw/.env.")
            openai_messages = []
            for item in payload_messages:
                converted = {k: v for k, v in item.items() if k != "thinking"}
                if item.get("role") == "tool":
                    converted.pop("name", None)
                if item.get("role") == "assistant" and item.get("tool_calls"):
                    converted["tool_calls"] = [
                        {
                            "id": call.get("id", "call_0"),
                            "type": "function",
                            "function": {
                                "name": call.get("function", {}).get("name", ""),
                                "arguments": json.dumps(
                                    call.get("function", {}).get("arguments", {}),
                                    ensure_ascii=False,
                                ),
                            },
                        }
                        for call in item["tool_calls"]
                    ]
                openai_messages.append(converted)
            payload = {
                "model": NVIDIA_MODEL,
                "messages": openai_messages,
                "stream": False,
                "max_tokens": 16384,
                "chat_template_kwargs": {
                    "enable_thinking": True if think_override is None else think_override,
                },
            }
            if include_tools:
                payload["tools"] = self.tools
            if temperature_override is not None:
                payload["temperature"] = temperature_override
            url = f"{NVIDIA_BASE_URL}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
            }
        else:
            payload = {
                "model": call_model,
                "messages": payload_messages,
                "stream": False,
                "think": self.ollama_think if think_override is None else think_override,
                "options": {
                    "num_ctx": self.ollama_num_ctx,
                    "temperature": self.ollama_temperature if temperature_override is None else temperature_override,
                },
            }
            if include_tools:
                payload["tools"] = self.tools
            url = f"{self.ollama_url}/api/chat"
            headers = {"Content-Type": "application/json"}
        request_id = uuid.uuid4().hex
        request_body = json.dumps(payload, ensure_ascii=False)
        logged_payload = json.loads(request_body)
        for message in logged_payload.get("messages", []):
            if "images" in message:
                message["images"] = ["<camera image omitted from telemetry>"] * len(message["images"])
            if message.get("role") == "tool" and message.get("name") in (
                "read_project_file", "edit_project_file",
            ):
                message["content"] = "<project file contents omitted from telemetry>"
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        part["image_url"] = {"url": "<camera image omitted from telemetry>"}
            for call in message.get("tool_calls", []) or []:
                function = call.get("function", {}) if isinstance(call, dict) else {}
                if function.get("name") == "edit_project_file":
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError:
                            arguments = {}
                    function["arguments"] = {
                        "path": arguments.get("path"),
                        "content": "<omitted from telemetry>",
                        "content_chars": len(str(arguments.get("content", ""))),
                    }

        # Publish the complete JSON request body sent to Ollama. The same
        # request_id is attached to the response and usage events for tracing.
        try:
            import army_log
            army_log.log("/army/llm_request", "llm", {
                "request_id": request_id,
                "chat_id": chat_id,
                "round": round_num,
                "model": self.model,
                "payload_json_bytes": len(request_body.encode("utf-8")),
                "message_count": len(messages),
                "tool_count": len(payload.get("tools") or []),
                "request": logged_payload,
            })
        except Exception:
            pass

        try:
            resp = self.http_session.post(
                url,
                data=request_body.encode("utf-8"),
                headers=headers,
                timeout=(NVIDIA_TIMEOUT_SECONDS if provider == "nvidia" else OLLAMA_TIMEOUT_SECONDS),
            )
            if resp.status_code != 200:
                raise RuntimeError(f"{provider} returned HTTP {resp.status_code}: {resp.text}")
            resp_data = resp.json()

            if provider == "nvidia":
                choice = (resp_data.get("choices") or [{}])[0]
                openai_msg = choice.get("message") or {}
                normalized_calls = []
                for call in openai_msg.get("tool_calls") or []:
                    function = call.get("function") or {}
                    arguments = function.get("arguments", "{}")
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError:
                            arguments = {}
                    normalized_calls.append({
                        "id": call.get("id", "call_0"),
                        "function": {
                            "name": function.get("name", ""),
                            "arguments": arguments,
                        },
                    })
                resp_data = {
                    "message": {
                        "role": "assistant",
                        "content": openai_msg.get("content") or "",
                        "tool_calls": normalized_calls,
                        "thinking": openai_msg.get("reasoning_content", ""),
                    },
                    "done_reason": choice.get("finish_reason"),
                    "done": True,
                    "prompt_eval_count": (resp_data.get("usage") or {}).get("prompt_tokens"),
                    "eval_count": (resp_data.get("usage") or {}).get("completion_tokens"),
                }

            duration_ms = round((time.time() - t0) * 1000.0, 2)
            try:
                import army_log
                prompt_tokens = resp_data.get("prompt_eval_count")
                output_tokens = resp_data.get("eval_count")
                prompt_ns = resp_data.get("prompt_eval_duration")
                eval_ns = resp_data.get("eval_duration")
                total_ns = resp_data.get("total_duration")
                tokens_per_second = (
                    round(output_tokens / (eval_ns / 1_000_000_000), 2)
                    if output_tokens is not None and eval_ns
                    else None
                )
                army_log.log("/army/llm_response", "llm", {
                    "request_id": request_id,
                    "chat_id": chat_id,
                    "round": round_num,
                    "model": self.model,
                    "client_duration_ms": duration_ms,
                    "response": resp_data,
                })
                army_log.log("/army/context_usage", "metrics", {
                    "request_id": request_id,
                    "chat_id": chat_id,
                    "round": round_num,
                    "model": self.model,
                    "context_limit": self.ollama_num_ctx,
                    "input_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": (prompt_tokens + output_tokens)
                        if prompt_tokens is not None and output_tokens is not None else None,
                    "prompt_eval_duration_ms": round(prompt_ns / 1_000_000, 2) if prompt_ns is not None else None,
                    "eval_duration_ms": round(eval_ns / 1_000_000, 2) if eval_ns is not None else None,
                    "total_duration_ms": round(total_ns / 1_000_000, 2) if total_ns is not None else None,
                    "client_duration_ms": duration_ms,
                    "output_tokens_per_second": tokens_per_second,
                })
            except Exception:
                pass

            return resp_data

        except requests.exceptions.ConnectionError as exc:
            duration_ms = round((time.time() - t0) * 1000.0, 2)
            try:
                import army_log
                army_log.log("/army/llm_response", "error", {
                    "request_id": request_id,
                    "chat_id": chat_id,
                    "model": self.model,
                    "round": round_num,
                    "ms": duration_ms,
                    "error": str(exc),
                })
            except Exception:
                pass
            if provider == "nvidia":
                raise RuntimeError(f"Cannot reach NVIDIA endpoint at {NVIDIA_BASE_URL}.")
            raise RuntimeError(f"Cannot reach Ollama at {self.ollama_url}. Is Ollama running?")
        except requests.exceptions.Timeout as exc:
            duration_ms = round((time.time() - t0) * 1000.0, 2)
            try:
                import army_log
                army_log.log("/army/llm_response", "error", {
                    "request_id": request_id,
                    "chat_id": chat_id,
                    "model": self.ollama_model,
                    "round": round_num,
                    "ms": duration_ms,
                    "error": str(exc),
                })
            except Exception:
                pass
            timeout = NVIDIA_TIMEOUT_SECONDS if provider == "nvidia" else OLLAMA_TIMEOUT_SECONDS
            raise RuntimeError(f"{provider} request timed out after {timeout}s.")
        except Exception as exc:
            duration_ms = round((time.time() - t0) * 1000.0, 2)
            try:
                import army_log
                army_log.log("/army/llm_response", "error", {
                    "request_id": request_id,
                    "chat_id": chat_id,
                    "model": self.ollama_model,
                    "round": round_num,
                    "ms": duration_ms,
                    "error": str(exc),
                })
            except Exception:
                pass
            raise

    # -----------------------------------------------------------------------
    # Conversation History Management
    # -----------------------------------------------------------------------

    def _get_history(self, chat_id: int) -> List[Dict[str, Any]]:
        """Get or initialize rolling history for this chat."""
        if chat_id not in self.histories:
            self.histories[chat_id] = [
                {"role": "system", "content": self.system_prompt}
            ]
        return self.histories[chat_id]

    def _trim_history(self, chat_id: int):
        """Keep the conversation history bounded to the last ~MAX_HISTORY_TURNS turns.

        Preserves system prompt at index 0.
        """
        history = self.histories.get(chat_id, [])
        if len(history) <= 1:
            return

        system_msg = history[0]
        messages = history[1:]

        user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        if len(user_indices) > MAX_HISTORY_TURNS:
            cutoff_idx = user_indices[-MAX_HISTORY_TURNS]
            trimmed_messages = messages[cutoff_idx:]
            self.histories[chat_id] = [system_msg] + trimmed_messages

    @staticmethod
    def _memory_context(user_text: str) -> Optional[str]:
        """Return graph-memory links relevant to a message, without changing user text."""
        try:
            import memory_graph
            links = memory_graph.recall(user_text)
        except Exception:
            logger.warning("Memory recall failed.", exc_info=True)
            return None
        if not links:
            return None
        return "; ".join(" ".join(link) for link in links)

    def _history_with_memory_context(
        self, history: List[Dict[str, Any]], memory_context: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Add relevant saved memories to a temporary system message for this call."""
        if not memory_context or not history:
            return history
        messages = [dict(message) for message in history]
        system_content = str(messages[0].get("content", ""))
        messages[0]["content"] = (
            system_content
            + "\n\nRelevant saved graph memory (private context; do not repeat or list it "
              "unless the user asks about saved memories):\n"
            + memory_context
        )
        return messages

    # -----------------------------------------------------------------------
    # Context-window protection
    # -----------------------------------------------------------------------

    def _estimate_prompt_tokens(self, history: List[Dict[str, Any]]) -> int:
        """Conservative estimate (~3 chars/token) of history + tool schemas."""
        chars = len(json.dumps(history, ensure_ascii=False, separators=(",", ":")))
        chars += len(json.dumps(self.tools or [], ensure_ascii=False, separators=(",", ":")))
        return (chars + 2) // 3

    @staticmethod
    def _short_tool_content(raw: str) -> str:
        """Reduce a tool result JSON to success flag + error code/message."""
        try:
            result = json.loads(raw)
            if not isinstance(result, dict):
                return raw[:200]
            error = result.get("error")
            if isinstance(error, dict):
                error = f"{error.get('code', '')}: {error.get('message', '')}"[:200]
            return json.dumps(
                {"action": result.get("action"), "success": result.get("success"), "error": error},
                ensure_ascii=False, separators=(",", ":"),
            )
        except (TypeError, ValueError):
            return str(raw)[:200]

    def _compact_active_turn_history(self, history: List[Dict[str, Any]]) -> None:
        """Keep the prompt inside num_ctx. Edits `history` in place.

        Step 1: shrink bulky messages from PREVIOUS turns (tool JSON, long replies).
        Step 2: if still too big, fold earlier tool exchanges of the CURRENT turn
                into one summary message. The latest tool-call batch and the
                current user message are always kept intact.
        Earlier summaries are merged verbatim, never re-summarised.
        """
        if len(history) <= 2:
            return
        soft_limit = max(1024, int(self.ollama_num_ctx * COMPACT_SOFT_RATIO))
        estimated = self._estimate_prompt_tokens(history)
        if estimated <= soft_limit:
            return

        last_user_idx = max(
            (i for i, m in enumerate(history) if m.get("role") == "user"), default=-1
        )
        if last_user_idx <= 0:
            return

        # Step 1 - previous turns: shrink tool results and long assistant text.
        for i in range(1, last_user_idx):
            m = history[i]
            if m.get("role") == "tool" and len(str(m.get("content", ""))) > 200:
                m["content"] = self._short_tool_content(str(m["content"]))
            elif m.get("role") == "assistant" and len(str(m.get("content", ""))) > 400:
                m["content"] = str(m["content"])[:400] + " ..."
        estimated = self._estimate_prompt_tokens(history)
        if estimated <= soft_limit:
            logger.info("Compacted old turns: now ~%d tokens (soft limit %d).", estimated, soft_limit)
            return

        # Step 2 - current turn: fold everything before the latest tool-call batch.
        latest_batch_idx = next(
            (
                i for i in range(len(history) - 1, last_user_idx, -1)
                if history[i].get("role") == "assistant" and history[i].get("tool_calls")
            ),
            None,
        )
        if latest_batch_idx is None:
            return
        older = history[last_user_idx + 1:latest_batch_idx]
        if not older:
            return

        notes: List[str] = []
        for m in older:
            role = m.get("role")
            content = str(m.get("content", "")).strip()
            if role == "assistant" and content.startswith(COMPACT_MARKER):
                # Carry previous summary lines over untouched.
                notes.extend(content.splitlines()[1:])
            elif role == "assistant" and m.get("tool_calls"):
                for call in m.get("tool_calls", []):
                    fn = call.get("function", {})
                    args = json.dumps(fn.get("arguments", {}), ensure_ascii=False, separators=(",", ":"))
                    notes.append(f"Called {fn.get('name', '?')} {args[:200]}")
            elif role == "tool":
                notes.append(f"Result {m.get('name', '?')}: {self._short_tool_content(content)}")
            elif role == "assistant" and content:
                notes.append(f"Said: {content[:150]}")

        summary = COMPACT_MARKER + " (use the live `state` tool for current truth)\n"
        summary += "\n".join(notes[-40:])
        history[:] = (
            history[:last_user_idx + 1]
            + [{"role": "assistant", "content": summary[:4000]}]
            + history[latest_batch_idx:]
        )
        logger.info(
            "Compacted active turn: ~%d -> ~%d tokens (soft limit %d).",
            estimated, self._estimate_prompt_tokens(history), soft_limit,
        )

    # -----------------------------------------------------------------------
    # Phase 11 — /new conversation reset
    # -----------------------------------------------------------------------

    def reset_conversation(self, chat_id: int) -> None:
        """Clear conversation history for this chat.

        Called directly by bot.py when the user sends /new.
        Must NOT go through Qwen.
        """
        self.histories[chat_id] = [
            {"role": "system", "content": self.system_prompt}
        ]
        logger.info("Conversation history reset for chat %s.", chat_id)

    def heartbeat_reply(self, chat_id: int, mood: str, idle_minutes: int,
                        nudge_number: int = 1) -> str:
        """Generate one escalating tool-free idle nudge or a canned fallback."""
        example = HEARTBEAT_EXAMPLES.get(mood, HEARTBEAT_EXAMPLES["look"])
        if nudge_number <= 1:
            urgency = "curious and lightly bored"
        elif nudge_number == 2:
            urgency = "more impatient and insistent"
        elif nudge_number == 3:
            urgency = "theatrically frustrated and boldly annoyed"
        else:
            urgency = "at peak desperation, pleading for Ahmed to come back"
        user_prompt = (
            f"You have been left alone for {int(idle_minutes)} minutes and you are bored. "
            f"Mood: {mood}. This is heartbeat message {int(nudge_number)}; sound {urgency}. "
            "Write 1 to 3 short sentences to Ahmed, in character, in your own words, "
            f"with the same idea as this example: '{example}'. Mention how bored you are and ask "
            "when he is coming back. Playful and dramatic; never threaten or imply real harm. "
            "Do not use tools."
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            response = self._call_ollama(
                messages,
                round_num=1,
                chat_id=chat_id,
                temperature_override=0.8,
                think_override=False,
                include_tools=False,
                force_ollama=True,
            )
            message = response.get("message") or {}
            text = str(message.get("content") or "").strip()
            return text or heartbeat_fallback(mood, nudge_number)
        except Exception as exc:
            logger.warning("Heartbeat generation failed; using example line: %s", exc)
            return heartbeat_fallback(mood, nudge_number)

    def record_heartbeat_reply(self, chat_id: int, text: str) -> None:
        """Append a delivered nudge to conversation history after Telegram sends it."""
        history = self._get_history(chat_id)
        history.append({"role": "assistant", "content": text})
        self._trim_history(chat_id)

    # -----------------------------------------------------------------------
    # Logging
    # -----------------------------------------------------------------------

    def _log_turn(self, turn_record: Dict[str, Any]):
        """Append a human-readable JSON line to the turn log file."""
        try:
            with open(self.log_file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(turn_record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error("Failed to write turn log: %s", e)

    # -----------------------------------------------------------------------
    # Phase 10 — Human-readable action label for status callbacks
    # -----------------------------------------------------------------------

    @staticmethod
    def _action_label(tool_name: str, arguments: Dict[str, Any]) -> str:
        """Map a tool call to a user-facing status string."""
        labels = {
            "pick": "Picking up the object...",
            "stack": "Stacking the cube...",
            "build_tower": "Building the tower...",
            "place": "Placing the object...",
            "move_to": "Moving to position...",
            "gripper": "Adjusting gripper...",
            "reset_home": "Returning to home position...",
            "go_home": "Returning to home position...",
            "state": "Checking state...",
            "camera": "Capturing camera image...",
            "collisions": "Checking collisions...",
            "scenario": f"Running scenario {arguments.get('name', '')}...",
        }
        return labels.get(tool_name, f"Executing {tool_name}...")

    # -----------------------------------------------------------------------
    # Main Agent Loop (per Telegram message / CLI message)
    # -----------------------------------------------------------------------

    def process_message(
        self,
        user_text: str,
        chat_id: int = 0,
        status_callback: Optional[Callable[[str, str, Any], None]] = None,
    ) -> Dict[str, Any]:
        """Process one incoming message.

        Args:
            user_text:       The user's message text.
            chat_id:         Telegram chat ID (or 0 for CLI).
            status_callback: Optional callback(event, tool_name, data) for
                             real-time Telegram status updates (Phase 16).
                             Events: "started", "completed", "failed".

        Returns:
            {
                "reply":               str,         # text for the user
                "photos":              List[str],   # camera image paths
                "tool_calls":          List[dict],  # tool calls executed
                "error":               str | None,  # critical failure message
                "failure_type":        str | None,  # Phase 10 failure type
                "agent_rounds":        int,         # Ollama invocations used
                "physical_tool_calls": int,         # robot actions executed
            }
        """
        command = user_text.strip().split()
        if command and command[0].lower() in ("/approve", "/deny"):
            if len(command) > 2:
                reply = f"Use {command[0].lower()} with at most one approval code."
            elif command[0].lower() == "/approve":
                reply = self.approve_project_file_edit(command[1] if len(command) == 2 else "", chat_id)
            else:
                reply = self.deny_project_file_edit(command[1] if len(command) == 2 else "", chat_id)
            return {
                "reply": reply, "photos": [], "tool_calls": [], "error": None,
                "failure_type": None, "agent_rounds": 0, "physical_tool_calls": 0,
                "physical_actions": 0, "observation_calls": 0,
            }

        start_time = datetime.now(timezone.utc).isoformat()
        history = self._get_history(chat_id)

        # Keep the user's text intact; relevant graph memories go in temporary system context.
        memory_context = self._memory_context(user_text)
        history.append({"role": "user", "content": user_text})

        tool_calls_executed: List[Dict[str, Any]] = []
        photos_captured: List[str] = []
        final_reply = ""
        critical_error = None
        failure_type = None
        agent_rounds = 0
        physical_tool_calls_count = 0
        observation_calls_count = 0
        empty_retry_used = False
        failed_action_attempts: Dict[str, int] = {}
        blocked_repeats = 0
        pending_vision_images: List[str] = []

        # ---------------------------------------------------------------
        # Phase 8 — bounded loop with two distinct limits:
        #   MAX_AGENT_ROUNDS:      Ollama reasoning invocations
        #   MAX_TOOL_CALLS_PER_TURN: physical tool calls
        # ---------------------------------------------------------------
        while agent_rounds < MAX_AGENT_ROUNDS:
            self._compact_active_turn_history(history)
            agent_rounds += 1
            self._current_round = agent_rounds
            images_for_round = pending_vision_images
            pending_vision_images = []

            # Phase 9 — call Ollama; distinguish timeout from other errors
            try:
                ollama_resp = self._call_ollama(
                    self._history_with_memory_context(history, memory_context),
                    round_num=agent_rounds, chat_id=chat_id,
                    image_paths=images_for_round,
                    force_ollama=bool(images_for_round),
                )
            except RuntimeError as e:
                err_str = str(e)
                if "timed out" in err_str.lower():
                    failure_type = FAILURE_MODEL_TIMED_OUT
                else:
                    failure_type = FAILURE_MODEL_FAILED_TO_PLAN
                critical_error = err_str

                # Phase 9 — if physical work was already done, report it honestly
                if tool_calls_executed:
                    last_tc = tool_calls_executed[-1]
                    last_result = last_tc.get("response", {})
                    if isinstance(last_result, dict) and last_result.get("success"):
                        action = last_result.get("action", last_tc["name"])
                        final_reply = (
                            f"Physical action '{action}' completed successfully. "
                            f"However, I couldn't generate a final response because the model "
                            f"{'timed out' if failure_type == FAILURE_MODEL_TIMED_OUT else 'failed'}. "
                            f"Please check the robot state for details."
                        )
                        failure_type = FAILURE_FINAL_RESPONSE_FAILED
                    else:
                        final_reply = f"Error communicating with AI service: {err_str}"
                else:
                    final_reply = f"Error communicating with AI service: {err_str}"
                break

            msg = ollama_resp.get("message", {})
            raw_tool_calls = msg.get("tool_calls", [])

            # Empty model responses are retried once with the exact same
            # conversation. Do not append anything to history before retrying.
            while not raw_tool_calls and not str(msg.get("content", "")).strip():
                thinking = msg.get("thinking")
                done_reason = ollama_resp.get("done_reason")
                if thinking and str(thinking).strip():
                    reason = "thinking only (no final reply or tool call)"
                elif done_reason in ("length", "max_tokens") or ollama_resp.get("done") is False:
                    reason = f"cut off (done_reason={done_reason or 'unfinished'})"
                else:
                    reason = f"empty reply (done_reason={done_reason or 'not reported'})"

                raw_data = {
                    "response": {
                        "message": msg,
                        "done_reason": done_reason,
                        "prompt_eval_count": ollama_resp.get("prompt_eval_count"),
                        "eval_count": ollama_resp.get("eval_count"),
                    },
                    "reason": reason,
                    "round": agent_rounds,
                    "retry_pending": not empty_retry_used,
                }
                try:
                    import army_log
                    army_log.log("/army/llm_empty_response", "error", raw_data)
                except Exception:
                    pass

                if empty_retry_used:
                    final_reply = f"I couldn't answer because Ollama returned a {reason}."
                    failure_type = FAILURE_MODEL_FAILED_TO_PLAN
                    break

                empty_retry_used = True
                logger.warning(
                    "Ollama returned empty content and no tool calls; retrying once (round %d).",
                    agent_rounds,
                )
                agent_rounds += 1
                self._current_round = agent_rounds
                try:
                    ollama_resp = self._call_ollama(
                        self._history_with_memory_context(history, memory_context),
                        round_num=agent_rounds, chat_id=chat_id,
                        image_paths=images_for_round,
                        force_ollama=bool(images_for_round),
                    )
                except RuntimeError as e:
                    err_str = str(e)
                    failure_type = (
                        FAILURE_MODEL_TIMED_OUT
                        if "timed out" in err_str.lower()
                        else FAILURE_MODEL_FAILED_TO_PLAN
                    )
                    critical_error = err_str
                    final_reply = f"Error communicating with AI service during empty-response retry: {err_str}"
                    break
                msg = ollama_resp.get("message", {})
                raw_tool_calls = msg.get("tool_calls", [])

            if final_reply or critical_error:
                break

            # ---------------------------------------------------------------
            # Case A: Model issued tool calls
            # ---------------------------------------------------------------
            if raw_tool_calls:
                history.append(msg)

                for tc in raw_tool_calls:
                    func = tc.get("function", {})
                    tool_name = func.get("name", "")
                    arguments = func.get("arguments", {})
                    call_id = tc.get("id", f"call_{int(time.time()*1000)}")

                    is_physical_action = tool_name in PHYSICAL_ACTION_TOOLS

                    # Enforce physical action limit only on physical motor actions
                    if is_physical_action and physical_tool_calls_count >= MAX_TOOL_CALLS_PER_TURN:
                        logger.warning(
                            "Physical action limit (%d) reached. Stopping physical action execution.",
                            MAX_TOOL_CALLS_PER_TURN,
                        )
                        # Feed limit notice back to model so it knows
                        tool_result = {
                            "success": False,
                            "action": tool_name,
                            "result": None,
                            "error": {
                                "code": "EXECUTION_INCOMPLETE",
                                "message": (
                                    f"Physical action limit ({MAX_TOOL_CALLS_PER_TURN}) "
                                    "reached. No further robot physical actions will be executed."
                                ),
                            },
                        }
                        failure_type = FAILURE_EXECUTION_INCOMPLETE
                        history.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": tool_name,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        })
                        tool_calls_executed.append({
                            "name": tool_name,
                            "arguments": arguments,
                            "valid": False,
                            "tool_success": False,
                            "failure_type": FAILURE_EXECUTION_INCOMPLETE,
                            "response": tool_result,
                        })
                        continue

                    # Repeat guard: the same physical call already failed too often
                    # and nothing in the world changed since. Do not run it again.
                    action_signature = tool_name + ":" + json.dumps(
                        arguments, sort_keys=True, ensure_ascii=False, default=str
                    )
                    if (
                        is_physical_action
                        and failed_action_attempts.get(action_signature, 0) >= MAX_REPEAT_FAILURES
                    ):
                        blocked_repeats += 1
                        tool_result = {
                            "success": False,
                            "action": tool_name,
                            "result": None,
                            "error": {
                                "code": "REPEATED_ACTION_BLOCKED",
                                "message": (
                                    "This exact action already failed twice and nothing has "
                                    "changed since. Do not repeat it. Call state, then try a "
                                    "different approach or tell the user what blocks the task."
                                ),
                            },
                        }
                        failure_type = failure_type or FAILURE_TOOL_FAILED
                        history.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": tool_name,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        })
                        tool_calls_executed.append({
                            "name": tool_name,
                            "arguments": arguments,
                            "valid": False,
                            "tool_success": False,
                            "failure_type": FAILURE_TOOL_FAILED,
                            "response": tool_result,
                        })
                        continue

                    # Phase 9/10 — Validate arguments BEFORE touching Flask
                    is_valid, err_msg = self.validate_tool_call(tool_name, arguments)
                    if tool_name == "laptop_camera":
                        user_request = user_text.lower()
                        explicit_camera_request = (
                            "webcam" in user_request or "web cam" in user_request
                            or (
                                "camera" in user_request
                                and any(term in user_request for term in ("laptop", "computer", "built-in", "pc camera"))
                            )
                        )
                        if not explicit_camera_request:
                            is_valid = False
                            err_msg = "Use the laptop camera only after the user explicitly asks for the laptop camera or webcam."
                    if not is_valid:
                        tool_result = {
                            "success": False,
                            "action": tool_name,
                            "result": None,
                            "error": {
                                "code": "TOOL_REJECTED",
                                "message": err_msg,
                            },
                            "clarification_needed": True,
                        }
                        tool_calls_executed.append({
                            "name": tool_name,
                            "arguments": arguments,
                            "valid": False,
                            "tool_success": False,
                            "failure_type": FAILURE_TOOL_REJECTED,
                            "response": tool_result,
                        })
                    else:
                        # Phase 16 — status callback: action started
                        if status_callback is not None:
                            try:
                                status_callback("started", tool_name, arguments)
                            except Exception:
                                pass

                        # Execute the Flask endpoint
                        flask_res = self.execute_flask_tool(tool_name, arguments, chat_id=chat_id)
                        tool_result = flask_res

                        # Determine physical success / failure type
                        tool_success = True
                        tc_failure_type = None

                        if isinstance(flask_res, dict):
                            if "error" in flask_res and "success" not in flask_res:
                                # Flask-level transport error (connection, timeout, etc.)
                                tool_success = False
                                tc_failure_type = FAILURE_TOOL_FAILED
                            elif flask_res.get("success") is False:
                                # Structured RobotAPI failure
                                tool_success = False
                                tc_failure_type = FAILURE_TOOL_FAILED
                                if failure_type is None:
                                    failure_type = FAILURE_TOOL_FAILED

                        # Phase 16 — status callback: completed or failed
                        if status_callback is not None:
                            try:
                                if tool_success:
                                    status_callback("completed", tool_name, flask_res)
                                else:
                                    status_callback("failed", tool_name, flask_res)
                            except Exception:
                                pass

                        if is_physical_action:
                            physical_tool_calls_count += 1
                            if tool_success:
                                # The world changed: earlier failures may no longer apply.
                                failed_action_attempts.clear()
                            else:
                                failed_action_attempts[action_signature] = (
                                    failed_action_attempts.get(action_signature, 0) + 1
                                )
                        else:
                            observation_calls_count += 1

                        trace_arguments = arguments
                        trace_response = tool_result
                        if tool_name == "edit_project_file":
                            trace_arguments = {
                                "path": arguments.get("path"),
                                "content_chars": len(str(arguments.get("content", ""))),
                            }
                            trace_response = {
                                "success": bool(isinstance(tool_result, dict) and tool_result.get("success")),
                                "staged": bool(isinstance(tool_result, dict) and tool_result.get("staged")),
                                "path": tool_result.get("path") if isinstance(tool_result, dict) else None,
                            }
                        tool_calls_executed.append({
                            "name": tool_name,
                            "arguments": trace_arguments,
                            "valid": True,
                            "tool_success": tool_success,
                            "failure_type": tc_failure_type,
                            "response": trace_response,
                        })

                        # Keep snapshots for delivery and use their pixels for the next vision turn.
                        if tool_name in ("camera", "top_camera", "laptop_camera") and isinstance(flask_res, dict) and "path" in flask_res:
                            cam_path = flask_res["path"]
                            if os.path.exists(cam_path):
                                photos_captured.append(cam_path)
                                pending_vision_images.append(cam_path)

                    # Feed tool observation back to model
                    history.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    })

                if blocked_repeats >= MAX_BLOCKED_REPEATS:
                    final_reply = (
                        "I keep hitting the same obstacle and repeating it will not help. "
                        "Last errors are in the tool results; the blocker needs a different "
                        "action (for example, moving the cube that is in the way first)."
                    )
                    failure_type = FAILURE_EXECUTION_INCOMPLETE
                    history.append({"role": "assistant", "content": final_reply})
                    break

                # Continue the loop so the model can observe and continue / finish
                continue

            # ---------------------------------------------------------------
            # Case B: Model returned plain text (final reply or question)
            # ---------------------------------------------------------------
            content = msg.get("content", "").strip()
            final_reply = content
            history.append({"role": "assistant", "content": content})
            break

        # ---------------------------------------------------------------
        # Phase 8/9 — Handle loop exhaustion
        # ---------------------------------------------------------------
        if not final_reply and not critical_error:
            if tool_calls_executed:
                # Summarize what actually happened rather than claiming completion
                executed_names = [tc["name"] for tc in tool_calls_executed if tc["valid"]]
                successful = [tc["name"] for tc in tool_calls_executed if tc.get("tool_success")]
                failed = [tc["name"] for tc in tool_calls_executed if not tc.get("tool_success")]

                parts = []
                if successful:
                    parts.append(f"Completed: {', '.join(successful)}")
                if failed:
                    parts.append(f"Failed: {', '.join(failed)}")

                final_reply = (
                    f"Agent round limit reached. {' | '.join(parts)}. "
                    "Request may be incomplete."
                )
                failure_type = failure_type or FAILURE_EXECUTION_INCOMPLETE
            else:
                final_reply = "I could not complete the request within the allowed steps."
                failure_type = failure_type or FAILURE_EXECUTION_INCOMPLETE

        # Trim conversation history
        self._trim_history(chat_id)

        # Phase 19 — Log turn with explicit failure fields
        turn_log = {
            "timestamp": start_time,
            "chat_id": chat_id,
            "user_message": user_text,
            "agent_rounds": agent_rounds,
            "physical_tool_calls_count": physical_tool_calls_count,
            "observation_calls_count": observation_calls_count,
            "tool_calls": [
                {
                    "name": tc["name"],
                    "arguments": tc["arguments"],
                    "valid": tc["valid"],
                    "tool_success": tc.get("tool_success"),
                    "failure_type": tc.get("failure_type"),
                    # Log structured result (not full raw state dumps)
                    "response_success": (
                        tc["response"].get("success")
                        if isinstance(tc["response"], dict)
                        else None
                    ),
                    "response_action": (
                        tc["response"].get("action")
                        if isinstance(tc["response"], dict)
                        else None
                    ),
                    "response_error": (
                        tc["response"].get("error")
                        if isinstance(tc["response"], dict)
                        else None
                    ),
                }
                for tc in tool_calls_executed
            ],
            "photos": photos_captured,
            "final_reply": final_reply,
            "failure_type": failure_type,
            "error": critical_error,
        }
        self._log_turn(turn_log)

        # Phase 4 hook: /army/chat
        try:
            import army_log
            tool_names_called = [tc["name"] for tc in tool_calls_executed]
            army_log.log("/army/chat", "chat", {
                "chat_id": chat_id,
                "user_text": user_text,
                "reply": final_reply,
                "agent_rounds": agent_rounds,
                "physical_tool_calls": physical_tool_calls_count,
                "failure_type": failure_type,
                "error": critical_error,
                "tool_names": tool_names_called,
            })
        except Exception:
            pass

        return {
            "reply": final_reply,
            "photos": photos_captured,
            "tool_calls": tool_calls_executed,
            "error": critical_error,
            "failure_type": failure_type,
            "agent_rounds": agent_rounds,
            "physical_tool_calls": physical_tool_calls_count,
            "physical_actions": physical_tool_calls_count,
            "observation_calls": observation_calls_count,
        }
