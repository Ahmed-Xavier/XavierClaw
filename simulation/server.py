"""
server.py — Flask REST server for the MuJoCo SO-ARM100 simulation.

Exposes a thin HTTP API over a single global RobotAPI instance so that
external clients (LLM agents, scripts, etc.) can drive the arm without
knowing anything about MuJoCo.

Endpoints
---------
POST /move_to      {"x": float, "y": float, "z": float}
POST /pick         {}
POST /place        {"x": float, "y": float, "z": float}
POST /gripper      {"value": float}
GET  /state        -> concise semantic state (for agents / LLM)
GET  /state/full   -> full MuJoCo debug telemetry
GET  /camera       -> {"path": "<absolute path to saved PNG>"}
POST /reset_home   {}
GET  /collisions   -> current contact pairs
POST /scenario     {"name": "A" | "B" | "C"}

All physical action endpoints return the structured RobotAPI result:
    {"success": bool, "action": str, "result": {...}, "error": {...}|null}

Errors return {"error": "<message>"} with HTTP 400 on unexpected exceptions.

Run
---
    python simulation/server.py

The server binds to 0.0.0.0:8765.  debug=False and use_reloader=False are
required: the Werkzeug reloader would fork a second process and instantiate a
second RobotAPI / MuJoCo viewer, which breaks the simulation.
"""

import json
import os
import tempfile
import time

import cv2
from flask import Flask, jsonify, request
import numpy as np
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_APP_DIR = _ROOT / "XavierClaw"
for _path in (_ROOT, _APP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from robot_api import RobotAPI

# ---------------------------------------------------------------------------
# Global robot instance — created exactly once at startup, never per-request.
# ---------------------------------------------------------------------------
_viewer_mode = os.environ.get("XAVIERCLAW_VIEWER", "mujoco").lower()
robot = RobotAPI(
    render=(_viewer_mode != "none"),
    viewer=("both" if _viewer_mode == "foxglove" else _viewer_mode),
)
if _viewer_mode == "foxglove":
    try:
        import foxglove_bridge
        foxglove_bridge.start(robot.model)
        # Immediately publish initial sync & camera snapshot to advertise topics
        foxglove_bridge.on_sync(robot, force=True)
        try:
            # Warm up wrist camera topic
            wrist_img = robot.capture_image("wrist_camera")
            ok_w, buf_w = cv2.imencode(".png", cv2.cvtColor(wrist_img, cv2.COLOR_RGB2BGR))
            if ok_w:
                foxglove_bridge.publish_camera_image("/camera/wrist/compressed", bytes(buf_w), "png", "wrist_camera")
        except Exception:
            pass
    except Exception as exc:
        print(f"[server] Failed to start foxglove_bridge: {exc}")

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Request telemetry hooks for Foxglove
# ---------------------------------------------------------------------------

@app.before_request
def _foxglove_before_request():
    request._req_start_time = time.time()
    try:
        request._req_json_body = request.get_json(force=True, silent=True)
    except Exception:
        request._req_json_body = None


@app.after_request
def _foxglove_after_request(response):
    try:
        mode = os.environ.get("XAVIERCLAW_VIEWER", "mujoco").lower()
        if mode == "foxglove":
            import foxglove_bridge
            duration_ms = round((time.time() - getattr(request, "_req_start_time", time.time())) * 1000.0, 2)
            resp_json = None
            if response.is_json:
                try:
                    resp_json = response.get_json()
                except Exception:
                    resp_json = None
            req_data = {
                "method": request.method,
                "path": request.path,
                "status": response.status_code,
                "duration_ms": duration_ms,
                "request_json": getattr(request, "_req_json_body", None),
                "response_json": resp_json,
            }
            foxglove_bridge.publish_json("/army/api_calls", "http", req_data, source="server")
    except Exception:
        pass
    return response


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _ok(result):
    """Return a JSON response from a dict result."""
    return jsonify(result)


def _err(exc, status=400):
    """Return a JSON error response."""
    return jsonify({"error": str(exc)}), status


# ---------------------------------------------------------------------------
# Physical-action endpoints — return the structured RobotAPI result contract
# ---------------------------------------------------------------------------

@app.route("/move_to", methods=["POST"])
def move_to():
    """Move end-effector to an absolute [x, y, z] position.

    RobotAPI validates the target independently; safety cannot be bypassed.
    Returns structured result: {"success", "action", "result", "error"}.
    """
    try:
        body = request.get_json(force=True) or {}
        x = float(body["x"])
        y = float(body["y"])
        z = float(body["z"])
        result = robot.move_to(x, y, z)
        return _ok(result)
    except (KeyError, TypeError, ValueError) as e:
        return _err(f"Invalid request body: {e}")
    except Exception as e:
        return _err(e)


@app.route("/pick", methods=["POST"])
def pick():
    """Pick up the target object (default: cube) using the side-approach strategy.

    Body (optional): {"target": "cube" | "sphere"}
    Returns structured result with grasp_verification block.
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
        target = body.get("target", "cube") if isinstance(body, dict) else "cube"
        result = robot.pick(target=target)
        return _ok(result)
    except Exception as e:
        return _err(e)


@app.route("/place", methods=["POST"])
def place():
    """Place the held object at an absolute [x, y, z] position.

    Returns NOT_HOLDING if robot is not currently holding the cube.
    """
    try:
        body = request.get_json(force=True) or {}
        x = float(body["x"])
        y = float(body["y"])
        z = float(body["z"])
        result = robot.place(x, y, z)
        return _ok(result)
    except (KeyError, TypeError, ValueError) as e:
        return _err(f"Invalid request body: {e}")
    except Exception as e:
        return _err(e)


@app.route("/stack", methods=["POST"])
def stack():
    """Pick `cube` from the side and set it on top of `on`, verified physically.

    Body: {"cube": "cube_2", "on": "cube_1"}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
        cube, on = body.get("cube"), body.get("on")
        if not cube or not on:
            return _err("Body must contain 'cube' and 'on'.")
        return _ok(robot.stack(cube, on))
    except Exception as e:
        return _err(e)


@app.route("/build_tower", methods=["POST"])
def build_tower():
    """Build a tower, bottom first: {"order": ["cube_3", "cube_1", "cube_2"]}."""
    try:
        body = request.get_json(force=True, silent=True) or {}
        order = body.get("order")
        if not isinstance(order, list) or len(order) < 2:
            return _err("Body must contain 'order': a list of at least two objects, bottom first.")
        return _ok(robot.build_tower(order))
    except Exception as e:
        return _err(e)


@app.route("/gripper", methods=["POST"])
def gripper():
    """Set gripper openness: 0.0 = fully open, 1.0 = fully closed."""
    try:
        body = request.get_json(force=True) or {}
        value = float(body["value"])
        result = robot.gripper(value)
        return _ok(result)
    except (KeyError, TypeError, ValueError) as e:
        return _err(f"Invalid request body: {e}")
    except Exception as e:
        return _err(e)


import skills


@app.route("/go_home", methods=["POST"])
@app.route("/reset_home", methods=["POST"])
def go_home():
    """Return the arm to its home rest position via the high-level skill layer."""
    try:
        result = skills.go_home(robot)
        return _ok(result)
    except Exception as e:
        return _err(e)


# ---------------------------------------------------------------------------
# State endpoints
# ---------------------------------------------------------------------------

@app.route("/state", methods=["GET"])
def state():
    """Return a concise semantic state suitable for the LLM agent.

    Use /state/full for detailed MuJoCo debug telemetry.
    """
    try:
        return _ok(robot.get_semantic_state())
    except Exception as e:
        return _err(e)


@app.route("/mood", methods=["GET", "POST"])
def mood():
    """Read or set Army's robot-side idle mood."""
    if request.method == "GET":
        return _ok({"mood": robot.get_mood()})
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return _err("Request body must be a JSON object with a mood.")
    selected = body.get("mood")
    try:
        robot.set_mood(selected)
    except (TypeError, ValueError) as exc:
        return _err(exc)
    return _ok({"mood": robot.get_mood()})


@app.route("/state/full", methods=["GET"])
def state_full():
    """Return full MuJoCo simulation telemetry for debugging."""
    try:
        return _ok(robot.get_state())
    except Exception as e:
        return _err(e)


@app.route("/camera", methods=["GET"])
def camera():
    """Capture an image from a camera and return the file path.

    Optional query param ?name=<camera> selects the camera (default wrist_camera).
    Also publishes /camera/wrist/compressed to Foxglove when in foxglove mode.
    """
    try:
        camera_name = request.args.get("name", "wrist_camera")
        # Write to a temp file that persists after the call so the caller
        # can read it.  Using delete=False and a .png suffix.
        tmp = tempfile.NamedTemporaryFile(
            suffix=".png", delete=False, prefix="wrist_cam_"
        )
        tmp.close()  # close so save_camera_image can write to it on Windows

        saved_path = robot.save_camera_image(filepath=tmp.name, camera_name=camera_name)

        # Publish to Foxglove as CompressedImage (PNG bytes)
        try:
            mode = os.environ.get("XAVIERCLAW_VIEWER", "mujoco").lower()
            if mode == "foxglove":
                import foxglove_bridge
                with open(saved_path, "rb") as fh:
                    png_bytes = fh.read()
                foxglove_bridge.publish_camera_image(
                    "/camera/wrist/compressed",
                    png_bytes,
                    "png",
                    "wrist_camera",
                )
        except Exception:
            pass

        return _ok({"path": os.path.abspath(saved_path)})
    except Exception as e:
        return _err(e)


@app.route("/camera/top", methods=["GET"])
def top_camera():
    """Capture a one-shot image from the simulation's overhead camera."""
    try:
        captures_dir = _ROOT / "data" / "captures"
        captures_dir.mkdir(parents=True, exist_ok=True)
        image_path = captures_dir / f"top_camera_{time.time_ns()}.png"
        robot.save_camera_image(str(image_path), camera_name="top_camera")
        return _ok({"path": str(image_path), "camera": "top_camera"})
    except Exception as e:
        return _err(e)


@app.route("/topics", methods=["GET"])
def topics():
    """List Foxglove topics observed by the running bridge."""
    try:
        import foxglove_bridge
        return _ok({"topics": foxglove_bridge.get_published_topics()})
    except Exception as e:
        return _err(e)


# ---------------------------------------------------------------------------
# Additional endpoints
# ---------------------------------------------------------------------------

import mujoco as _mujoco  # already a transitive import via robot_api; alias avoids shadowing


@app.route("/collisions", methods=["GET"])
def collisions():
    """Return the current contact pairs MuJoCo has detected this step.

    Reads robot.data.contact[:robot.data.ncon] — no extra physics stepping.
    Geom IDs are resolved to human-readable names via mj_id2name.
    """
    try:
        ncon = robot.data.ncon
        contacts = []
        for i in range(ncon):
            c = robot.data.contact[i]
            name1 = _mujoco.mj_id2name(
                robot.model, _mujoco.mjtObj.mjOBJ_GEOM, c.geom1
            ) or f"geom_{c.geom1}"
            name2 = _mujoco.mj_id2name(
                robot.model, _mujoco.mjtObj.mjOBJ_GEOM, c.geom2
            ) or f"geom_{c.geom2}"
            contacts.append({"geom1": name1, "geom2": name2})
        return _ok({"in_contact": ncon > 0, "contacts": contacts})
    except Exception as e:
        return _err(e)


@app.route("/scenario", methods=["POST"])
def scenario():
    """Run a named pick-and-place scenario via the skills layer.

    Body: {"name": "A" | "B" | "C", "target": "cube" (optional)}

    Returns the standard structured result:
        {"success": bool, "action": "scenario", "result": {...}, "error": {...}|null}
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
        name = str(body.get("name", "")).upper()
        target = body.get("target", "cube")
        res = skills.run_scenario(robot, name=name, target=target)
        return _ok(res)
    except Exception as e:
        return _err(e)


# ---------------------------------------------------------------------------
# Perception endpoint
# ---------------------------------------------------------------------------

_sim_cam = None
_perception = None


@app.route("/perceive", methods=["POST"])
def perceive():
    """Run perception pipeline and publish Foxglove perception snapshot."""
    global _sim_cam, _perception
    try:
        if _sim_cam is None:
            from sim_camera import SimTopCamera
            from perception import TopCameraPerception
            _sim_cam = SimTopCamera(robot.model, robot.data, depth_noise_sigma=0.0)
            _perception = TopCameraPerception()

        tools_dir = _ROOT / "tools"
        look_pose_path = tools_dir / "look_pose.json"
        with open(look_pose_path, "r", encoding="utf-8") as fh:
            look_qpos = json.load(fh)["qpos"]

        from vision_state import observe
        obs_res = observe(robot, _sim_cam, _perception, look_qpos)
        if not obs_res.get("success"):
            return _err(obs_res.get("error", "observe failed"))

        rgb, depth, K = _sim_cam.grab()
        T, residuals_mm = _perception.calibrate(rgb, depth, K)
        objects = _perception.detect_objects(rgb, depth, K, T)

        OBJECTS = ["red_cube", "green_cube", "yellow_cube", "blue_sphere"]
        truth = {}
        for name in OBJECTS:
            bid = _mujoco.mj_name2id(robot.model, _mujoco.mjtObj.mjOBJ_BODY, name)
            truth[name] = robot.data.xpos[bid].astype(float).tolist()

        from studio.perception_msgs import build_perception_messages
        msgs = build_perception_messages(rgb, depth, K, T, residuals_mm, objects, truth, stride=6)

        published = False
        mode = os.environ.get("XAVIERCLAW_VIEWER", "mujoco").lower()
        if mode == "foxglove":
            try:
                import cv2
                import foxglove_bridge
                for topic, msg in msgs.items():
                    foxglove_bridge.publish_msg(topic, msg)
                foxglove_bridge.cache_perception(msgs)

                # /camera/top/compressed — RGB frame at jpeg quality 85
                ok_rgb, buf_rgb = cv2.imencode(
                    ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85],
                )
                if ok_rgb:
                    foxglove_bridge.publish_camera_image(
                        "/camera/top/compressed",
                        bytes(buf_rgb),
                        "jpeg",
                        "top_camera",
                    )

                # /camera/top_depth/compressed — depth colormap jpeg
                depth_norm = depth.copy()
                valid_mask = np.isfinite(depth_norm) & (depth_norm > 0)
                if valid_mask.any():
                    d_min = float(depth_norm[valid_mask].min())
                    d_max = float(depth_norm[valid_mask].max())
                    rng = d_max - d_min if d_max > d_min else 1.0
                    depth_uint8 = np.clip(
                        ((depth_norm - d_min) / rng * 255).astype(np.uint8), 0, 255
                    )
                    depth_uint8[~valid_mask] = 0
                else:
                    depth_uint8 = np.zeros(depth.shape, dtype=np.uint8)
                depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_TURBO)
                ok_d, buf_d = cv2.imencode(
                    ".jpg", depth_color,
                    [cv2.IMWRITE_JPEG_QUALITY, 85],
                )
                if ok_d:
                    foxglove_bridge.publish_camera_image(
                        "/camera/top_depth/compressed",
                        bytes(buf_d),
                        "jpeg",
                        "top_camera",
                    )

                published = True
            except Exception:
                published = False

        obj_list = []
        for name in OBJECTS:
            if name in objects:
                info = objects[name]
                obj_list.append({
                    "name": name,
                    "visible": bool(info.get("visible", False)),
                    "xyz": info.get("xyz"),
                    "top_z": info.get("top_z"),
                })

        residual_max = float(max(residuals_mm.values())) if residuals_mm else float("inf")
        return _ok({
            "success": True,
            "objects": obj_list,
            "calibration_residual_mm_max": residual_max,
            "published": published,
        })
    except Exception as e:
        return _err(e)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("[server] Starting Flask REST server on http://0.0.0.0:8765")
    print("[server] Endpoints:")
    print("[server]   POST /move_to  POST /pick  POST /place  POST /gripper")
    print("[server]   POST /stack  POST /build_tower")
    print("[server]   POST /reset_home  GET /state  GET /state/full")
    print("[server]   GET /camera  GET /collisions  POST /scenario")
    app.run(
        host="0.0.0.0",
        port=8765,
        debug=False,
        use_reloader=False,   # Reloader would spawn a second RobotAPI instance
        threaded=False,       # Single-threaded: prevents concurrent requests racing on shared robot state
    )
