"""Foxglove bridge for XavierClaw simulation and telemetry.

Runs inside the server.py process. Publishes:
  /tf               FrameTransforms for every body (robot frame)
  /scene/static     SceneUpdate of the static MuJoCo scene
  /robot/state      Telemetry JSON envelope
  /perception/*     On-demand perception snapshots
  /camera/*         On-demand and live camera images
  /army/*           Events received via HTTP intake
"""

import atexit
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional

from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

# Safe import of foxglove SDK
try:
    import foxglove
    from foxglove.messages import (
        Color,
        CompressedImage,
        CubePrimitive,
        CylinderPrimitive,
        FrameTransform,
        FrameTransforms,
        PackedElementField,
        PackedElementFieldNumericType as NT,
        PointCloud,
        Point3,
        Pose,
        Quaternion,
        SceneEntity,
        SceneUpdate,
        SpherePrimitive,
        TriangleListPrimitive,
        Vector3,
    )
    from foxglove.websocket import ServerListener
    HAVE_FOXGLOVE = True
except ImportError:
    HAVE_FOXGLOVE = False

import mujoco

# ---------------------------------------------------------------------------
# Module State
# ---------------------------------------------------------------------------

_lock = threading.RLock()
_enabled = False
_server = None
_mcap_writer = None
_httpd = None
_httpd_thread = None
_timer_thread = None
_timer_running = False

_cached_model = None
_cached_scene_static = None
_cached_perception_msgs: Dict[str, Any] = {}
_perception_captured_at: Optional[float] = None
_cached_images: Dict[str, Any] = {}  # topic -> CompressedImage msg
_published_topics: Dict[str, str] = {}

_live_thread = None
_live_running = False
_live_data = None
_main_robot = None

_last_tf_time = 0.0
_last_state_time = 0.0

# ---------------------------------------------------------------------------
# Test capture
# Items are (topic, encoded_bytes, schema) for Foxglove messages,
# or (topic, dict) for JSON dict messages.
# ---------------------------------------------------------------------------
_capture_enabled = False
_capture_deque: deque = deque(maxlen=5000)


def _truncate_strings(obj: Any, max_chars: int = 20000) -> Any:
    """Bound ordinary event strings while preserving full LLM telemetry."""
    if isinstance(obj, str):
        if len(obj) > max_chars:
            truncated_len = len(obj) - max_chars
            return obj[:max_chars] + f"...[truncated {truncated_len} chars]"
        return obj
    elif isinstance(obj, dict):
        return {k: _truncate_strings(v, max_chars) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_truncate_strings(v, max_chars) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def set_capture(enabled: bool = True) -> None:
    """Enable or disable message capture for testing."""
    global _capture_enabled
    with _lock:
        _capture_enabled = enabled
        if not enabled:
            _capture_deque.clear()


def get_captured_messages():
    """Retrieve list of captured items.

    Each item is either:
      (topic, encoded_bytes, schema)  for Foxglove protobuf messages
      (topic, dict)                   for JSON dict messages
    Use the decode() helper in test files to access fields on protobuf items.
    """
    with _lock:
        return list(_capture_deque)


def get_published_topics() -> list:
    """Return topics observed by this bridge since startup."""
    with _lock:
        return [
            {"topic": topic, "encoding": encoding}
            for topic, encoding in sorted(_published_topics.items())
        ]


def publish_msg(topic: str, msg: Any) -> None:
    """Publish a raw Foxglove message object."""
    with _lock:
        _published_topics[topic] = type(msg).__name__
    if not _enabled:
        return
    with _lock:
        now_ns = time.time_ns()
        try:
            foxglove.log(topic, msg, log_time=now_ns)
        except Exception:
            pass
        if _capture_enabled:
            try:
                _capture_deque.append((topic, msg.encode(), msg.get_schema()))
            except Exception:
                _capture_deque.append((topic, msg))


def publish_json(topic: str, kind: str, data: Dict[str, Any], source: str = "server") -> None:
    """Publish a structured JSON envelope message."""
    with _lock:
        _published_topics[topic] = "json"
    if not _enabled:
        return
    envelope = {
        "t": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "kind": kind,
        "data": _truncate_strings(
            data,
            1_000_000 if topic in (
                "/army/llm_request", "/army/llm_response", "/army/context_usage"
            ) else 20000,
        ),
    }
    with _lock:
        now_ns = time.time_ns()
        try:
            foxglove.log(topic, envelope, log_time=now_ns)
        except Exception:
            pass
        if _capture_enabled:
            _capture_deque.append((topic, envelope))


def cache_perception(msgs: Dict[str, Any]) -> None:
    """Store the latest perception snapshot for 5 s re-publishing."""
    global _cached_perception_msgs, _perception_captured_at
    with _lock:
        _cached_perception_msgs = dict(msgs)
        _perception_captured_at = time.time()
        publish_perception_status()


def publish_perception_status() -> None:
    """Publish /perception/status JSON envelope."""
    if _perception_captured_at is not None:
        status_data = {
            "captured_at": datetime.fromtimestamp(_perception_captured_at, tz=timezone.utc).isoformat(),
            "age_s": round(time.time() - _perception_captured_at, 1),
        }
    else:
        status_data = {
            "captured_at": None,
            "age_s": None,
        }
    publish_json("/perception/status", "status", status_data, source="server")


def publish_camera_image(topic: str, image_bytes: bytes, fmt: str, frame_id: str) -> None:
    """Publish a CompressedImage and cache it for 5 s re-publishing.

    Args:
        topic:       e.g. "/camera/wrist/compressed"
        image_bytes: raw JPEG or PNG bytes
        fmt:         "jpeg" or "png"
        frame_id:    e.g. "wrist_camera" or "top_camera"
    """
    global _cached_images
    if not _enabled:
        return
    if not HAVE_FOXGLOVE:
        return
    try:
        from foxglove.messages import CompressedImage as _CI
        msg = _CI(timestamp=None, frame_id=frame_id, data=image_bytes, format=fmt)
        with _lock:
            _cached_images[topic] = msg
        publish_msg(topic, msg)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Scene Building & Static Geometry
# ---------------------------------------------------------------------------

def _build_static_scene(model) -> Any:
    """Construct /scene/static SceneUpdate message once from MjModel."""
    entities = []

    for b in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
        frame_id = "robot" if b == 0 else bname

        cubes = []
        spheres = []
        cylinders = []
        triangles = []

        for g in range(model.ngeom):
            if model.geom_bodyid[g] != b:
                continue

            group = model.geom_group[g]
            # Only draw visual meshes (group 2) and world/objects (group 0)
            if group not in (0, 2):
                continue

            gtype = model.geom_type[g]
            # Skip infinite planes
            if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
                continue

            # Geom pose in body frame
            g_pos = model.geom_pos[g]
            g_quat = model.geom_quat[g]  # MuJoCo w, x, y, z
            gx, gy, gz, gw = float(g_quat[1]), float(g_quat[2]), float(g_quat[3]), float(g_quat[0])
            gnorm = math.sqrt(gx * gx + gy * gy + gz * gz + gw * gw)
            if gnorm > 0:
                gx, gy, gz, gw = gx / gnorm, gy / gnorm, gz / gnorm, gw / gnorm
            else:
                gx, gy, gz, gw = 0.0, 0.0, 0.0, 1.0

            geom_pose = Pose(
                position=Vector3(x=float(g_pos[0]), y=float(g_pos[1]), z=float(g_pos[2])),
                orientation=Quaternion(x=gx, y=gy, z=gz, w=gw),
            )

            # Color
            if model.geom_matid[g] >= 0:
                rgba = model.mat_rgba[model.geom_matid[g]]
            else:
                rgba = model.geom_rgba[g]
            color = Color(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))

            # Primitives
            if gtype == mujoco.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[g]
                v_adr = model.mesh_vertadr[m]
                v_num = model.mesh_vertnum[m]
                f_adr = model.mesh_faceadr[m]
                f_num = model.mesh_facenum[m]
                verts = model.mesh_vert[v_adr : v_adr + v_num]
                faces = model.mesh_face[f_adr : f_adr + f_num]
                pts = [Point3(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in verts]
                indices = faces.flatten().tolist()
                tri = TriangleListPrimitive(
                    pose=geom_pose,
                    points=pts,
                    color=color,
                    colors=[],
                    indices=indices,
                )
                triangles.append(tri)

            elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
                s = model.geom_size[g]
                cube = CubePrimitive(
                    pose=geom_pose,
                    size=Vector3(x=float(2 * s[0]), y=float(2 * s[1]), z=float(2 * s[2])),
                    color=color,
                )
                cubes.append(cube)

            elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                r = float(model.geom_size[g][0])
                sphere = SpherePrimitive(
                    pose=geom_pose,
                    size=Vector3(x=2 * r, y=2 * r, z=2 * r),
                    color=color,
                )
                spheres.append(sphere)

            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                r = float(model.geom_size[g][0])
                hl = float(model.geom_size[g][1])
                cylinder = CylinderPrimitive(
                    pose=geom_pose,
                    size=Vector3(x=2 * r, y=2 * r, z=2 * hl),
                    bottom_scale=1.0,
                    top_scale=1.0,
                    color=color,
                )
                cylinders.append(cylinder)

        if cubes or spheres or cylinders or triangles:
            entity = SceneEntity(
                frame_id=frame_id,
                id=bname,
                frame_locked=True,
                metadata=[],
                arrows=[],
                cubes=cubes,
                spheres=spheres,
                cylinders=cylinders,
                lines=[],
                triangles=triangles,
                texts=[],
                models=[],
            )
            entities.append(entity)

    return SceneUpdate(deletions=[], entities=entities)


# ---------------------------------------------------------------------------
# Dynamic Sync Handlers
# ---------------------------------------------------------------------------

def _publish_tf(model, data) -> None:
    """Publish /tf FrameTransforms for all bodies."""
    transforms = []
    for b in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
        pos = data.xpos[b]
        quat = data.xquat[b]  # w, x, y, z
        qx, qy, qz, qw = float(quat[1]), float(quat[2]), float(quat[3]), float(quat[0])
        norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if norm > 0:
            qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
        else:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

        tf = FrameTransform(
            timestamp=None,
            parent_frame_id="robot",
            child_frame_id=bname,
            translation=Vector3(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
            rotation=Quaternion(x=qx, y=qy, z=qz, w=qw),
        )
        transforms.append(tf)

    publish_msg("/tf", FrameTransforms(transforms=transforms))


def _publish_robot_state(robot) -> None:
    """Publish /robot/state telemetry JSON envelope."""
    data = robot if isinstance(robot, mujoco.MjData) else robot.data
    model = _cached_model if isinstance(robot, mujoco.MjData) else robot.model

    joints_rad = {}
    for a in range(model.nu):
        jnt_id = model.actuator_trnid[a, 0]
        jnt_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id) or f"joint_{jnt_id}"
        qpos_adr = model.jnt_qposadr[jnt_id]
        joints_rad[jnt_name] = float(data.qpos[qpos_adr])

    holding = bool(getattr(robot, "_holding", False))
    held_obj = getattr(robot, "_held_object", None)
    busy = bool(getattr(robot, "_busy_moving", False))

    state_data = {
        "sim_time": float(data.time),
        "joints_rad": joints_rad,
        "ctrl": [float(c) for c in data.ctrl[:6]],
        "holding": holding,
        "held_object": held_obj,
        "contacts": int(data.ncon),
        "busy": busy,
    }
    publish_json("/robot/state", "telemetry", state_data, source="server")


def on_sync(robot, force: bool = False) -> None:
    """Called from RobotAPI._sync(). Throttles /tf and /robot/state publishing."""
    if not _enabled:
        return

    global _last_tf_time, _last_state_time, _main_robot
    _main_robot = robot
    now = time.time()
    busy = getattr(robot, "_busy_moving", False)

    data = robot if isinstance(robot, mujoco.MjData) else robot.data
    model = _cached_model if isinstance(robot, mujoco.MjData) else robot.model

    tf_interval = (1.0 / 30.0) if busy else 0.5
    if force or (now - _last_tf_time >= tf_interval):
        _last_tf_time = now
        _publish_tf(model, data)

    state_interval = 0.2 if busy else 1.0
    if force or (now - _last_state_time >= state_interval):
        _last_state_time = now
        _publish_robot_state(robot)


# ---------------------------------------------------------------------------
# Background Re-publish & Intake Server
# ---------------------------------------------------------------------------

class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class _LogIntakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/log_event":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode("utf-8"))
                topic = payload.get("topic", "")
                kind = payload.get("kind", "")
                source = payload.get("source", "agent")
                data = payload.get("data", {})
                if topic.startswith("/army/"):
                    publish_json(topic, kind, data, source=source)
            except Exception:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Suppress request logging
        pass


class _BridgeListener(ServerListener):
    def on_subscribe(self, client, channel):
        try:
            if channel.topic == "/scene/static" and _cached_scene_static is not None:
                publish_msg("/scene/static", _cached_scene_static)
            elif channel.topic.startswith("/perception/"):
                if channel.topic in _cached_perception_msgs:
                    publish_msg(channel.topic, _cached_perception_msgs[channel.topic])
                publish_perception_status()
            elif channel.topic.startswith("/camera/"):
                if channel.topic in _cached_images:
                    publish_msg(channel.topic, _cached_images[channel.topic])
        except Exception:
            pass


def _live_render_loop():
    """Background thread for live camera rendering (Addendum B2).
    
    Renders wrist_camera at 10 Hz and top_camera (RGB + depth) at 5 Hz
    using its own offscreen mujoco.Renderer and private MjData copy.
    Never touches main MjData except under _lock to copy qpos/mocap.
    """
    global _live_running, _cached_model, _live_data
    if _cached_model is None or not HAVE_FOXGLOVE:
        return

    try:
        import cv2
        import numpy as np
    except ImportError:
        return

    try:
        r_wrist = mujoco.Renderer(_cached_model, 240, 320)
        r_top = mujoco.Renderer(_cached_model, 480, 640)
    except Exception as exc:
        print(f"[foxglove_bridge] B2 live camera renderer init failed: {exc}")
        return

    # Static camera geometry for fast 640x480 point cloud computation
    H_cam, W_cam = 480, 640
    # Top camera calibrated intrinsics at 640x480 (fx = fy = 415.69, cx = 320.0, cy = 240.0)
    fx_cam = 415.6922
    fy_cam = 415.6922
    cx_cam = 320.0
    cy_cam = 240.0
    # Camera-to-robot extrinsics matrix T
    T_cam = np.array([
        [1.0, -2.73752504e-05, 0.0, 7.17755994e-05],
        [-2.73752504e-05, -1.0, 0.0, -0.200086458],
        [0.0, 0.0, -1.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    R_cam = T_cam[:3, :3]
    t_cam = T_cam[:3, 3]

    s_cloud = 3  # stride 3 on 640x480 gives ~34,000 dense points, matching export_scene
    u_vals = np.arange(0, W_cam, s_cloud, dtype=np.float32)
    v_vals = np.arange(0, H_cam, s_cloud, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u_vals, v_vals)
    cloud_pose = Pose(
        position=Vector3(x=0.0, y=0.0, z=0.0),
        orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    cloud_fields = [
        PackedElementField(name="x", offset=0, type=NT.Float32),
        PackedElementField(name="y", offset=4, type=NT.Float32),
        PackedElementField(name="z", offset=8, type=NT.Float32),
        PackedElementField(name="red", offset=12, type=NT.Uint8),
        PackedElementField(name="green", offset=13, type=NT.Uint8),
        PackedElementField(name="blue", offset=14, type=NT.Uint8),
        PackedElementField(name="alpha", offset=15, type=NT.Uint8),
    ]

    last_wrist_t = 0.0
    last_top_t = 0.0

    while _live_running and _enabled:
        now = time.time()
        did_work = False

        # 1. Wrist camera at 10 Hz (interval 0.10s)
        if now - last_wrist_t >= 0.10:
            last_wrist_t = now
            did_work = True
            try:
                with _lock:
                    if _main_robot is not None:
                        src_d = _main_robot if isinstance(_main_robot, mujoco.MjData) else _main_robot.data
                        _live_data.qpos[:] = src_d.qpos[:]
                        if hasattr(src_d, "mocap_pos") and len(src_d.mocap_pos) > 0:
                            _live_data.mocap_pos[:] = src_d.mocap_pos[:]
                            _live_data.mocap_quat[:] = src_d.mocap_quat[:]
                mujoco.mj_forward(_cached_model, _live_data)
                r_wrist.update_scene(_live_data, camera="wrist_camera")
                rgb_w = r_wrist.render()
                ok, buf_w = cv2.imencode(".jpg", cv2.cvtColor(rgb_w, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    publish_camera_image("/camera/wrist/live/compressed", bytes(buf_w), "jpeg", "wrist_camera")
                    # Also keep /camera/wrist/compressed warm
                    publish_camera_image("/camera/wrist/compressed", bytes(buf_w), "jpeg", "wrist_camera")
            except Exception:
                pass

        # 2. Top camera (RGB and depth) at 5 Hz (interval 0.20s)
        if now - last_top_t >= 0.20:
            last_top_t = now
            did_work = True
            try:
                with _lock:
                    if _main_robot is not None:
                        src_d = _main_robot if isinstance(_main_robot, mujoco.MjData) else _main_robot.data
                        _live_data.qpos[:] = src_d.qpos[:]
                        if hasattr(src_d, "mocap_pos") and len(src_d.mocap_pos) > 0:
                            _live_data.mocap_pos[:] = src_d.mocap_pos[:]
                            _live_data.mocap_quat[:] = src_d.mocap_quat[:]
                mujoco.mj_forward(_cached_model, _live_data)
                
                # RGB
                r_top.disable_depth_rendering()
                r_top.update_scene(_live_data, camera="top_camera")
                rgb_t = r_top.render()
                ok, buf_t = cv2.imencode(".jpg", cv2.cvtColor(rgb_t, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    publish_camera_image("/camera/top/live/compressed", bytes(buf_t), "jpeg", "top_camera")
                    publish_camera_image("/camera/top/compressed", bytes(buf_t), "jpeg", "top_camera")

                # Depth colormap
                r_top.enable_depth_rendering()
                r_top.update_scene(_live_data, camera="top_camera")
                depth_t = r_top.render()
                valid = np.isfinite(depth_t) & (depth_t > 0)
                if valid.any():
                    d_min, d_max = float(depth_t[valid].min()), float(depth_t[valid].max())
                    rng = d_max - d_min if d_max > d_min else 1.0
                    d_u8 = np.clip(((depth_t - d_min) / rng * 255).astype(np.uint8), 0, 255)
                    d_u8[~valid] = 0
                else:
                    d_u8 = np.zeros(depth_t.shape, dtype=np.uint8)
                d_color = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                ok_d, buf_d = cv2.imencode(".jpg", d_color, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok_d:
                    publish_camera_image("/camera/top_depth/live/compressed", bytes(buf_d), "jpeg", "top_camera")
                    publish_camera_image("/camera/top_depth/compressed", bytes(buf_d), "jpeg", "top_camera")

                # 3. Live 3D Point Cloud computation (~34,000 dense points at 5 Hz)
                depth_s = depth_t[::s_cloud, ::s_cloud]
                rgb_s = rgb_t[::s_cloud, ::s_cloud]
                x_c = (u_grid - cx_cam) * depth_s / fx_cam
                y_c = (v_grid - cy_cam) * depth_s / fy_cam
                z_c = depth_s

                X_pts = R_cam[0, 0] * x_c + R_cam[0, 1] * y_c + R_cam[0, 2] * z_c + t_cam[0]
                Y_pts = R_cam[1, 0] * x_c + R_cam[1, 1] * y_c + R_cam[1, 2] * z_c + t_cam[1]
                Z_pts = R_cam[2, 0] * x_c + R_cam[2, 1] * y_c + R_cam[2, 2] * z_c + t_cam[2]

                pts_valid = (
                    (depth_s > 0) & np.isfinite(depth_s)
                    & (X_pts > -0.40) & (X_pts < 0.40)
                    & (Y_pts > -0.55) & (Y_pts < 0.15)
                    & (Z_pts > -0.05) & (Z_pts < 0.60)
                )

                pts_pos = np.stack([X_pts[pts_valid], Y_pts[pts_valid], Z_pts[pts_valid]], axis=1).astype(np.float32)
                pts_col = rgb_s[pts_valid].astype(np.uint8)

                n_live_pts = pts_pos.shape[0]
                if n_live_pts > 0:
                    c_arr = np.empty(
                        n_live_pts,
                        dtype=[
                            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                            ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
                        ],
                    )
                    c_arr["x"] = pts_pos[:, 0]
                    c_arr["y"] = pts_pos[:, 1]
                    c_arr["z"] = pts_pos[:, 2]
                    c_arr["r"] = pts_col[:, 0]
                    c_arr["g"] = pts_col[:, 1]
                    c_arr["b"] = pts_col[:, 2]
                    c_arr["a"] = 255

                    live_cloud = PointCloud(
                        frame_id="robot",
                        pose=cloud_pose,
                        point_stride=16,
                        fields=cloud_fields,
                        data=c_arr.tobytes(),
                    )
                    publish_msg("/perception/raw_cloud", live_cloud)
            except Exception:
                pass

        time.sleep(0.02)


def _timer_loop():
    """Re-publish static scene, perception, and camera images every 5 seconds."""
    while _timer_running:
        time.sleep(5.0)
        if not _timer_running or not _enabled:
            break
        if _cached_scene_static is not None:
            publish_msg("/scene/static", _cached_scene_static)
        if _cached_perception_msgs:
            for t, m in _cached_perception_msgs.items():
                publish_msg(t, m)
            publish_perception_status()
        with _lock:
            img_snapshot = dict(_cached_images)
        for t, m in img_snapshot.items():
            publish_msg(t, m)


# ---------------------------------------------------------------------------
# Lifecycle: start / stop
# ---------------------------------------------------------------------------

def start(model, port: Optional[int] = None, log_port: Optional[int] = None) -> None:
    """Start Foxglove live server, MCAP recording, static scene, and intake thread."""
    global _enabled, _server, _mcap_writer, _httpd, _httpd_thread
    global _timer_thread, _timer_running, _cached_model, _cached_scene_static

    if not HAVE_FOXGLOVE:
        print("[foxglove_bridge] foxglove-sdk is not installed; Foxglove bridge is disabled.")
        return

    with _lock:
        if _enabled:
            return

        _cached_model = model

        # Port configuration
        if port is None:
            port = int(os.environ.get("XAVIERCLAW_FOXGLOVE_PORT", "8766"))
        if log_port is None:
            log_port = int(os.environ.get("XAVIERCLAW_LOG_PORT", "8767"))

        try:
            _server = foxglove.start_server(
                name="Army Foxglove Bridge",
                host="127.0.0.1",
                port=port,
                server_listener=_BridgeListener(),
            )
        except Exception as exc:
            print(f"[foxglove_bridge] Warning: Could not start Foxglove server on port {port}: {exc}")
            _server = None

        # MCAP Recording
        record_opt = os.environ.get("XAVIERCLAW_RECORD", "1")
        if record_opt != "0":
            try:
                log_dir = Path(__file__).resolve().parent.parent / "logs"
                log_dir.mkdir(exist_ok=True)
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                mcap_path = str(log_dir / f"army_{timestamp_str}.mcap")
                _mcap_writer = foxglove.open_mcap(mcap_path, allow_overwrite=True)
            except Exception as exc:
                print(f"[foxglove_bridge] Warning: Could not open MCAP file for recording: {exc}")
                _mcap_writer = None
        else:
            _mcap_writer = None

        _enabled = True

        # Build and publish static scene
        _cached_scene_static = _build_static_scene(model)
        publish_msg("/scene/static", _cached_scene_static)

        # Start Log Intake HTTP server
        try:
            _httpd = _ThreadingHTTPServer(("127.0.0.1", log_port), _LogIntakeHandler)
            _httpd_thread = threading.Thread(target=_httpd.serve_forever, daemon=True)
            _httpd_thread.start()
        except Exception as exc:
            print(f"[foxglove_bridge] Warning: Could not start log intake on port {log_port}: {exc}")
            _httpd = None

        # Start 5s re-publish timer
        _timer_running = True
        _timer_thread = threading.Thread(target=_timer_loop, daemon=True)
        _timer_thread.start()

        # Start B2 live camera rendering thread if enabled
        if os.environ.get("XAVIERCLAW_LIVE_CAMERAS", "0") == "1":
            global _live_running, _live_thread, _live_data
            _live_data = mujoco.MjData(model)
            _live_running = True
            _live_thread = threading.Thread(target=_live_render_loop, daemon=True)
            _live_thread.start()

        import memory_graph
        memory_graph.start(publish_msg)

        atexit.register(stop)


def stop() -> None:
    """Stop the bridge, HTTP intake, timer, and close MCAP writer cleanly."""
    global _enabled, _server, _mcap_writer, _httpd, _timer_running, _live_running

    with _lock:
        if not _enabled:
            return
        _enabled = False
        _timer_running = False
        _live_running = False

    if _httpd is not None:
        try:
            _httpd.shutdown()
            _httpd.server_close()
        except Exception:
            pass
        _httpd = None

    if _server is not None:
        try:
            _server.stop()
        except Exception:
            pass
        _server = None

    if _mcap_writer is not None:
        try:
            _mcap_writer.close()
        except Exception:
            pass
        _mcap_writer = None
