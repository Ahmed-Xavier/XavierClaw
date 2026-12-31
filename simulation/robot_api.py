"""
robot_api.py — Robot Abstraction Layer for the MuJoCo-simulated SO-ARM100 (SO-100).

Hardware-independent API for the Hugging Face LeRobot SO-100 arm:
    move_to(x, y, z, steps=80)
    pick(hover_height=0.08)
    place(x, y, z, hover_height=0.08)
    gripper(value)               # 0.0 = fully open, 1.0 = fully closed
    get_state()                  # Full debug snapshot (joints, sim time, etc.)
    get_semantic_state()         # Concise LLM-facing snapshot
    capture_image()              # Returns RGB array from gripper camera
    save_camera_image()          # Saves camera image to disk

All physical-action methods return a structured result contract:
    {
        "success": True,
        "action": "<name>",
        "result": { ... },
        "error": None
    }
or on failure:
    {
        "success": False,
        "action": "<name>",
        "result": None,          # may include partial diagnostics
        "error": { "code": "...", "message": "..." }
    }

RobotAPI is the final physical safety authority.  Safety checks cannot be
bypassed by calling Flask directly — they live here, not only in the agent.
"""

import json
import os
import sys
import time
import threading
import numpy as np
import mujoco
import mujoco.viewer
from PIL import Image

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_APP_DIR = os.path.join(_PROJECT_ROOT, "XavierClaw")
for _path in (_PROJECT_ROOT, _APP_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

_MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "so_arm100",
    "interactive_scene.xml",
)

# Gripper actuator limits (Position actuator: 1.5 rad = open, 0.0 rad = closed)
JAW_OPEN = 1.5
JAW_CLOSED = 0.0

# Idle breathing motion
BREATH_PERIOD_S = 8.0
BREATH_SHOULDER_RAD = 0.04
BREATH_ELBOW_RAD = 0.06
BREATH_IDLE_DELAY_S = 2.0
BREATH_FADE_IN_S = 1.0
BREATHING_ENABLED = os.environ.get("XAVIERCLAW_BREATHING", "1") != "0"
MOODS_ENABLED = os.environ.get("XAVIERCLAW_MOODS", "1") != "0"

MOOD_BLEND_S = 1.5
LOOK_PERIOD_S = 7.0
LOOK_ROTATION_RAD = 0.35
LOOK_PAUSE_FRACTION = 0.10
SLUMP_EASE_S = 3.0
SLUMP_SHOULDER_RAD = 0.14
SLUMP_ELBOW_RAD = 0.18
SLUMP_WRIST_PITCH_RAD = 0.35
SLUMP_JAW_CLOSE_RAD = JAW_OPEN - JAW_CLOSED
SLUMP_SHOULDER_SIGN = 1.0
SLUMP_ELBOW_SIGN = 1.0
SLUMP_WRIST_PITCH_SIGN = 1.0
TAP_INTERVAL_S = 0.5
TAP_DURATION_S = 0.25
TAP_AMPLITUDE_RAD = 0.15
TAP_PAUSE_S = 2.0
TAP_COUNT = 3
MOODS = ("calm", "look", "slump", "tap")


def breathing_offset(t) -> np.ndarray:
    """Raised-cosine idle breathing offset for the shoulder and elbow."""
    phase = (2.0 * np.pi * float(t)) / BREATH_PERIOD_S
    wave = 0.5 * (1.0 - np.cos(phase))
    return np.array([0.0, BREATH_SHOULDER_RAD * wave,
                     BREATH_ELBOW_RAD * wave, 0.0, 0.0, 0.0], dtype=np.float64)


def mood_offset(mood, t) -> np.ndarray:
    """Return a pure six-joint mood offset (breathing is added separately).

    The slump closes the gripper on the same eased timeline as the arm droop.
    """
    result = np.zeros(6, dtype=np.float64)
    t = max(0.0, float(t))
    if mood == "look":
        phase = (t % LOOK_PERIOD_S) / LOOK_PERIOD_S
        travel = (1.0 - 2.0 * LOOK_PAUSE_FRACTION) / 2.0
        if phase < travel:
            p = phase / travel
            value = -LOOK_ROTATION_RAD + 2.0 * LOOK_ROTATION_RAD * (0.5 - 0.5 * np.cos(np.pi * p))
        elif phase < travel + LOOK_PAUSE_FRACTION:
            value = LOOK_ROTATION_RAD
        elif phase < 2.0 * travel + LOOK_PAUSE_FRACTION:
            p = (phase - travel - LOOK_PAUSE_FRACTION) / travel
            value = LOOK_ROTATION_RAD - 2.0 * LOOK_ROTATION_RAD * (0.5 - 0.5 * np.cos(np.pi * p))
        elif phase < 2.0 * travel + 2.0 * LOOK_PAUSE_FRACTION:
            value = -LOOK_ROTATION_RAD
        else:
            value = -LOOK_ROTATION_RAD
        result[0] = value
    elif mood == "slump":
        ease = min(1.0, t / SLUMP_EASE_S)
        ease = 0.5 - 0.5 * np.cos(np.pi * ease)
        result[1] = SLUMP_SHOULDER_SIGN * SLUMP_SHOULDER_RAD * ease
        result[2] = SLUMP_ELBOW_SIGN * SLUMP_ELBOW_RAD * ease
        result[3] = SLUMP_WRIST_PITCH_SIGN * SLUMP_WRIST_PITCH_RAD * ease
        result[5] = -SLUMP_JAW_CLOSE_RAD * ease
    elif mood == "tap":
        cycle = (TAP_COUNT - 1) * TAP_INTERVAL_S + TAP_DURATION_S + TAP_PAUSE_S
        phase = t % cycle
        for tap in range(TAP_COUNT):
            start = tap * TAP_INTERVAL_S
            if start <= phase < start + TAP_DURATION_S:
                pulse = (phase - start) / TAP_DURATION_S
                result[3] = TAP_AMPLITUDE_RAD * (0.5 - 0.5 * np.cos(2.0 * np.pi * pulse))
                break
    elif mood != "calm":
        raise ValueError(f"Unknown mood: {mood}")
    return result

# Natural home pose for the SO-100 5-DOF arm + gripper
# Home pose: arm raised clear of the table (EEF ≈ [0, -0.347, 0.202])
# The old pose [0, -1.38, 1.79, 1.34, 0, OPEN] placed the gripper directly on
# the cube, causing the 50-step physics settle to fling objects away.
HOME_QPOS = np.array([0.0, -1.8, 1.5, 0.8, 0.0, JAW_OPEN], dtype=np.float64)

JOINT_NAMES = ["Rotation (Base)", "Pitch (Shoulder)", "Elbow", "Wrist Pitch", "Wrist Roll", "Jaw (Gripper)"]

# Canonical RobotAPI object name -> colour name used by perception.py
VISION_OBJECT_NAMES = {
    "cube_1": "red_cube",
    "cube_2": "green_cube",
    "cube_3": "yellow_cube",
    "sphere": "blue_sphere",
}

# Coarse reachable envelope (meters) — first-pass safety filter before IK.
# These bounds are intentionally conservative; IK verification is the real gate.
REACHABLE_ENVELOPE = {
    "x": (-0.30, 0.30),
    "y": (-0.35, -0.05),
    "z": (0.00, 0.35),
}

# move_to position-error tolerance (m).  Generous for the current simulation;
# typical successful moves achieve 0.001–0.004 m error.
MOVE_TOLERANCE_M = 0.02

# Grasp verification: minimum upward cube displacement (m) to consider
# a pick successful via the position heuristic.
GRASP_LIFT_THRESHOLD_M = 0.025

# Side-grasp / stacking parameters
SIDE_APPROACH_M = 0.06         # standoff distance before sliding in horizontally
CORRIDOR_HALF_WIDTH_M = 0.035  # open jaws + margin, each side of the approach line
GRASP_YAW_TOL_DEG = 15.0       # max rotation of a cube relative to the jaws (measured in sim)
STACK_CLEARANCE_M = 0.008      # gap left under a cube before it is released (covers jaw tilt and IK error)
IK_LEVEL_WEIGHT = 0.08         # metres of position error traded for 1.0 of gripper tilt (axis_z)
IK_LEVEL_MAX_ERR_M = 0.004     # a level solution is accepted if it still hits the target within this
HOLD_TEST_STEPS = 150          # physics steps the lifted object must stay in the jaws
STACK_XY_TOL_M = 0.008         # a stacked cube must sit within this of the tower axis
STACK_Z_TOL_M = 0.005          # ... and within this of the expected height


class RobotAPI:
    def __init__(self, render=True, camera_width=640, camera_height=480, viewer=None):
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(f"SO-100 model scene not found at {_MODEL_PATH}")

        self.model = mujoco.MjModel.from_xml_path(_MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)

        self._site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"
        )
        # Discover manipulatable objects and register stable IDs and synonyms
        self._registered_objects = {}  # canonical_name -> {"body_id": int, "geom_id": int, "body_name": str, "geom_name": str}
        self._object_aliases = {}      # synonym -> canonical_name

        object_definitions = [
            ("cube_1", "red_cube", "cube_geom", ["cube", "cube_1", "red_cube", "red_box", "box"]),
            ("cube_2", "green_cube", "green_cube_geom", ["cube_2", "green_cube", "green_box"]),
            ("cube_3", "yellow_cube", "yellow_cube_geom", ["cube_3", "yellow_cube", "yellow_box"]),
            ("sphere", "blue_sphere", "sphere_geom", ["sphere", "sphere_1", "blue_sphere", "ball", "blue_ball"]),
        ]
        for canon, body_name, geom_name, syns in object_definitions:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            if bid != -1:
                self._registered_objects[canon] = {
                    "body_id": bid,
                    "geom_id": gid,
                    "body_name": body_name,
                    "geom_name": geom_name,
                }
                for s in syns:
                    self._object_aliases[s] = canon

        # Backward compatibility properties
        self._cube_body_id = self._registered_objects.get("cube_1", {}).get("body_id", -1)
        self._sphere_body_id = self._registered_objects.get("sphere", {}).get("body_id", -1)
        self._cube_geom_id = self._registered_objects.get("cube_1", {}).get("geom_id", -1)
        self._sphere_geom_id = self._registered_objects.get("sphere", {}).get("geom_id", -1)
        self._gripper_geom_ids = []
        for i in range(1, 5):
            fid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{i}")
            if fid != -1:
                self._gripper_geom_ids.append(fid)
            mid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{i}")
            if mid != -1:
                self._gripper_geom_ids.append(mid)

        # Reset to home configuration
        self.data.qpos[:6] = HOME_QPOS
        self.data.ctrl[:6] = HOME_QPOS
        mujoco.mj_forward(self.model, self.data)

        # Settle simulation
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

        self._holding = False
        self._held_object = None

        # Pick target source: "camera" (top-camera depth perception, default) or
        # "mujoco" (simulation ground truth). Set XAVIERCLAW_PICK_SOURCE=mujoco to opt out.
        self.pick_source = os.environ.get("XAVIERCLAW_PICK_SOURCE", "camera").strip().lower()
        self._vision_cam = None
        self._vision_perception = None
        self._vision_look_qpos = None

        if viewer is None:
            self._viewer_mode = "mujoco" if render else "none"
        else:
            self._viewer_mode = str(viewer).lower()

        if self._viewer_mode in ("foxglove", "both"):
            self._render = True
        else:
            self._render = render
        self._viewer = None
        self._running = True
        self._busy_moving = False
        self._motion_lock = threading.Lock()
        self._breath_offset = np.zeros(6, dtype=np.float64)
        self._idle_since = time.monotonic()
        self._mood = "calm"
        self._mood_from_offset = np.zeros(6, dtype=np.float64)
        self._mood_changed_at = self._idle_since
        self._mood_phase_started = self._idle_since

        # Offscreen camera renderer
        self._camera_width = camera_width
        self._camera_height = camera_height
        self._renderer = mujoco.Renderer(self.model, height=camera_height, width=camera_width)

        if self._viewer_mode in ("mujoco", "both"):
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._sync()
            # Background keep-alive loop: viewer stays responsive for Ctrl+Click perturbations
            self._sim_thread = threading.Thread(target=self._keep_alive_loop, daemon=True)
            self._sim_thread.start()
        elif self._viewer_mode in ("foxglove", "both"):
            self._sim_thread = threading.Thread(target=self._keep_alive_loop, daemon=True)
            self._sim_thread.start()

        print("[robot_api] SO-100 arm initialized and ready.")

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _viewer_alive(self) -> bool:
        if getattr(self, "_viewer_mode", None) == "mujoco":
            return self._viewer is not None and self._viewer.is_running()
        elif getattr(self, "_viewer_mode", None) in ("foxglove", "both"):
            return True
        return False

    def _sync(self):
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()
        if getattr(self, "_viewer_mode", None) in ("foxglove", "both"):
            try:
                import foxglove_bridge
                foxglove_bridge.on_sync(self)
            except Exception:
                pass

    def _keep_alive_loop(self):
        """Continuously steps physics and syncs viewer when the arm is idle,
        allowing real-time mouse dragging (Ctrl + Right-Click) and physics interactions."""
        dt = self.model.opt.timestep
        while self._running:
            with self._motion_lock:
                if not self._busy_moving and self._viewer_alive():
                    now = time.monotonic()
                    if self._holding:
                        self._breath_remove()
                        self._idle_since = now
                    else:
                        idle_elapsed = now - self._idle_since
                        if not BREATHING_ENABLED or idle_elapsed < BREATH_IDLE_DELAY_S:
                            new_offset = np.zeros(6, dtype=np.float64)
                        else:
                            fade = min(1.0, (idle_elapsed - BREATH_IDLE_DELAY_S) / BREATH_FADE_IN_S)
                            new_offset = breathing_offset(idle_elapsed - BREATH_IDLE_DELAY_S) * fade
                        mood = self._blended_mood_offset(now)
                        if not MOODS_ENABLED:
                            mood.fill(0.0)
                        combined = new_offset + mood
                        self.data.ctrl[:] += combined - self._breath_offset
                        self._breath_offset = combined
                    mujoco.mj_step(self.model, self.data)
                    self._sync()
                    time.sleep(dt)
                else:
                    if self._busy_moving or not self._viewer_alive():
                        self._idle_since = time.monotonic()
                    time.sleep(0.01)

    def _breath_remove(self):
        """Remove breathing and mood offsets from targets without replacing them."""
        if np.any(self._breath_offset):
            self.data.ctrl[:] -= self._breath_offset
            self._breath_offset.fill(0.0)

    def _blended_mood_offset(self, now):
        if not MOODS_ENABLED:
            return np.zeros(6, dtype=np.float64)
        t = max(0.0, now - self._mood_phase_started)
        target = mood_offset(self._mood, t)
        blend = min(1.0, max(0.0, (now - self._mood_changed_at) / MOOD_BLEND_S))
        blend = 0.5 - 0.5 * np.cos(np.pi * blend)
        return self._mood_from_offset * (1.0 - blend) + target * blend

    def set_mood(self, mood):
        """Set the idle mood, blending smoothly from its current offset."""
        if mood not in MOODS:
            raise ValueError(f"Mood must be one of: {', '.join(MOODS)}")
        with self._motion_lock:
            now = time.monotonic()
            self._mood_from_offset = self._blended_mood_offset(now)
            self._mood = mood
            self._mood_changed_at = now
            self._mood_phase_started = now
        return mood

    def get_mood(self):
        with self._motion_lock:
            return self._mood

    def _set_busy_and_remove_breath(self):
        """Atomically stop idle updates and restore unmodified actuator targets."""
        with self._motion_lock:
            self._busy_moving = True
            self._breath_remove()
            self._idle_since = time.monotonic()

    def _wait_physics(self, n_steps):
        """Let physics run for n_steps with the arm held still.

        Marks the arm busy so the viewer's background thread does not step the same
        MjData at the same time (two threads stepping at once crashes MuJoCo or doubles
        the simulation speed).  Always use this instead of a bare mj_step loop.
        """
        self._set_busy_and_remove_breath()
        try:
            dt = self.model.opt.timestep
            for k in range(int(n_steps)):
                mujoco.mj_step(self.model, self.data)
                if self._render and k % 3 == 0:
                    self._sync()
                    time.sleep(dt * 1.2)
        finally:
            with self._motion_lock:
                self._busy_moving = False
                self._idle_since = time.monotonic()

    def _solve_ik(self, target_pos, q_seed=None, max_iter=80, level=True):
        """Solve 5-DOF IK for the SO-100 arm to position the grasp site at target_pos.

        level=True also asks for a LEVEL gripper (approach axis horizontal).  Position-only
        IK leaves the wrist pitch free, so the gripper ended up tilted ~20 deg and a cube
        held in it was released tilted and tumbled off the tower.  The level target is a
        soft term: if the position cannot be met with a level gripper, the plain
        position-only solution is returned instead.
        Returns (q[5], position_error_m).
        """
        if level:
            q_lvl, d_lvl = self._solve_ik_core(target_pos, q_seed, max_iter, level=True)
            if d_lvl <= IK_LEVEL_MAX_ERR_M:
                return q_lvl, d_lvl
            q_pos, d_pos = self._solve_ik_core(target_pos, q_seed, max_iter, level=False)
            return (q_lvl, d_lvl) if d_lvl <= d_pos else (q_pos, d_pos)
        return self._solve_ik_core(target_pos, q_seed, max_iter, level=False)

    def _solve_ik_core(self, target_pos, q_seed, max_iter, level):
        if q_seed is None:
            theta = np.arctan2(target_pos[0], -target_pos[1])
            q = np.array([theta, -1.38, 1.79, 1.34, 0.0], dtype=np.float64)
        else:
            q = q_seed.copy()

        best_q = q.copy()
        best_dist = 1e9
        best_cost = 1e9
        n_rows = 4 if level else 3

        for _ in range(max_iter * (2 if level else 1)):
            self._ik_data.qpos[:5] = q
            mujoco.mj_forward(self.model, self._ik_data)
            curr_pos = self._ik_data.site_xpos[self._site_id]
            err = target_pos - curr_pos
            dist = float(np.linalg.norm(err))
            axis = self._ik_data.site_xmat[self._site_id].reshape(3, 3)[:, 0]   # site x axis
            tilt = float(axis[2])                                                # 0 = level

            cost = dist + (IK_LEVEL_WEIGHT * abs(tilt) if level else 0.0)
            if cost < best_cost:
                best_cost, best_dist, best_q = cost, dist, q.copy()

            if dist < 5e-4 and (not level or abs(tilt) < 0.01):
                break

            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self._site_id)
            J = jacp[:, :5]
            e = err
            if level:
                d_tilt = np.cross(jacr[:, :5].T, axis)[:, 2]          # d(axis_z)/dq
                J = np.vstack([J, IK_LEVEL_WEIGHT * d_tilt])
                e = np.append(err, IK_LEVEL_WEIGHT * (0.0 - tilt))

            lambda_val = 1e-4 if dist < 0.02 else 1e-3
            dq = J.T @ np.linalg.inv(J @ J.T + lambda_val * np.eye(n_rows)) @ e
            q += np.clip(dq * 0.4, -0.1, 0.1)

            for j in range(5):
                q[j] = np.clip(
                    q[j], self.model.jnt_range[j][0], self.model.jnt_range[j][1]
                )

        return best_q, best_dist  # return achieved IK distance too

    def _step_to_ctrl(self, target_ctrl, steps=100, settle_steps=80):
        """Smoothly interpolate actuator targets over `steps` simulation steps,
        then settle for `settle_steps` to allow physical actuators to reach target."""
        self._set_busy_and_remove_breath()
        try:
            start_ctrl = self.data.ctrl.copy()
            dt = self.model.opt.timestep

            for s in range(steps):
                alpha = (s + 1) / steps
                self.data.ctrl[:] = (1 - alpha) * start_ctrl + alpha * target_ctrl
                mujoco.mj_step(self.model, self.data)

                if self._render and s % 2 == 0:
                    self._sync()
                    time.sleep(dt * 1.2)

            for s in range(settle_steps):
                mujoco.mj_step(self.model, self.data)
                if self._render and s % 3 == 0:
                    self._sync()
                    time.sleep(dt * 1.2)
        finally:
            with self._motion_lock:
                self._busy_moving = False
                self._idle_since = time.monotonic()

    # ------------------------------------------------------------------ #
    # Phase 1 — Structured result contract
    # ------------------------------------------------------------------ #

    @staticmethod
    def _make_result(action, result=None, error_code=None, error_message=None):
        """Build the standard structured result dictionary.

        Success:  _make_result("move_to", result={...})
        Failure:  _make_result("move_to", error_code="IK_FAILED", error_message="...")
        """
        success = error_code is None
        return {
            "success": success,
            "action": action,
            "result": result,
            "error": None if success else {"code": error_code, "message": error_message},
        }

    # ------------------------------------------------------------------ #
    # Phase 2 — Physical safety validation (RobotAPI is final authority)
    # ------------------------------------------------------------------ #

    def _validate_target(self, x, y, z):
        """Validate that (x, y, z) is physically reachable.

        Steps:
          1. Numeric type check.
          2. Coarse envelope check (fast rejection).
          3. IK solve and residual check (physical reachability).

        Returns:
            (ok: bool, error_code: str | None, error_message: str | None,
             ik_dist: float | None)
        """
        # 1. Type check
        try:
            x, y, z = float(x), float(y), float(z)
        except (TypeError, ValueError):
            return False, "INVALID_ARGUMENT", "Coordinates must be numeric.", None

        # 2. Coarse envelope
        (x_min, x_max) = REACHABLE_ENVELOPE["x"]
        (y_min, y_max) = REACHABLE_ENVELOPE["y"]
        (z_min, z_max) = REACHABLE_ENVELOPE["z"]

        if not (x_min <= x <= x_max):
            return (False, "OUT_OF_BOUNDS",
                    f"X={x:+.3f}m is outside reachable envelope [{x_min:.2f}, {x_max:.2f}]m.", None)
        if not (y_min <= y <= y_max):
            return (False, "OUT_OF_BOUNDS",
                    f"Y={y:+.3f}m is outside reachable envelope [{y_min:.2f}, {y_max:.2f}]m.", None)
        if not (z_min <= z <= z_max):
            return (False, "OUT_OF_BOUNDS",
                    f"Z={z:+.3f}m is outside reachable envelope [{z_min:.2f}, {z_max:.2f}]m.", None)

        # 3. IK reachability probe (uses the separate _ik_data to avoid disturbing live data)
        target_pos = np.array([x, y, z], dtype=np.float64)
        _, ik_dist = self._solve_ik(target_pos, q_seed=self.data.ctrl[:5].copy())

        if ik_dist > MOVE_TOLERANCE_M:
            return (False, "NOT_REACHABLE",
                    f"Target [{x:.3f}, {y:.3f}, {z:.3f}] is not reachable "
                    f"(IK residual {ik_dist*100:.1f} cm > tolerance {MOVE_TOLERANCE_M*100:.0f} cm).",
                    ik_dist)

        return True, None, None, ik_dist

    # ------------------------------------------------------------------ #
    # Object Resolution & Physical Verification Helpers
    # ------------------------------------------------------------------ #

    def _resolve_object_target(self, target):
        """Resolve a target name to (canonical_name, body_id).

        Recognizes natural synonyms such as:
          - 'cube_1', 'cube', 'red_cube', 'red_box', 'box' -> ('cube_1', body_id)
          - 'cube_2', 'green_cube', 'green_box' -> ('cube_2', body_id)
          - 'cube_3', 'yellow_cube', 'yellow_box' -> ('cube_3', body_id)
          - 'sphere', 'blue_sphere', 'ball', 'blue_ball' -> ('sphere', body_id)

        Returns:
            (canonical_name, body_id) if recognized and body exists in simulation.
            (None, -1) if unknown or if the body is not present in the model.
        """
        if not target:
            target_norm = "cube"
        else:
            target_norm = str(target).strip().lower().replace("-", " ")
            target_norm = "_".join(target_norm.split())

        canon = self._object_aliases.get(target_norm)
        if canon and canon in self._registered_objects:
            return canon, self._registered_objects[canon]["body_id"]

        for c, info in self._registered_objects.items():
            if target_norm == info["body_name"] or target_norm == c:
                return c, info["body_id"]

        return None, -1

    def _has_gripper_contact(self, obj_name: str) -> bool:
        """Check if any contact pair in MuJoCo currently exists between gripper pads and the object."""
        canon, _ = self._resolve_object_target(obj_name)
        if not canon or canon not in self._registered_objects:
            return False
        target_geom = self._registered_objects[canon]["geom_id"]
        if target_geom == -1:
            return False
        gripper_geoms = set(self._gripper_geom_ids)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == target_geom and c.geom2 in gripper_geoms) or \
               (c.geom2 == target_geom and c.geom1 in gripper_geoms):
                return True
        return False

    def _verify_and_update_holding(self) -> bool:
        """Physically verify whether the robot is actually holding an object.

        Rules:
        - Holding state is NEVER inferred merely from issued commands.
        - If the robot was recorded as holding an object, verify its live physical relation:
          1. Object body must still exist in simulation.
          2. Distance from grasp site to object center must be within grasp envelope (<= 0.045m).
          3. If the gripper has been opened (openness > 0.4) and the object has separated or
             fallen to the floor below the gripper, holding is set to False.
          4. If the gripper is open (openness > 0.4) and no gripper contact exists,
             holding is set to False.
        """
        if not self._holding or not self._held_object:
            self._holding = False
            self._held_object = None
            return False

        obj_name, obj_body_id = self._resolve_object_target(self._held_object)
        if obj_body_id == -1 or obj_name is None:
            self._holding = False
            self._held_object = None
            return False

        eef_pos = self.data.site_xpos[self._site_id]
        obj_pos = self.data.xpos[obj_body_id]
        dist = float(np.linalg.norm(eef_pos - obj_pos))

        jaw_pos = float(self.data.qpos[5])
        openness = float(np.clip((jaw_pos - JAW_CLOSED) / (JAW_OPEN - JAW_CLOSED), 0.0, 1.0))

        # 1. If distance from grasp site exceeds threshold, object has physically separated/fallen
        if dist > 0.045:
            self._holding = False
            self._held_object = None
            return False

        # 2. If gripper is open (openness > 0.4) and object has fallen below the grasp site
        if openness > 0.4 and (eef_pos[2] - obj_pos[2] > 0.025 or obj_pos[2] <= 0.02):
            self._holding = False
            self._held_object = None
            return False

        # 3. If gripper is open (openness > 0.4) and no gripper contact exists
        if openness > 0.4 and not self._has_gripper_contact(obj_name):
            self._holding = False
            self._held_object = None
            return False

        return True

    def _is_in_workspace(self, pos: np.ndarray) -> bool:
        """Check if [x, y, z] is within the reachable workspace envelope."""
        return bool(
            REACHABLE_ENVELOPE["x"][0] <= pos[0] <= REACHABLE_ENVELOPE["x"][1] and
            REACHABLE_ENVELOPE["y"][0] <= pos[1] <= REACHABLE_ENVELOPE["y"][1] and
            REACHABLE_ENVELOPE["z"][0] <= pos[2] <= REACHABLE_ENVELOPE["z"][1]
        )

    # ------------------------------------------------------------------ #
    # Public Robot API — Debugging / telemetry
    # ------------------------------------------------------------------ #

    def get_state(self):
        """Return a structured dictionary of live simulation telemetry (debug/full)."""
        self._verify_and_update_holding()
        cube_pos = self.data.xpos[self._cube_body_id].copy() if self._cube_body_id != -1 else np.zeros(3)
        cube_vel = self.data.cvel[self._cube_body_id].copy() if self._cube_body_id != -1 else np.zeros(6)
        eef_pos = self.data.site_xpos[self._site_id].copy()
        joint_qpos = self.data.qpos[:6].tolist()
        jaw_pos = float(self.data.qpos[5])
        openness = float(np.clip((jaw_pos - JAW_CLOSED) / (JAW_OPEN - JAW_CLOSED), 0.0, 1.0))

        dist_to_cube = float(np.linalg.norm(eef_pos - cube_pos))

        objects_telemetry = {}
        for canon, info in self._registered_objects.items():
            bid = info["body_id"]
            if bid != -1:
                o_pos = self.data.xpos[bid].copy()
                objects_telemetry[canon] = {
                    "position": {
                        "x": float(o_pos[0]),
                        "y": float(o_pos[1]),
                        "z": float(o_pos[2]),
                    },
                    "dist_to_eef": float(np.linalg.norm(eef_pos - o_pos)),
                    "in_workspace": self._is_in_workspace(o_pos),
                    "holding": bool(self._holding and self._held_object == canon),
                }

        st = {
            "holding": self._holding,
            "held_object": self._held_object if self._holding else None,
            "holding_cube": bool(self._holding and str(self._held_object).startswith("cube")),
            "dist_to_cube": dist_to_cube,
            "eef_position": {
                "x": float(eef_pos[0]),
                "y": float(eef_pos[1]),
                "z": float(eef_pos[2]),
            },
            "cube_position": {
                "x": float(cube_pos[0]),
                "y": float(cube_pos[1]),
                "z": float(cube_pos[2]),
            },
            "cube_in_workspace": self._is_in_workspace(cube_pos),
            "gripper": {
                "openness": openness,
                "raw_rad": jaw_pos,
                "is_closed": bool(openness < 0.15),
            },
            "joints_rad": dict(zip(JOINT_NAMES, joint_qpos)),
            "sim_time": float(self.data.time),
            "objects": objects_telemetry,
        }

        if self._sphere_body_id != -1:
            sphere_pos = self.data.xpos[self._sphere_body_id].copy()
            st["sphere_position"] = {
                "x": float(sphere_pos[0]),
                "y": float(sphere_pos[1]),
                "z": float(sphere_pos[2]),
            }
            st["dist_to_sphere"] = float(np.linalg.norm(eef_pos - sphere_pos))
            st["sphere_in_workspace"] = self._is_in_workspace(sphere_pos)
            st["holding_sphere"] = bool(self._holding and self._held_object == "sphere")

        return st

    def get_semantic_state(self):
        """Return a concise semantic state suitable for the LLM.

        Intentionally avoids joint angles, sim_time, and other fields that
        the LLM does not need and that waste context budget.
        """
        self._verify_and_update_holding()
        eef = self.data.site_xpos[self._site_id].copy()
        cube = self.data.xpos[self._cube_body_id].copy() if self._cube_body_id != -1 else np.zeros(3)
        jaw_pos = float(self.data.qpos[5])
        openness = float(np.clip((jaw_pos - JAW_CLOSED) / (JAW_OPEN - JAW_CLOSED), 0.0, 1.0))

        gripper_label = "open" if openness > 0.5 else "closed"
        robot_label = "holding" if self._holding else "ready"

        objects_sem = {}
        for canon, info in self._registered_objects.items():
            bid = info["body_id"]
            if bid != -1:
                o_pos = self.data.xpos[bid].copy()
                objects_sem[canon] = {
                    "position": [round(float(o_pos[0]), 4), round(float(o_pos[1]), 4), round(float(o_pos[2]), 4)],
                    "in_workspace": self._is_in_workspace(o_pos),
                }

        sem = {
            "robot": robot_label,
            "gripper": gripper_label,
            "holding": self._holding,
            "held_object": self._held_object if self._holding else None,
            "eef": [round(float(eef[0]), 4), round(float(eef[1]), 4), round(float(eef[2]), 4)],
            "objects": objects_sem,
            "cube": [round(float(cube[0]), 4), round(float(cube[1]), 4), round(float(cube[2]), 4)],
            "cube_in_workspace": self._is_in_workspace(cube),
        }
        if self._sphere_body_id != -1:
            sphere = self.data.xpos[self._sphere_body_id].copy()
            sem["sphere"] = [round(float(sphere[0]), 4), round(float(sphere[1]), 4), round(float(sphere[2]), 4)]
            sem["sphere_in_workspace"] = self._is_in_workspace(sphere)
            sem["sphere_dist_to_robot"] = round(float(np.linalg.norm(eef - sphere)), 4)

        return sem

    def print_info(self):
        """Display cleanly formatted simulation telemetry."""
        st = self.get_state()
        eef = st["eef_position"]
        cube = st["cube_position"]
        grip = st["gripper"]

        print("\n" + "=" * 50)
        print("           SIMULATION TELEMETRY")
        print("=" * 50)
        print(f" Sim Time:       {st['sim_time']:.2f} s")
        print(f" Holding Cube:   {'[YES]' if st['holding_cube'] else '[NO]'}")
        print(f" End-Effector:   X: {eef['x']:+.4f} m | Y: {eef['y']:+.4f} m | Z: {eef['z']:+.4f} m")
        print(f" Cube Position:  X: {cube['x']:+.4f} m | Y: {cube['y']:+.4f} m | Z: {cube['z']:+.4f} m")
        print(f" Distance (EEF): {st['dist_to_cube']*100:.2f} cm")
        if "sphere_position" in st:
            sph = st["sphere_position"]
            print(f" Sphere Position:X: {sph['x']:+.4f} m | Y: {sph['y']:+.4f} m | Z: {sph['z']:+.4f} m")
            print(f" Dist to Sphere: {st['dist_to_sphere']*100:.2f} cm")
        print(f" Gripper State:  {grip['openness']*100:.1f}% Open (Jaw: {grip['raw_rad']:.3f} rad)")
        print("\n Joint Positions:")
        for name, rad in st["joints_rad"].items():
            deg = np.rad2deg(rad)
            print(f"   • {name:<18}: {rad:+.3f} rad ({deg:+.1f}°)")
        print("=" * 50 + "\n")

    def capture_image(self, camera_name="wrist_camera"):
        """Capture an RGB array from the wrist camera."""
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render()

    def save_camera_image(self, filepath="wrist_camera_view.png", camera_name="wrist_camera"):
        """Capture and save an image snapshot to disk."""
        img_arr = self.capture_image(camera_name)
        img = Image.fromarray(img_arr)
        img.save(filepath)
        print(f"[robot_api] Camera snapshot saved to: {filepath}")
        return filepath

    # ------------------------------------------------------------------ #
    # Public Robot API — Physical actions (structured results)
    # ------------------------------------------------------------------ #

    def move_to(self, x, y, z, steps=80):
        """Move the end-effector (grasp site) to an absolute [x, y, z] target.

        Phase 2: validates via _validate_target (safety cannot be bypassed).
        Phase 3: verifies actual EEF position after execution and returns
                 position_error in the structured result.
        """
        # Phase 2 — physical safety validation
        ok, err_code, err_msg, _ = self._validate_target(x, y, z)
        if not ok:
            return self._make_result("move_to", error_code=err_code, error_message=err_msg)

        target_pos = np.array([x, y, z], dtype=np.float64)

        # Solve IK using the current control state as warm-start seed
        target_q5, _ = self._solve_ik(target_pos, q_seed=self.data.ctrl[:5].copy())

        target_ctrl = self.data.ctrl.copy()
        target_ctrl[:5] = target_q5
        self._step_to_ctrl(target_ctrl, steps=steps)

        # Phase 3 — verify achieved EEF position after motion
        actual_pos = self.data.site_xpos[self._site_id].copy()
        position_error = float(np.linalg.norm(actual_pos - target_pos))

        result_detail = {
            "requested": [round(x, 4), round(y, 4), round(z, 4)],
            "actual": [round(float(actual_pos[0]), 4),
                       round(float(actual_pos[1]), 4),
                       round(float(actual_pos[2]), 4)],
            "position_error": round(position_error, 4),
        }

        if position_error > MOVE_TOLERANCE_M:
            print(f"[robot_api] move_to: position error {position_error*100:.1f} cm exceeds tolerance.")
            return self._make_result(
                "move_to",
                result=result_detail,
                error_code="IK_FAILED",
                error_message=f"Target could not be reached within tolerance "
                              f"({position_error*100:.1f} cm > {MOVE_TOLERANCE_M*100:.0f} cm).",
            )

        # After motion, verify whether held object is still physically held
        self._verify_and_update_holding()

        return self._make_result("move_to", result=result_detail)

    def gripper(self, value, steps=60):
        """Set gripper openness: 0.0 = fully open, 1.0 = fully closed.

        Returns a structured result with the commanded and actual jaw openness.
        Gripper state (is_closed) reflects physical jaw position, NOT holding state.
        Holding state is physically verified after jaw actuation.
        """
        try:
            val = float(value)
        except (TypeError, ValueError):
            return self._make_result(
                "gripper",
                error_code="INVALID_ARGUMENT",
                error_message=f"Gripper value must be a number 0.0–1.0, got {value!r}.",
            )

        if not (0.0 <= val <= 1.0):
            return self._make_result(
                "gripper",
                error_code="INVALID_ARGUMENT",
                error_message=f"Gripper value {val} is outside valid range [0.0, 1.0].",
            )

        jaw_target = (1.0 - val) * JAW_OPEN + val * JAW_CLOSED

        target_ctrl = self.data.ctrl.copy()
        target_ctrl[5] = jaw_target
        self._step_to_ctrl(target_ctrl, steps=steps)

        jaw_pos = float(self.data.qpos[5])
        openness = float(np.clip((jaw_pos - JAW_CLOSED) / (JAW_OPEN - JAW_CLOSED), 0.0, 1.0))
        is_closed = bool(openness < 0.15)

        # Physical reality check: opening gripper does NOT set holding=False automatically,
        # but if the object physically falls away or loses contact, holding becomes False.
        self._verify_and_update_holding()

        return self._make_result("gripper", result={
            "commanded": round(val, 4),
            "openness": round(openness, 4),
            "is_closed": is_closed,
            "holding": self._holding,
            "held_object": self._held_object if self._holding else None,
        })

    # ------------------------------------------------------------------ #
    # Top-camera depth perception (pick target localisation)
    # ------------------------------------------------------------------ #

    def _init_vision(self):
        """Create the top-camera RGB-D perception pipeline on first use."""
        if self._vision_perception is not None:
            return
        from perception import TopCameraPerception
        from sim_camera import SimTopCamera

        tools_dir = os.path.join(_PROJECT_ROOT, "tools")
        with open(os.path.join(tools_dir, "look_pose.json"), "r", encoding="utf-8") as fh:
            self._vision_look_qpos = json.load(fh)["qpos"]
        self._vision_cam = SimTopCamera(self.model, self.data, depth_noise_sigma=0.0)
        self._vision_perception = TopCameraPerception()

    def _observe_scene_by_camera(self):
        """One top RGB-D camera observation of every visible object.

        Folds the arm into the look pose (a compact Z shape above its base with
        the jaws pointing down, clear of the table and the camera view), grabs
        RGB + depth, calibrates with the AprilTags and detects objects by colour.
        Object positions are NOT read from the MuJoCo physics state here.

        Returns (dict canon -> xyz ndarray | None, error_code | None, error_message | None).
        """
        try:
            self._init_vision()
            from vision_state import observe
            obs = observe(self, self._vision_cam, self._vision_perception, self._vision_look_qpos)
        except Exception as exc:
            obs = {"success": False, "error": {
                "code": "PERCEPTION_FAILED", "message": f"Top-camera perception failed: {exc}"}}
        finally:
            # The look pose is a folded Z above the base: return home so the
            # arm's local IK solver starts the grasp from its normal configuration.
            try:
                self.reset_home(steps=120)
            except Exception:
                pass
        if not obs.get("success"):
            err = obs.get("error") or {}
            return None, err.get("code", "PERCEPTION_FAILED"), err.get(
                "message", "Top-camera perception failed."
            )
        positions = {}
        objects = obs.get("objects") or {}
        for canon, vision_name in VISION_OBJECT_NAMES.items():
            info = objects.get(vision_name) or {}
            xyz = info.get("xyz")
            if info.get("visible") and xyz is not None:
                positions[canon] = np.asarray(xyz, dtype=np.float64)
        return positions, None, None

    def _locate_object_by_camera(self, canon):
        """Find an object's centre in robot coordinates from the top RGB-D camera.

        Returns (xyz ndarray | None, error_code | None, error_message | None).
        """
        vision_name = VISION_OBJECT_NAMES.get(canon)
        if vision_name is None:
            return None, "OBJECT_NOT_FOUND", f"No camera perception class for '{canon}'."
        positions, code, msg = self._observe_scene_by_camera()
        if positions is None:
            return None, code, msg
        xyz = positions.get(canon)
        if xyz is None:
            return None, "OBJECT_NOT_FOUND", f"Top camera cannot see '{vision_name}'."
        return xyz, None, None

    def _scene_pos(self, canon, positions=None):
        """Position of an object: from the camera scene if given, else simulation state."""
        if positions is not None and canon in positions:
            return np.asarray(positions[canon], dtype=np.float64)
        return self.data.xpos[self._registered_objects[canon]["body_id"]].copy()

    def pick(self, target="cube", approach_dist=0.06, hover_height=0.08, steps=80,
             camera_position=None):
        """Pick up an object (cube or sphere) with a horizontal side approach.

        HIGH-LEVEL DETERMINISTIC SKILL.  The LLM calls pick(); all motion
        sequencing (open → approach → slide-in → settle → close → lift)
        happens deterministically here.

        Target coordinates come from the top depth camera: the arm moves to the
        look pose, the AprilTags calibrate the camera, and the object is detected
        by colour + depth.  Set XAVIERCLAW_PICK_SOURCE=mujoco to use the old
        simulation-state coordinates instead.

        Preconditions:
          - Not already holding an object.
          - Target object must exist in simulation (no silent fallback).
        Verification:
          - Uses position heuristic for grasp verification (not force sensing).
          - Sets holding=True only after lift test confirms the object rose.
        """
        # Precondition: must not already be holding
        self._verify_and_update_holding()
        if self._holding:
            held = self._held_object or "an object"
            return self._make_result(
                "pick",
                error_code="INVALID_STATE",
                error_message=f"Robot is already holding {held}.",
            )

        obj_name, obj_body_id = self._resolve_object_target(target)
        if obj_name is None or obj_body_id == -1:
            return self._make_result(
                "pick",
                error_code="OBJECT_NOT_FOUND",
                error_message=f"Target object '{target}' not found in simulation.",
            )

        ok, pf_code, pf_msg = self._grasp_preflight(obj_name, approach_dist=approach_dist)
        if not ok:
            return self._make_result("pick", error_code=pf_code, error_message=pf_msg)

        if self.pick_source == "mujoco":
            target_source = "mujoco"
            obj_pos = self.data.xpos[obj_body_id].copy()
        elif camera_position is not None:
            target_source = "camera_snapshot"
            obj_pos = np.asarray(camera_position, dtype=np.float64).reshape(-1)
            if obj_pos.size < 3 or not np.all(np.isfinite(obj_pos[:3])):
                return self._make_result(
                    "pick", error_code="INVALID_ARGUMENT",
                    error_message="camera_position must contain three finite coordinates.",
                )
            obj_pos = obj_pos[:3].copy()
        else:
            target_source = "camera"
            obj_pos, v_code, v_msg = self._locate_object_by_camera(obj_name)
            if obj_pos is None:
                return self._make_result("pick", error_code=v_code, error_message=v_msg)
        x, y, z = float(obj_pos[0]), float(obj_pos[1]), float(obj_pos[2])

        # Direction vector from arm base (origin) toward the object, XY only
        vec = np.array([x, y, 0.0])
        dist = np.linalg.norm(vec)
        if dist < 1e-6:
            approach_dir = np.array([0.0, -1.0, 0.0])
        else:
            approach_dir = vec / dist   # unit vector toward object

        # Standoff position: object height, approach_dist further away from the arm
        sx = x - approach_dir[0] * approach_dist
        sy = y - approach_dir[1] * approach_dist

        print(f"[robot_api] Picking {obj_name} at ({x:+.3f}, {y:+.3f}, {z:+.3f}) "
              f"[target from {target_source}]")
        target_xyz = [round(x, 4), round(y, 4), round(z, 4)]
        print(f"[robot_api] Side-approach standoff: ({sx:+.3f}, {sy:+.3f}, {z:+.3f})")

        # Record object Z before lifting (for grasp heuristic)
        obj_z_before = float(self.data.xpos[obj_body_id][2])

        # 1. Open gripper
        self.gripper(0.0, steps=40)

        # 2. Move to standoff at object height
        print(f"[robot_api] Moving to side standoff...")
        self.move_to(sx, sy, z, steps=steps)

        # 3. Slide in horizontally
        print(f"[robot_api] Sliding in horizontally to {obj_name}...")
        self.move_to(x, y, z, steps=steps)

        # 4. Settle
        print("[robot_api] Settling...")
        self._set_busy_and_remove_breath()
        try:
            settle_steps = 120
            dt = self.model.opt.timestep
            for s in range(settle_steps):
                mujoco.mj_step(self.model, self.data)
                if self._render and s % 3 == 0:
                    self._sync()
                    time.sleep(dt * 1.5)
        finally:
            with self._motion_lock:
                self._busy_moving = False
                self._idle_since = time.monotonic()

        # 5. Close gripper
        print("[robot_api] Closing gripper...")
        self.gripper(1.0, steps=80)

        # 6. Grip dwell — 0.5 s before lifting
        print("[robot_api] Holding grip (0.5 s)...")
        self._set_busy_and_remove_breath()
        try:
            dwell_steps = int(0.5 / self.model.opt.timestep)
            dt = self.model.opt.timestep
            for s in range(dwell_steps):
                mujoco.mj_step(self.model, self.data)
                if self._render and s % 3 == 0:
                    self._sync()
                    time.sleep(dt)
        finally:
            with self._motion_lock:
                self._busy_moving = False
                self._idle_since = time.monotonic()

        # 7. Lift straight up
        print("[robot_api] Lifting...")
        self.move_to(x, y, z + hover_height, steps=steps)

        # Phase 4 — Position-heuristic grasp verification
        # Check whether the object actually rose with the arm.
        # Hold test: let the lifted object hang in the jaws for a moment; a weak grasp
        # (e.g. a cube pinched by its corners) lets go here instead of during the carry.
        self._wait_physics(HOLD_TEST_STEPS)
        obj_z_after = float(self.data.xpos[obj_body_id][2])
        obj_z_delta = obj_z_after - obj_z_before
        still_in_jaws = float(np.linalg.norm(
            self.data.xpos[obj_body_id] - self.data.site_xpos[self._site_id])) <= 0.045
        grasp_verified = obj_z_delta >= GRASP_LIFT_THRESHOLD_M and still_in_jaws

        print(f"[robot_api] {obj_name.capitalize()} Z: before={obj_z_before:.4f} after={obj_z_after:.4f} "
              f"delta={obj_z_delta:.4f} verified={grasp_verified}")

        grasp_verification = {
            "method": "position_heuristic",
            "verified": grasp_verified,
            "object": obj_name,
            "object_z_before": round(obj_z_before, 4),
            "object_z_after": round(obj_z_after, 4),
            "object_z_delta": round(obj_z_delta, 4),
            "threshold": GRASP_LIFT_THRESHOLD_M,
        }

        if not grasp_verified:
            # The gripper closed but the object didn't move with it — grasp failed.
            self._holding = False
            self._held_object = None
            return self._make_result(
                "pick",
                result={
                    "holding": False,
                    "object": obj_name,
                    "target_source": target_source,
                    "target_xyz": target_xyz,
                    "grasp_verification": grasp_verification,
                },
                error_code="EXECUTION_FAILED",
                error_message=f"{obj_name.capitalize()} did not move with the gripper during the lift.",
            )

        # Grasp verified — authoritative holding state set here, NOT in gripper()
        self._holding = True
        self._held_object = obj_name
        return self._make_result("pick", result={
            "holding": True,
            "object": obj_name,
            "target_source": target_source,
            "target_xyz": target_xyz,
            "grasp_verification": grasp_verification,
        })

    def place(self, x, y, z, hover_height=0.08, steps=80):
        """Place held object at target [x, y, z] position.

        Preconditions:
          - Must be holding an object (verified physically).
        """
        # Precondition — must be holding
        self._verify_and_update_holding()
        if not self._holding:
            return self._make_result(
                "place",
                error_code="NOT_HOLDING",
                error_message="Cannot place because the robot is not holding an object.",
            )

        # Validate target via RobotAPI safety check
        ok, err_code, err_msg, _ = self._validate_target(x, y, z + hover_height)
        if not ok:
            return self._make_result("place", error_code=err_code, error_message=err_msg)

        held_obj = self._held_object or "cube"
        obj_name, obj_id = self._resolve_object_target(held_obj)
        if obj_id == -1 or obj_name is None:
            return self._make_result(
                "place",
                error_code="OBJECT_NOT_FOUND",
                error_message=f"Held object '{held_obj}' not found in simulation.",
            )

        # The object centre is not at the gripper site: measure the live offset and
        # move the SITE so that the OBJECT CENTRE ends up at (x, y, z).
        off = self.data.xpos[obj_id] - self.data.site_xpos[self._site_id]
        sx, sy, sz = float(x - off[0]), float(y - off[1]), float(z - off[2])

        print(f"[robot_api] Placing {held_obj} at ({x:+.3f}, {y:+.3f}, {z:+.3f})...")
        self.move_to(sx, sy, sz + hover_height, steps=steps)
        self.move_to(sx, sy, sz, steps=steps)
        self.gripper(0.0, steps=50)   # Open gripper — release
        self._holding = False          # Authoritative: object released
        self._held_object = None
        self.move_to(sx, sy, sz + hover_height, steps=steps)

        # Measure actual object position after release
        obj_pos = self.data.xpos[obj_id].copy()
        target_pos = np.array([x, y, z], dtype=np.float64)
        target_error = float(np.linalg.norm(obj_pos - target_pos))

        return self._make_result("place", result={
            "released": True,
            "object": held_obj,
            "position": [round(float(obj_pos[0]), 4),
                         round(float(obj_pos[1]), 4),
                         round(float(obj_pos[2]), 4)],
            "target_error": round(target_error, 4),
        })

    # ------------------------------------------------------------------ #
    # Stacking — deterministic side-grasp skills (stack / build_tower)
    # ------------------------------------------------------------------ #
    # The LLM only chooses WHAT to stack.  Everything numeric (heights, in-hand
    # offset, approach corridor, verification) is computed here from live state.

    def _object_dims(self, name):
        """Half-sizes (hx, hy, hz) of a registered object, read from its collision geometry.

        Nothing is hard-coded: a box returns its half extents, a sphere its radius.
        (With a real depth camera the same number comes from the object's top-surface
        z when it rests on the table: height = z_top, half = z_top / 2.)
        """
        canon, _ = self._resolve_object_target(name)
        gid = self._registered_objects[canon]["geom_id"]
        size = np.array(self.model.geom_size[gid], dtype=np.float64)
        if int(self.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
            return {"shape": "box", "half": size[:3].copy()}
        return {"shape": "sphere", "half": np.array([size[0]] * 3)}

    def _object_yaw_deg(self, body_id):
        """Yaw of a box about world Z, folded to [-45, 45] (a cube repeats every 90 deg)."""
        R = self.data.xmat[body_id].reshape(3, 3)
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        return float(((yaw + 45.0) % 90.0) - 45.0)

    def _object_on_top_of(self, name, positions=None):
        """Name of an object resting on top of `name`, or None.

        `positions` (camera scene) is used when given; otherwise simulation state.
        """
        canon, bid = self._resolve_object_target(name)
        h = self._object_dims(canon)["half"][2]
        base = self._scene_pos(canon, positions)
        for other, info in self._registered_objects.items():
            if other == canon:
                continue
            if positions is not None and other not in positions:
                continue
            p = self._scene_pos(other, positions)
            ho = self._object_dims(other)["half"][2]
            if np.linalg.norm(p[:2] - base[:2]) < STACK_XY_TOL_M * 2.5 and (p[2] - base[2]) > (h + 0.5 * ho):
                return other
        return None

    def _objects_below(self, name, positions=None):
        """Names of the objects forming the tower under `name` (same x,y, lower z)."""
        canon, bid = self._resolve_object_target(name)
        base = self._scene_pos(canon, positions)
        below = set()
        for other, info in self._registered_objects.items():
            if other == canon:
                continue
            if positions is not None and other not in positions:
                continue
            p = self._scene_pos(other, positions)
            if np.linalg.norm(p[:2] - base[:2]) < STACK_XY_TOL_M * 2.5 and p[2] < base[2] - 0.01:
                below.add(other)
        return below

    def _corridor_blockers(self, center_xy, ignore, approach_dist=0.06, positions=None):
        """Objects standing in the side-approach corridor of a grasp or a placement.

        The corridor is the strip between the arm base and `center_xy`, as wide as the
        open jaws.  Anything inside it would be hit by the jaws on the way in.
        """
        center_xy = np.asarray(center_xy, dtype=np.float64)[:2]
        n = np.linalg.norm(center_xy)
        direction = center_xy / n if n > 1e-6 else np.array([0.0, -1.0])
        perp = np.array([-direction[1], direction[0]])
        blockers = []
        for other, info in self._registered_objects.items():
            if other in ignore:
                continue
            if positions is not None and other not in positions:
                continue
            p = self._scene_pos(other, positions)
            v = p[:2] - center_xy
            along = float(v @ direction)
            lateral = abs(float(v @ perp))
            half = float(np.max(self._object_dims(other)["half"][:2]))
            if -(approach_dist + 0.03) <= along <= 0.03 and lateral < CORRIDOR_HALF_WIDTH_M + half:
                blockers.append(other)
        return blockers

    def _grasp_preflight(self, canon, approach_dist=0.06):
        """Check, BEFORE moving, that a side grasp of `canon` can work.

        Returns (ok, error_code, error_message).
        """
        bid = self._registered_objects[canon]["body_id"]
        pos = self.data.xpos[bid].copy()

        blockers = self._corridor_blockers(pos[:2], ignore={canon}, approach_dist=approach_dist)
        if blockers:
            return (False, "BLOCKED_PATH",
                    f"{blockers[0]} is in the way of the side approach to {canon}. "
                    f"Pick or move {blockers[0]} first.")

        covered = self._object_on_top_of(canon)
        if covered:
            return False, "OBJECT_COVERED", f"{covered} is resting on {canon}."

        if self._object_dims(canon)["shape"] == "box":
            q, _ = self._solve_ik(pos.copy())          # pan joint angle at the grasp point
            pan_deg = float(np.degrees(q[0]))
            yaw_deg = self._object_yaw_deg(bid)
            mis = abs(((yaw_deg - pan_deg + 45.0) % 90.0) - 45.0)
            if mis > GRASP_YAW_TOL_DEG:
                return (False, "MISALIGNED_GRASP",
                        f"{canon} is rotated {mis:.0f} deg relative to the jaws "
                        f"(max {GRASP_YAW_TOL_DEG:.0f}). The jaws would catch its corners.")

        direction = np.array([pos[0], pos[1], 0.0])
        n = np.linalg.norm(direction)
        direction = direction / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])
        for pt in (pos - direction * approach_dist, pos, pos + np.array([0, 0, 0.08])):
            ok, code, msg, _ = self._validate_target(*pt)
            if not ok:
                return False, code, f"Side grasp of {canon}: {msg}"
        return True, None, None

    def _side_release(self, goal_center, off, steps=80):
        """Carry the held object to `goal_center` and release it by sliding in from the side.

        goal_center : where the OBJECT CENTRE must end up.
        off         : live offset (object centre - gripper site) measured after the grasp.
        Returns (ok, step_name, move_result).
        """
        site_goal = np.asarray(goal_center, dtype=np.float64) - off
        d = np.array([goal_center[0], goal_center[1]], dtype=np.float64)
        n = np.linalg.norm(d)
        d = d / n if n > 1e-6 else np.array([0.0, -1.0])
        standoff = site_goal.copy()
        standoff[:2] -= d * SIDE_APPROACH_M
        carry_z = max(float(self.data.site_xpos[self._site_id][2]), float(site_goal[2]) + 0.05)

        # Slow moves while a cube hangs in the jaws: fast swings fling it out.
        plan = [
            ("carry", (standoff[0], standoff[1], carry_z), steps * 3),
            ("descend", (standoff[0], standoff[1], site_goal[2]), steps * 3),
            ("slide_in", tuple(site_goal), steps * 2),
        ]
        for step_name, pt, n_steps in plan:
            res = self.move_to(*pt, steps=n_steps)
            if not res["success"]:
                return False, step_name, res
            if not self._verify_and_update_holding():
                return False, step_name, self._make_result(
                    "move_to", error_code="GRASP_LOST",
                    error_message="The object slipped out of the jaws during the carry.")

        self._wait_physics(60)                   # let the cube settle on the tower

        self.gripper(0.0, steps=50)              # release
        self._holding = False
        self._held_object = None

        for step_name, pt, n_steps in (("retract", (standoff[0], standoff[1], site_goal[2]), steps * 2),
                                       ("clear", (standoff[0], standoff[1], carry_z), steps)):
            res = self.move_to(*pt, steps=n_steps)
            if not res["success"]:
                return False, step_name, res
        return True, "done", None

    def stack(self, cube, on, steps=80):
        """Pick `cube` from the side and set it on top of `on`, then verify the result.

        Deterministic: all heights come from the objects' own geometry and live
        positions, the in-hand offset is measured after the grasp, and the result is
        checked against the physical outcome (not against the commands).
        """
        self._verify_and_update_holding()
        if self._holding:
            return self._make_result("stack", error_code="INVALID_STATE",
                                     error_message=f"Robot is already holding {self._held_object}.")

        c_name, c_id = self._resolve_object_target(cube)
        b_name, b_id = self._resolve_object_target(on)
        if c_name is None or b_name is None:
            missing = cube if c_name is None else on
            return self._make_result("stack", error_code="OBJECT_NOT_FOUND",
                                     error_message=f"Object '{missing}' not found in simulation.")
        if c_name == b_name:
            return self._make_result("stack", error_code="INVALID_ARGUMENT",
                                     error_message="Cannot stack an object on itself.")
        c_dims, b_dims = self._object_dims(c_name), self._object_dims(b_name)
        if c_dims["shape"] != "box" or b_dims["shape"] != "box":
            return self._make_result("stack", error_code="STACK_UNSUPPORTED",
                                     error_message="Only boxes can be stacked (a sphere would roll off).")
        # Object positions come from the top depth camera (same source as pick).
        # Set XAVIERCLAW_PICK_SOURCE=mujoco to read them from MuJoCo state instead.
        use_camera = self.pick_source != "mujoco"
        target_source = "camera" if use_camera else "mujoco"
        scene = None
        if use_camera:
            scene, v_code, v_msg = self._observe_scene_by_camera()
            if scene is None:
                return self._make_result("stack", error_code=v_code, error_message=v_msg)
            missing = [n for n in (c_name, b_name) if n not in scene]
            if missing:
                return self._make_result(
                    "stack", error_code="OBJECT_NOT_FOUND",
                    error_message=f"Top camera cannot see '{VISION_OBJECT_NAMES.get(missing[0], missing[0])}'.")

        occupant = self._object_on_top_of(b_name, positions=scene)
        if occupant:
            return self._make_result("stack", error_code="TARGET_OCCUPIED",
                                     error_message=f"{occupant} is already on top of {b_name}.")

        # ---- the goal is checked before anything moves -----------------------------
        origin = self._scene_pos(c_name, scene)
        base_pos = self._scene_pos(b_name, scene)
        stack_dz = float(b_dims["half"][2] + c_dims["half"][2])
        goal = base_pos + np.array([0.0, 0.0, stack_dz + STACK_CLEARANCE_M])

        blockers = self._corridor_blockers(goal[:2], ignore={c_name, b_name} | self._objects_below(b_name, positions=scene),
                                            approach_dist=SIDE_APPROACH_M, positions=scene)
        if blockers:
            return self._make_result("stack", error_code="BLOCKED_PATH",
                                     error_message=f"{blockers[0]} is in the way of the approach to {b_name}.")
        for pt in (goal, goal + np.array([0, 0, 0.05])):
            ok, code, msg, _ = self._validate_target(*pt)
            if not ok:
                return self._make_result("stack", error_code=code,
                                         error_message=f"Tower position for {b_name}: {msg}")

        # ---- 1. side grasp ---------------------------------------------------------
        # Camera observation returns the arm to home and already measured this cube.
        # Reuse that snapshot so pick() doesn't fold and observe a second time.
        if not use_camera:
            # Without a camera observation, start from home to avoid sweeping low
            # across the tower while reaching for the next cube.
            self.reset_home(steps=steps * 2)
        pick_res = self.pick(
            c_name,
            camera_position=scene.get(c_name) if use_camera else None,
        )
        if not pick_res["success"]:
            err = pick_res.get("error") or {}
            return self._make_result("stack", result={"failed_step": "pick", "cube": c_name, "on": b_name},
                                     error_code=err.get("code", "EXECUTION_FAILED"),
                                     error_message=f"Pick of {c_name} failed: {err.get('message')}")

        # ---- 2. measure where the cube really sits in the jaws ----------------------
        eef = self.data.site_xpos[self._site_id].copy()
        off = self.data.xpos[c_id].copy() - eef

        # ---- 3. place from the side ------------------------------------------------
        if not use_camera:
            base_pos = self.data.xpos[b_id].copy()
        # In camera mode `base_pos` is the pre-pick camera observation: the cube in
        # the jaws blocks the view, and the look pose would open the gripper.
        goal = base_pos + np.array([0.0, 0.0, stack_dz + STACK_CLEARANCE_M])
        ok, step, mres = self._side_release(goal, off, steps=steps)
        if not ok:
            # Never leave the cube in the air: try to put it back where it was.
            back_ok, _, _ = self._side_release(origin + np.array([0, 0, STACK_CLEARANCE_M]), off, steps=steps)
            merr = (mres or {}).get("error") or {}
            return self._make_result(
                "stack",
                result={"failed_step": step, "cube": c_name, "on": b_name, "returned_to_origin": bool(back_ok)},
                error_code=merr.get("code", "EXECUTION_FAILED"),
                error_message=f"Placing {c_name} on {b_name} failed at '{step}': {merr.get('message')}")

        # ---- 4. verify the PHYSICAL outcome ---------------------------------------
        self._wait_physics(80)
        cube_pos = self.data.xpos[c_id].copy()
        base_now = self.data.xpos[b_id].copy()
        rel = cube_pos - base_now
        xy_err = float(np.linalg.norm(rel[:2]))
        z_err = float(rel[2] - stack_dz)
        base_moved = float(np.linalg.norm(base_now - base_pos))
        stacked = xy_err <= STACK_XY_TOL_M and abs(z_err) <= STACK_Z_TOL_M and base_moved <= 0.005

        detail = {
            "stacked": bool(stacked),
            "cube": c_name,
            "on": b_name,
            "target_source": target_source,
            "base_position": [round(float(v), 4) for v in base_pos],
            "cube_position": [round(float(v), 4) for v in cube_pos],
            "tower_top_z": round(float(cube_pos[2] + c_dims["half"][2]), 4),
            "xy_error_mm": round(xy_err * 1000, 1),
            "height_error_mm": round(z_err * 1000, 1),
            "in_hand_offset_mm": [round(float(v) * 1000, 1) for v in off],
        }
        if not stacked:
            return self._make_result(
                "stack", result=detail, error_code="STACK_FAILED",
                error_message=(f"{c_name} ended {xy_err*1000:.0f} mm off-centre and "
                               f"{z_err*1000:+.0f} mm in height relative to {b_name}; it did not stay on the tower."))
        return self._make_result("stack", result=detail)

    def build_tower(self, order, steps=80):
        """Build a tower from `order` (bottom first, top last) with one stack() per level."""
        if not isinstance(order, (list, tuple)) or len(order) < 2:
            return self._make_result("build_tower", error_code="INVALID_ARGUMENT",
                                     error_message="Give at least two objects, bottom first.")
        canon = []
        for item in order:
            c, _ = self._resolve_object_target(item)
            if c is None:
                return self._make_result("build_tower", error_code="OBJECT_NOT_FOUND",
                                         error_message=f"Object '{item}' not found in simulation.")
            canon.append(c)
        if len(set(canon)) != len(canon):
            return self._make_result("build_tower", error_code="INVALID_ARGUMENT",
                                     error_message="Each object can appear only once.")

        built, levels = [canon[0]], []
        for i in range(1, len(canon)):
            res = self.stack(canon[i], on=canon[i - 1], steps=steps)
            if not res["success"]:
                err = res.get("error") or {}
                return self._make_result(
                    "build_tower",
                    result={"built": list(built), "failed_level": i + 1, "levels": levels},
                    error_code=err.get("code", "STACK_FAILED"),
                    error_message=f"Level {i + 1} ({canon[i]} on {canon[i-1]}) failed: {err.get('message')} "
                                  f"Tower so far: {' < '.join(built)}.")
            built.append(canon[i])
            levels.append(res["result"])
        return self._make_result("build_tower", result={
            "built": list(built),
            "tower_height_m": levels[-1]["tower_top_z"],
            "levels": levels,
        })

    def reset_home(self, steps=80):
        """Return arm to home rest position."""
        print("[robot_api] Returning to home position...")
        target_ctrl = HOME_QPOS.copy()
        self._step_to_ctrl(target_ctrl, steps=steps)

        # Verify holding state after motion
        self._verify_and_update_holding()

        eef_pos = self.data.site_xpos[self._site_id].copy()
        return self._make_result("reset_home", result={
            "eef": [round(float(eef_pos[0]), 4),
                    round(float(eef_pos[1]), 4),
                    round(float(eef_pos[2]), 4)],
        })

    def scenario(self, name: str, target: str = "cube") -> dict:
        """Execute a named scenario through the deterministic skill layer."""
        import skills
        return skills.run_scenario(self, name=name, target=target)

    def close(self):
        self._running = False
        if self._viewer is not None:
            self._viewer.close()


# ------------------------------------------------------------------ #
# Interactive Terminal Menu & Scenarios
# ------------------------------------------------------------------ #

def run_menu():
    robot = RobotAPI(render=True)
    menu_text = """
========================================
     SO-100 ROBOTIC ARM CONTROL MENU    
========================================
  [1] Info: Telemetry (Arm, Cube, Gripper)
  [2] Grab: Pick up the cube (live tracking)
  [3] Place: Drop cube at target (Right / Left)
  [4] Manual: Move arm to custom (x, y, z)
  [5] Gripper: Open / Close gripper
  [6] Camera: Take snapshot from wrist cam
  --------------------------------------
  SCENARIOS:
  [7] Scenario A: Pick & Place to Right Target
  [8] Scenario B: Pick & Place to Left Target
  [9] Scenario C: Inspection Wave & Camera Photo
  [10] Reset to Home Pose
  [q] Quit Simulation
========================================
"""
    print(menu_text)

    while True:
        try:
            choice = input("Enter choice (1-10 or 'm' for menu, 'q' to quit): ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            break

        if choice in ("q", "quit", "exit"):
            print("Exiting simulation...")
            break

        elif choice in ("m", "menu"):
            print(menu_text)

        elif choice == "1":
            robot.print_info()

        elif choice == "2":
            print("\n>> Running GRAB (Pick)...")
            res = robot.pick()
            print(f">> Pick result: success={res['success']}")
            if res.get("result"):
                print(f"   Grasp verified: {res['result'].get('grasp_verification', {}).get('verified')}")
            robot.print_info()

        elif choice == "3":
            print("\nChoose drop location:")
            print("  1: Right Target Pad (0.15, -0.18, 0.015)")
            print("  2: Left Target Pad  (-0.15, -0.18, 0.015)")
            sub = input("Select (1/2, default 1): ").strip()
            if sub == "2":
                res = robot.place(-0.15, -0.18, 0.015)
            else:
                res = robot.place(0.15, -0.18, 0.015)
            print(f">> Place result: success={res['success']}")

        elif choice == "4":
            print("\nEnter target coordinates in meters (e.g. 0.0 -0.22 0.08):")
            raw = input("X Y Z: ").strip()
            try:
                parts = [float(v) for v in raw.split()]
                if len(parts) != 3:
                    print("Error: Please provide exactly 3 coordinates: X Y Z")
                    continue
                x, y, z = parts
                print(f">> Moving to ({x:.3f}, {y:.3f}, {z:.3f})...")
                res = robot.move_to(x, y, z)
                print(f">> Move result: success={res['success']}")
                if res.get("result"):
                    print(f"   Position error: {res['result'].get('position_error', 'N/A')} m")
            except ValueError:
                print("Invalid numbers entered.")

        elif choice == "5":
            val = input("Set gripper (0 for Open, 1 for Closed, or 0.0 - 1.0): ").strip()
            try:
                g_val = float(val)
                res = robot.gripper(g_val)
                print(f">> Gripper result: success={res['success']}")
            except ValueError:
                print("Invalid value.")

        elif choice == "6":
            filename = input("Filename to save (default: wrist_snapshot.png): ").strip()
            if not filename:
                filename = "wrist_snapshot.png"
            robot.save_camera_image(filename)

        elif choice == "7":
            print("\n=== SCENARIO A: Full Pick & Place to Right ===")
            robot.pick()
            robot.place(0.15, -0.18, 0.015)
            robot.reset_home()
            print("=== Scenario A Finished! ===\n")

        elif choice == "8":
            print("\n=== SCENARIO B: Full Pick & Place to Left ===")
            robot.pick()
            robot.place(-0.15, -0.18, 0.015)
            robot.reset_home()
            print("=== Scenario B Finished! ===\n")

        elif choice == "9":
            print("\n=== SCENARIO C: Inspection Wave & Photo ===")
            print("1. Moving arm up for wide inspection...")
            robot.move_to(0.0, -0.20, 0.16)
            print("2. Snapping high-angle photo...")
            robot.save_camera_image("inspection_high.png")
            print("3. Tilting wrist to inspect left...")
            robot.move_to(-0.12, -0.22, 0.12)
            time.sleep(0.5)
            print("4. Tilting wrist to inspect right...")
            robot.move_to(0.12, -0.22, 0.12)
            time.sleep(0.5)
            print("5. Returning home...")
            robot.reset_home()
            print("=== Scenario C Finished! ===\n")

        elif choice == "10":
            robot.reset_home()

        else:
            print("Unknown command. Type 'm' to see the menu.")

    robot.close()


if __name__ == "__main__":
    run_menu()
