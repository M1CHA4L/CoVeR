#!/usr/bin/env python3
"""Native MuJoCo 3D viewer full 6-DoF + gripper SpaceMouse teleoperation.

Launches standard ``mujoco.viewer.launch_passive`` (pure native MuJoCo UI, no custom
Tkinter wrapper) driven in real time by a physical 3Dconnexion SpaceMouse via
``HidApiSpaceMouse`` and ``opspace`` whole-arm operational-space control.
"""
from __future__ import annotations

import argparse
from math import expm1
from pathlib import Path
import queue
import sys
import time
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np

from cover.paths import ASSETS_DIR
from cover.real_robot.spacemouse_driver import (
    HidApiSpaceMouse,
    SpaceMouseSample,
    _load_calibration_cls,
)

_PANDA_HOME = np.array([0.0, 0.195, 0.0, -2.43, 0.0, 2.625, np.pi / 4], dtype=np.float64)
_UR7E_HOME = np.array([1.289315, -1.573918, 1.963854, -1.96061, -1.570619, 2.857443], dtype=np.float64)

# Real UR7e HiQP TeleopSession constants (hil-serl-main/serl_robot_infra/scripts/teleop_ur_spacemouse.py).
UR7E_POSITION_SCALE_M = 0.04
UR7E_ROTATION_SCALE_RAD = 0.15
UR7E_TILT_SCALE_RAD = 0.045
UR7E_MAX_POS_LEAD_M = 0.85 * 0.06
UR7E_MAX_ROT_LEAD_RAD = 0.85 * 0.40
UR7E_DYN_GAIN = 2.0
UR7E_GRIPPER_CLOSE_Z_RETRACT_M = 0.014

STANDPOINT_KEYS = ("franka_default", "ur_behind_base", "ur_facing_arm", "franka_opposite")
FEEL_KEYS = ("crisp", "precision", "fast", "legacy")
ROT_MODES = ("full", "yaw", "off")

SCENE_SPECS: dict[str, dict[str, Any]] = {
    "pick_cube": {
        "xml": "tabletop_pick.xml",
        "start_pos": (0.48, 0.0, 0.16),
        "start_gripper": 0.0,
    },
    "place_in_bin": {
        "xml": "tabletop_bin.xml",
        "start_pos": (0.48, 0.0, 0.16),
        "start_gripper": 0.0,
    },
    "stack_cube": {
        "xml": "tabletop_stack.xml",
        "start_pos": (0.48, 0.0, 0.16),
        "start_gripper": 0.0,
    },
    "push_cube": {
        "xml": "tabletop_push.xml",
        "start_pos": (0.48, 0.0, 0.16),
        "start_gripper": 240.0,
    },
    "usb_insertion": {
        "xml": "usb_insertion.xml",
        "start_pos": (0.49, 0.0, 0.115),
        "start_gripper": 240.0,
    },
}

UR7E_SCENE_SPECS: dict[str, dict[str, Any]] = {
    "pick_cube": {
        "xml": "ur7e_pick.xml",
        "start_pos": (0.0, 0.48, 0.19),
        "start_gripper": 0.0,
    },
    "place_in_bin": {
        "xml": "ur7e_bin.xml",
        "start_pos": (0.0, 0.48, 0.19),
        "start_gripper": 0.0,
    },
    "stack_cube": {
        "xml": "ur7e_stack.xml",
        "start_pos": (0.0, 0.48, 0.19),
        "start_gripper": 0.0,
    },
    "push_cube": {
        "xml": "ur7e_push.xml",
        "start_pos": (0.0, 0.48, 0.19),
        "start_gripper": 240.0,
    },
}

ROBOT_SPECS: dict[str, dict[str, Any]] = {
    "panda": {
        "display_name": "Franka Panda",
        "joints": tuple(f"joint{i}" for i in range(1, 8)),
        "actuators": tuple(f"actuator{i}" for i in range(1, 8)),
        "home": _PANDA_HOME,
        "pos_min": np.array([0.22, -0.40, 0.014], dtype=np.float64),
        "pos_max": np.array([0.74, 0.40, 0.580], dtype=np.float64),
        "pos_gains": (600.0, 600.0, 600.0),
        "ori_gains": (300.0, 300.0, 300.0),
        "control_mode": "velocity_world",
        "rot_mode": "full",
        "dyn_gain": UR7E_DYN_GAIN,
        "gripper_close_z_retract_m": 0.0,
        "default_standpoint": "franka_default",
        "cam_lookat": (0.48, 0.0, 0.14),
        "cam_distance": 1.15,
        "cam_elevation": -25.0,
        "cam_azimuth": 180.0,
        "scenes": SCENE_SPECS,
    },
    "ur7e": {
        "display_name": "UR7e + Robotiq 2F-85",
        "joints": (
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ),
        "actuators": (
            "shoulder_pan_actuator",
            "shoulder_lift_actuator",
            "elbow_actuator",
            "wrist_1_actuator",
            "wrist_2_actuator",
            "wrist_3_actuator",
        ),
        "home": _UR7E_HOME,
        "pos_min": np.array([-0.48, 0.18, 0.014], dtype=np.float64),
        "pos_max": np.array([0.48, 0.76, 0.650], dtype=np.float64),
        "pos_gains": (500.0, 500.0, 500.0),
        "ori_gains": (250.0, 250.0, 250.0),
        "control_mode": "hiqp_lead",
        "rot_mode": "full",
        "dyn_gain": UR7E_DYN_GAIN,
        "gripper_close_z_retract_m": UR7E_GRIPPER_CLOSE_Z_RETRACT_M,
        "default_standpoint": "ur_behind_base",
        "cam_lookat": (0.0, 0.46, 0.16),
        "cam_distance": 1.30,
        "cam_elevation": -26.0,
        "cam_azimuth": 90.0,
        "scenes": UR7E_SCENE_SPECS,
    },
}


def cap_pose_lead(
    xyz_delta: np.ndarray,
    rotvec_delta: np.ndarray,
    max_pos_norm: float,
    max_rot_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Radially cap translation and rotation leads (matches ``ur_env.actions.cap_pose_lead``)."""
    xyz = np.asarray(xyz_delta, dtype=np.float64).reshape(3).copy()
    rot = np.asarray(rotvec_delta, dtype=np.float64).reshape(3).copy()
    pos_norm = float(np.linalg.norm(xyz))
    if max_pos_norm > 0.0 and pos_norm > max_pos_norm:
        xyz *= float(max_pos_norm) / pos_norm
    rot_norm = float(np.linalg.norm(rot))
    if max_rot_norm > 0.0 and rot_norm > max_rot_norm:
        rot *= float(max_rot_norm) / rot_norm
    return xyz, rot


def rodrigues_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert a 3D rotation vector (axis * angle [rad]) to a 3x3 SO(3) matrix."""
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = v / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    K = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def orthonormalize_rot(rot: np.ndarray) -> np.ndarray:
    """Project a near-orthogonal 3x3 matrix cleanly onto SO(3) (det=+1)."""
    u, _, vt = np.linalg.svd(np.asarray(rot, dtype=np.float64).reshape(3, 3))
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def rotate_xy_6d(axes6: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate horizontal XY linear and roll/pitch angular axes by ``yaw_deg``."""
    out = np.asarray(axes6, dtype=np.float64).reshape(6).copy()
    if abs(float(yaw_deg)) <= 1e-9:
        return out
    rad = np.deg2rad(float(yaw_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    x, y = float(out[0]), float(out[1])
    out[0] = c * x - s * y
    out[1] = s * x + c * y
    rx, ry = float(out[3]), float(out[4])
    out[3] = c * rx - s * ry
    out[4] = s * rx + c * ry
    return out


def _rotation_error_axis_angle(target_rot: np.ndarray, actual_rot: np.ndarray) -> tuple[np.ndarray, float]:
    """Return unit axis and angle [rad] taking ``actual_rot`` to ``target_rot``."""
    r_err = orthonormalize_rot(target_rot @ actual_rot.T)
    cos_theta = float(np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-9:
        return np.zeros(3, dtype=np.float64), 0.0
    skew = np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(skew))
    if norm < 1e-9:
        # Near pi: pick dominant eigenvector column of R + I.
        vals, vecs = np.linalg.eigh((r_err + np.eye(3)) * 0.5)
        axis = vecs[:, int(np.argmax(vals))]
        return axis / max(1e-12, float(np.linalg.norm(axis))), theta
    return skew / norm, theta


def _resolve_scene_path(
    robot: str,
    scene: str,
    xml: str | Path | None,
) -> tuple[Path, tuple[float, float, float], float]:
    if robot not in ROBOT_SPECS:
        raise ValueError(f"Unknown robot {robot!r}; expected one of {sorted(ROBOT_SPECS)}")
    scenes = ROBOT_SPECS[robot]["scenes"]
    if xml is not None:
        fallback = scenes["pick_cube"]
        return Path(xml).expanduser().resolve(), tuple(fallback["start_pos"]), float(fallback["start_gripper"])
    if scene not in scenes:
        raise ValueError(f"Unknown scene {scene!r} for robot={robot!r}; expected one of {sorted(scenes)}")
    spec = scenes[scene]
    return (ASSETS_DIR / str(spec["xml"])).resolve(), tuple(spec["start_pos"]), float(spec["start_gripper"])


def _get_opspace():
    from gym_hil.controllers import opspace

    return opspace


class Full6DoFMuJoCoController:
    """Headless-testable 6-DoF operational-space controller for native MuJoCo robot scenes."""

    def __init__(
        self,
        *,
        robot: str = "panda",
        scene: str = "pick_cube",
        xml_path: str | Path | None = None,
        calibration: Any = None,
        speed_scale: float = 1.0,
        enable_rotation: bool = True,
        camera_relative: bool = False,
        control_mode: str | None = None,
        rot_mode: str | None = None,
        dyn_gain: float | None = None,
        position_scale_m: float = UR7E_POSITION_SCALE_M,
        rotation_scale_rad: float = UR7E_ROTATION_SCALE_RAD,
        tilt_scale_rad: float = UR7E_TILT_SCALE_RAD,
        gripper_close_z_retract_m: float | None = None,
        require_neutral: bool = False,
        max_lin_vel: float = 0.25,
        max_ang_vel: float = 1.6,
        pos_leash: float = 0.08,
        ori_leash_rad: float = 0.60,
    ) -> None:
        self.robot = str(robot)
        if self.robot not in ROBOT_SPECS:
            raise ValueError(f"Unknown robot {self.robot!r}; expected one of {sorted(ROBOT_SPECS)}")
        self.robot_spec = ROBOT_SPECS[self.robot]
        self.scene = str(scene)
        resolved_xml, start_pos, start_gripper = _resolve_scene_path(self.robot, self.scene, xml_path)
        self.xml_path = resolved_xml
        self._start_pos = np.asarray(start_pos, dtype=np.float64).reshape(3)
        self._start_gripper = float(start_gripper)
        self._home = np.asarray(self.robot_spec["home"], dtype=np.float64).copy()
        self._pos_min = np.asarray(self.robot_spec["pos_min"], dtype=np.float64).copy()
        self._pos_max = np.asarray(self.robot_spec["pos_max"], dtype=np.float64).copy()
        self._pos_gains = tuple(float(x) for x in self.robot_spec["pos_gains"])
        self._ori_gains = tuple(float(x) for x in self.robot_spec["ori_gains"])
        self._base_cam_az = float(self.robot_spec["cam_azimuth"])

        self.control_mode = str(control_mode or self.robot_spec["control_mode"])
        if self.control_mode not in ("hiqp_lead", "velocity_world"):
            raise ValueError(f"Unknown control_mode {self.control_mode!r}")

        if rot_mode is None:
            resolved_rot_mode = "off" if not enable_rotation else str(self.robot_spec["rot_mode"])
        else:
            resolved_rot_mode = str(rot_mode)
        if resolved_rot_mode not in ROT_MODES:
            raise ValueError(f"Unknown rot_mode {resolved_rot_mode!r}; expected one of {ROT_MODES}")
        self.rot_mode = resolved_rot_mode

        self.dyn_gain = float(self.robot_spec["dyn_gain"] if dyn_gain is None else dyn_gain)
        self.position_scale_m = float(position_scale_m)
        self.rotation_scale_rad = float(rotation_scale_rad)
        self.tilt_scale_rad = float(tilt_scale_rad)
        self.gripper_close_z_retract_m = float(
            self.robot_spec["gripper_close_z_retract_m"]
            if gripper_close_z_retract_m is None
            else gripper_close_z_retract_m
        )
        self.require_neutral = bool(require_neutral)

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.model.vis.quality.offsamples = 0
        self.data = mujoco.MjData(self.model)

        self._arm_dofs = np.array(
            [self.model.joint(name).dofadr[0] for name in self.robot_spec["joints"]],
            dtype=int,
        )
        self._arm_controls = np.array(
            [self.model.actuator(name).id for name in self.robot_spec["actuators"]],
            dtype=int,
        )
        self._gripper = int(self.model.actuator("fingers_actuator").id)
        self._pinch = int(self.model.site("pinch").id)
        self._opspace = _get_opspace()

        SpaceMouseCalibration, _ = _load_calibration_cls()
        self.calibration = calibration if calibration is not None else SpaceMouseCalibration.identity()
        self.speed_scale = float(np.clip(speed_scale, 0.2, 3.0))
        self.camera_relative = bool(camera_relative)
        self.max_lin_vel = float(max_lin_vel)
        self.max_ang_vel = float(max_ang_vel)
        self.pos_leash = float(pos_leash)
        self.ori_leash_rad = float(ori_leash_rad)

        self.down_rot = np.eye(3, dtype=np.float64)
        self.target_pos = self._start_pos.copy()
        self.target_rot = np.eye(3, dtype=np.float64)
        self.gripper_cmd = self._start_gripper
        self._filtered = np.zeros(6, dtype=np.float64)
        self.motion_active = False
        self.neutral_seen = not self.require_neutral
        self._prev_buttons: tuple[bool, bool] = (False, False)

        self.reset()

    @property
    def enable_rotation(self) -> bool:
        return self.rot_mode != "off"

    @enable_rotation.setter
    def enable_rotation(self, value: bool) -> None:
        self.rot_mode = "full" if bool(value) else "off"

    def _effective_lead_scales(self) -> tuple[float, float, float]:
        eff_pos = (
            float(self.calibration.position_scale_m)
            if self.calibration.position_scale_m is not None
            else self.position_scale_m
        )
        if self.rot_mode == "off":
            eff_rot = 0.0
        elif self.calibration.rotation_scale_rad is not None:
            eff_rot = float(self.calibration.rotation_scale_rad)
        else:
            eff_rot = self.rotation_scale_rad

        if self.rot_mode != "full":
            eff_tilt = 0.0
        elif getattr(self.calibration, "tilt_scale_rad", None) is not None:
            eff_tilt = float(self.calibration.tilt_scale_rad)
        else:
            eff_tilt = self.tilt_scale_rad
        return eff_pos, eff_rot, eff_tilt

    def reset(self) -> None:
        """Reset simulation, settle arm cleanly to home hover pose, and zero velocities."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._arm_dofs] = self._home
        self.gripper_cmd = self._start_gripper
        self.data.ctrl[self._gripper] = self.gripper_cmd
        mujoco.mj_forward(self.model, self.data)

        self.down_rot = orthonormalize_rot(self.data.site_xmat[self._pinch].reshape(3, 3))
        self.target_pos = self._start_pos.copy()
        self.target_rot = self.down_rot.copy()
        self._filtered.fill(0.0)
        self.motion_active = False
        self.neutral_seen = not self.require_neutral
        self._prev_buttons = (False, False)

        for _ in range(15):
            self.data.ctrl[self._arm_controls] = self._opspace(
                model=self.model,
                data=self.data,
                site_id=self._pinch,
                dof_ids=self._arm_dofs,
                pos=self.target_pos,
                ori=self.target_rot,
                joint=self._home,
                pos_gains=self._pos_gains,
                ori_gains=self._ori_gains,
                gravity_comp=True,
            )
            self.data.ctrl[self._gripper] = self.gripper_cmd
            mujoco.mj_step(self.model, self.data, nstep=5)

        # Keep USB plug aligned in hand if resetting usb_insertion scene.
        plug_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "plug_free")
        if plug_id >= 0:
            qadr = int(self.model.jnt_qposadr[plug_id])
            self.data.qpos[qadr : qadr + 3] = self.data.site_xpos[self._pinch]
            base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
            if base_id >= 0:
                self.data.qpos[qadr + 3 : qadr + 7] = self.data.xquat[base_id]
            sock_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "socket")
            if sock_id >= 0:
                mid = int(self.model.body_mocapid[sock_id])
                if mid >= 0:
                    self.data.mocap_pos[mid, :2] = self.data.site_xpos[self._pinch, :2]

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.target_pos = np.clip(self.data.site_xpos[self._pinch].copy(), self._pos_min, self._pos_max)

    def relevel_orientation(self) -> None:
        """Reset target orientation back to straight downward grasp orientation."""
        self.target_rot = self.down_rot.copy()
        self._filtered.fill(0.0)
        self.motion_active = False

    def toggle_gripper(self) -> float:
        """Toggle gripper target between open (0.0) and closed (240.0)."""
        was_closed = self.gripper_cmd > 120.0
        self.gripper_cmd = 0.0 if was_closed else 240.0
        if not was_closed and self.gripper_close_z_retract_m > 0.0:
            self.target_pos[2] = min(
                float(self._pos_max[2]),
                float(self.target_pos[2]) + self.gripper_close_z_retract_m,
            )
        return self.gripper_cmd

    def _with_calibration_updates(self, **updates: Any) -> Any:
        SpaceMouseCalibration, _ = _load_calibration_cls()
        data = self.calibration.to_dict()
        data.update(updates)
        self.calibration = SpaceMouseCalibration.from_dict(data)
        return self.calibration

    def handle_keycode(self, keycode: int) -> str | None:
        """Handle ASCII viewer hotkeys; return concise status message or None if unhandled."""
        ch = chr(keycode).lower() if 0 <= int(keycode) < 128 else ""
        if ch == "r":
            self.reset()
            return "[Reset] Scene and Panda home pose reset"
        if ch == "l":
            self.relevel_orientation()
            return "[Level] Target orientation restored straight down"
        if ch == "o":
            if self.control_mode == "hiqp_lead":
                idx = (ROT_MODES.index(self.rot_mode) + 1) % len(ROT_MODES)
                self.rot_mode = ROT_MODES[idx]
                label = {
                    "full": "full (Yaw + gentle Tilt)",
                    "yaw": "yaw (5-DoF cube_lift, Tilt OFF)",
                    "off": "off (XYZ only)",
                }[self.rot_mode]
                return f"[Rot Mode] {label}"
            self.enable_rotation = not self.enable_rotation
            return f"[6-DoF] Rotation={'ON (6-DoF)' if self.enable_rotation else 'OFF (XYZ only)'}"
        if ch == "g":
            val = self.toggle_gripper()
            return f"[Gripper] {'CLOSED' if val > 120.0 else 'OPEN'}"
        if ch == "c":
            self.camera_relative = not self.camera_relative
            return f"[Frame] {'Camera-relative XY' if self.camera_relative else 'Robot-base XY'}"
        if ch in ("1", "2", "3", "4"):
            preset = STANDPOINT_KEYS[int(ch) - 1]
            _, _ = _load_calibration_cls()
            from franka_env.spacemouse.calibration import STANDPOINT_PRESETS  # type: ignore

            self._with_calibration_updates(
                standpoint_preset=preset,
                xy_yaw_deg=float(STANDPOINT_PRESETS[preset]["xy_yaw_deg"]),
            )
            return f"[Standpoint] {preset} (xy_yaw={self.calibration.xy_yaw_deg:+.0f}deg)"
        if ch == "f":
            from franka_env.spacemouse.calibration import FEEL_PRESETS  # type: ignore

            cur = self.calibration.feel_preset
            idx = (FEEL_KEYS.index(cur) + 1) % len(FEEL_KEYS) if cur in FEEL_KEYS else 0
            nxt = FEEL_KEYS[idx]
            self._with_calibration_updates(feel_preset=nxt, **FEEL_PRESETS[nxt])
            return f"[Feel] {nxt}"
        if ch == "z":
            signs = list(self.calibration.axis_signs)
            signs[2] *= -1.0
            self._with_calibration_updates(axis_signs=signs)
            return f"[Z Sign] {signs[2]:+.0f}"
        if ch == "b":
            self._with_calibration_updates(swap_gripper_buttons=not self.calibration.swap_gripper_buttons)
            return f"[Buttons] swap_gripper_buttons={self.calibration.swap_gripper_buttons}"
        if ch in ("[", "-"):
            self.speed_scale = float(max(0.25, self.speed_scale / 1.25))
            return f"[Speed] {self.speed_scale:.2f}x"
        if ch in ("]", "="):
            self.speed_scale = float(min(2.50, self.speed_scale * 1.25))
            return f"[Speed] {self.speed_scale:.2f}x"
        if ch == "s":
            saved = self.calibration.save()
            return f"[Saved] {saved}"
        return None

    def _step_hiqp_lead(
        self,
        sample: SpaceMouseSample,
        *,
        dt: float,
        cam_azimuth_deg: float | None,
        actual_pos: np.ndarray,
        actual_rot: np.ndarray,
    ) -> np.ndarray:
        """Exact real-UR7e TeleopSession + HiQP TDynLinear(dyn_gain) control law."""
        eff_pos, eff_rot, eff_tilt = self._effective_lead_scales()
        shaped = self.calibration.shape_axes(
            sample.axes,
            allow_yaw=(eff_rot > 0.0),
            allow_tilt=(eff_tilt > 0.0),
        )

        if not self.neutral_seen:
            if not np.any(shaped) and not any(sample.buttons):
                self.neutral_seen = True
                print("SpaceMouse ready. Move the knob, or press a gripper button.", flush=True)
            self._prev_buttons = (bool(sample.buttons[0]), bool(sample.buttons[1]))
            axis, theta = _rotation_error_axis_angle(self.target_rot, actual_rot)
            if theta > self.ori_leash_rad:
                return orthonormalize_rot(rodrigues_matrix(axis * self.ori_leash_rad) @ actual_rot)
            return self.target_rot

        moving = bool(np.any(shaped))
        commanding = moving or self.motion_active
        cmd_rot = self.target_rot

        if commanding:
            tau = float(self.calibration.input_filter_tau_s if moving else self.calibration.brake_filter_tau_s)
            alpha = 1.0 if tau <= 0.0 else -expm1(-max(1e-4, float(dt)) / tau)
            self._filtered += alpha * (shaped - self._filtered)

            speed = self.speed_scale
            pos_lead = self._filtered[:3] * (eff_pos * speed)
            ang_lead = self._filtered[3:] * np.array([eff_tilt, eff_tilt, eff_rot], dtype=np.float64) * speed
            max_pos_lead = UR7E_MAX_POS_LEAD_M * max(1.0, speed)
            max_rot_lead = UR7E_MAX_ROT_LEAD_RAD * max(1.0, speed)
            pos_lead, ang_lead = cap_pose_lead(pos_lead, ang_lead, max_pos_lead, max_rot_lead)

            if self.camera_relative and cam_azimuth_deg is not None:
                # Rotate only translation lead into camera view; keep angular lead in tool frame.
                pos_lead = rotate_xy_6d(np.r_[pos_lead, np.zeros(3)], float(cam_azimuth_deg) - self._base_cam_az)[:3]

            # Under TDynLinear(dyn_gain), target lead l produces velocity dyn_gain * l.
            self.target_pos = np.clip(
                self.target_pos + (self.dyn_gain * pos_lead) * float(dt),
                self._pos_min,
                self._pos_max,
            )
            pos_err = self.target_pos - actual_pos
            pos_err_norm = float(np.linalg.norm(pos_err))
            if pos_err_norm > max_pos_lead:
                self.target_pos = np.clip(
                    actual_pos + pos_err * (max_pos_lead / pos_err_norm),
                    self._pos_min,
                    self._pos_max,
                )

            if np.any(ang_lead):
                # Right-multiply rotates around the TCP's own tool axes (matches teleop_ur_spacemouse.py).
                drot_tool = rodrigues_matrix((self.dyn_gain * ang_lead) * float(dt))
                self.target_rot = orthonormalize_rot(self.target_rot @ drot_tool)
                axis, theta = _rotation_error_axis_angle(self.target_rot, actual_rot)
                if theta > max_rot_lead:
                    self.target_rot = orthonormalize_rot(rodrigues_matrix(axis * max_rot_lead) @ actual_rot)
                cmd_rot = self.target_rot
            else:
                axis, theta = _rotation_error_axis_angle(self.target_rot, actual_rot)
                if theta > max_rot_lead:
                    cmd_rot = orthonormalize_rot(rodrigues_matrix(axis * max_rot_lead) @ actual_rot)

            self.motion_active = moving or (
                float(np.max(np.abs(self._filtered))) > float(self.calibration.brake_stop_fraction)
            )
            if not self.motion_active:
                self._filtered.fill(0.0)
                # Snap target pose cleanly onto live pose after brake stops (no drift or rebound).
                self.target_pos = np.clip(actual_pos, self._pos_min, self._pos_max)
                self.target_rot = actual_rot.copy()
                cmd_rot = self.target_rot
        else:
            axis, theta = _rotation_error_axis_angle(self.target_rot, actual_rot)
            if theta > self.ori_leash_rad:
                cmd_rot = orthonormalize_rot(rodrigues_matrix(axis * self.ori_leash_rad) @ actual_rot)

        was_closed = self.gripper_cmd > 120.0
        left_btn, right_btn = bool(sample.buttons[0]), bool(sample.buttons[1])
        if sample.gripper_command > 0 or (left_btn and not right_btn and not self._prev_buttons[0]):
            self.gripper_cmd = 0.0
        elif sample.gripper_command < 0 or (right_btn and not left_btn and not self._prev_buttons[1]):
            self.gripper_cmd = 240.0
        self._prev_buttons = (left_btn, right_btn)

        if not was_closed and self.gripper_cmd > 120.0 and self.gripper_close_z_retract_m > 0.0:
            self.target_pos[2] = min(
                float(self._pos_max[2]),
                float(self.target_pos[2]) + self.gripper_close_z_retract_m,
            )

        return cmd_rot

    def _step_velocity_world(
        self,
        sample: SpaceMouseSample,
        *,
        dt: float,
        cam_azimuth_deg: float | None,
        actual_pos: np.ndarray,
        actual_rot: np.ndarray,
    ) -> np.ndarray:
        """World-frame velocity + full 3-axis rotation controller (default Panda mode)."""
        # HidApiSpaceMouse.read() already applied calibration.map_raw_axes().
        shaped = self.calibration.shape_axes(
            sample.axes,
            allow_yaw=self.enable_rotation,
            allow_tilt=self.enable_rotation,
        )

        moving = bool(np.any(shaped))
        tau = float(self.calibration.input_filter_tau_s if moving else self.calibration.brake_filter_tau_s)
        alpha = 1.0 if tau <= 0.0 else -expm1(-max(1e-4, float(dt)) / tau)
        self._filtered += alpha * (shaped - self._filtered)
        if not moving and float(np.max(np.abs(self._filtered))) <= float(self.calibration.brake_stop_fraction):
            self._filtered.fill(0.0)
        if not moving and float(np.linalg.norm(shaped)) == 0.0 and float(np.linalg.norm(self._filtered)) < 1e-4:
            self._filtered.fill(0.0)

        vel = self._filtered.copy()
        if self.camera_relative and cam_azimuth_deg is not None:
            # Align SpaceMouse XY relative to current MuJoCo camera heading vs robot base default camera.
            vel = rotate_xy_6d(vel, float(cam_azimuth_deg) - self._base_cam_az)

        # Integrate target position + leash anti-windup against table/joint limits.
        if np.any(vel[:3]):
            self.target_pos = np.clip(
                self.target_pos + vel[:3] * (self.max_lin_vel * self.speed_scale * float(dt)),
                self._pos_min,
                self._pos_max,
            )
            pos_err = self.target_pos - actual_pos
            pos_err_norm = float(np.linalg.norm(pos_err))
            if pos_err_norm > self.pos_leash:
                self.target_pos = np.clip(
                    actual_pos + pos_err * (self.pos_leash / pos_err_norm),
                    self._pos_min,
                    self._pos_max,
                )

        cmd_rot = self.target_rot
        # Integrate 3-axis target orientation + orientation leash.
        if self.enable_rotation:
            if np.any(vel[3:6]):
                drot = rodrigues_matrix(vel[3:6] * (self.max_ang_vel * self.speed_scale * float(dt)))
                self.target_rot = orthonormalize_rot(drot @ self.target_rot)
                axis, theta = _rotation_error_axis_angle(self.target_rot, actual_rot)
                if theta > self.ori_leash_rad:
                    self.target_rot = orthonormalize_rot(rodrigues_matrix(axis * self.ori_leash_rad) @ actual_rot)
                cmd_rot = self.target_rot
            else:
                axis, theta = _rotation_error_axis_angle(self.target_rot, actual_rot)
                if theta > self.ori_leash_rad:
                    cmd_rot = orthonormalize_rot(rodrigues_matrix(axis * self.ori_leash_rad) @ actual_rot)

        left_btn, right_btn = sample.buttons
        if sample.gripper_command > 0 or (left_btn and not right_btn):
            self.gripper_cmd = 0.0
        elif sample.gripper_command < 0 or (right_btn and not left_btn):
            self.gripper_cmd = 240.0
        return cmd_rot

    def step(
        self,
        sample: SpaceMouseSample,
        *,
        dt: float = 0.02,
        cam_azimuth_deg: float | None = None,
        n_substeps: int = 10,
    ) -> dict[str, Any]:
        """Advance operational-space controller and MuJoCo physics by one control tick."""
        actual_pos = self.data.site_xpos[self._pinch].copy()
        actual_rot = orthonormalize_rot(self.data.site_xmat[self._pinch].reshape(3, 3))

        if self.control_mode == "hiqp_lead":
            cmd_rot = self._step_hiqp_lead(
                sample,
                dt=dt,
                cam_azimuth_deg=cam_azimuth_deg,
                actual_pos=actual_pos,
                actual_rot=actual_rot,
            )
        else:
            cmd_rot = self._step_velocity_world(
                sample,
                dt=dt,
                cam_azimuth_deg=cam_azimuth_deg,
                actual_pos=actual_pos,
                actual_rot=actual_rot,
            )

        steps = max(1, int(n_substeps))
        for idx in range(steps):
            if idx % 2 == 0:
                self.data.ctrl[self._arm_controls] = self._opspace(
                    model=self.model,
                    data=self.data,
                    site_id=self._pinch,
                    dof_ids=self._arm_dofs,
                    pos=self.target_pos,
                    ori=cmd_rot,
                    joint=self._home,
                    pos_gains=self._pos_gains,
                    ori_gains=self._ori_gains,
                    gravity_comp=True,
                )
            self.data.ctrl[self._gripper] = self.gripper_cmd
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        return {
            "tcp_pos": self.data.site_xpos[self._pinch].copy(),
            "target_pos": self.target_pos.copy(),
            "gripper_cmd": float(self.gripper_cmd),
            "filtered": self._filtered.copy(),
        }


def _build_initial_calibration(args: argparse.Namespace, *, default_standpoint: str) -> tuple[Any, str]:
    SpaceMouseCalibration, load_spacemouse_calibration = _load_calibration_cls()
    if args.calibration:
        cal, src = load_spacemouse_calibration(args.calibration, strict=True)
        return cal, str(src)
    cal, src = load_spacemouse_calibration(None, strict=False)
    if src is None:
        cal = SpaceMouseCalibration.from_presets(
            standpoint=args.standpoint or default_standpoint,
            feel=args.feel or "crisp",
        )
        return cal, f"preset:{args.standpoint or default_standpoint}/{args.feel or 'crisp'}"
    if args.standpoint is not None or args.feel is not None:
        from franka_env.spacemouse.calibration import FEEL_PRESETS, STANDPOINT_PRESETS  # type: ignore

        data = cal.to_dict()
        if args.standpoint is not None:
            data["standpoint_preset"] = args.standpoint
            data["xy_yaw_deg"] = float(STANDPOINT_PRESETS[args.standpoint]["xy_yaw_deg"])
        if args.feel is not None:
            data["feel_preset"] = args.feel
            data.update(FEEL_PRESETS[args.feel])
        cal = SpaceMouseCalibration.from_dict(data)
    return cal, str(src)


def _print_banner(ctrl: Full6DoFMuJoCoController, mouse: HidApiSpaceMouse, cal_source: str, hz: float) -> None:
    eff_pos, eff_rot, eff_tilt = ctrl._effective_lead_scales()
    print("=" * 72)
    print(
        f"Native MuJoCo SpaceMouse Teleop | Robot: {ctrl.robot_spec['display_name']} | "
        f"Scene: {ctrl.scene} ({ctrl.xml_path.name})"
    )
    print(f"Device : {mouse.device_name} [{getattr(mouse, 'backend', 'hid')}] ({mouse.device_path})")
    print(f"Calib  : {cal_source} | {ctrl.calibration.summary()}")
    if ctrl.control_mode == "hiqp_lead":
        print(
            f"Law    : hiqp_lead (dyn_gain={ctrl.dyn_gain:.1f}, pos_lead={eff_pos*100:.1f}cm, "
            f"yaw={eff_rot:.2f}rad, tilt={eff_tilt:.3f}rad, close_retract={ctrl.gripper_close_z_retract_m*1000:.0f}mm) | "
            f"Rot: {ctrl.rot_mode} | Frame: {'Camera' if ctrl.camera_relative else 'Robot'} | "
            f"NeutralGate: {'WAIT ZERO' if not ctrl.neutral_seen else 'READY'}"
        )
    else:
        print(
            f"Law    : velocity_world ({hz:.0f} Hz) | Rot: {ctrl.rot_mode} | "
            f"Frame: {'Camera' if ctrl.camera_relative else 'Robot'}"
        )
    print("-" * 72)
    print("SpaceMouse: 推拉摇杆=XYZ平移 | 拧转摇杆=绕工具Z轴旋转 | 左键=张开 | 右键=闭合")
    print("Viewer键位: [R]重置场景 [L]手腕回水平 [O]切换旋转(full/5-DoF yaw/off) [G]切换夹爪 [C]相机/底座坐标系")
    print("校准/速度 : [1-4]站位预设 [F]手感预设 [Z]反转Z轴 [B]交换左右键 [-/=]或[[/]]调速度 [S]保存校准")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Native MuJoCo viewer SpaceMouse teleoperation.")
    parser.add_argument("--robot", choices=sorted(ROBOT_SPECS), default="panda")
    parser.add_argument("--scene", choices=sorted(SCENE_SPECS), default="pick_cube")
    parser.add_argument("--xml", type=str, default=None, help="Optional custom MuJoCo XML path")
    parser.add_argument("--calibration", type=str, default=None, help="Path to spacemouse_calibration.json")
    parser.add_argument("--standpoint", choices=list(STANDPOINT_KEYS), default=None)
    parser.add_argument("--feel", choices=list(FEEL_KEYS), default=None)
    parser.add_argument("--speed", type=float, default=1.0, help="Initial velocity multiplier (0.2..3.0)")
    parser.add_argument(
        "--control-mode",
        choices=("auto", "hiqp_lead", "velocity_world"),
        default="auto",
        help="Teleop law: hiqp_lead (real UR7e TeleopSession) or velocity_world",
    )
    parser.add_argument("--rot-mode", choices=list(ROT_MODES), default=None, help="Rotation mode: full, yaw (5-DoF), or off")
    parser.add_argument("--dyn-gain", type=float, default=None, help="HiQP TDynLinear gain (default 2.0)")
    parser.add_argument("--no-neutral-gate", action="store_true", help="Skip neutral-zero check at startup")
    parser.add_argument("--no-close-retract", action="store_true", help="Disable +14 mm Z retract when closing Robotiq gripper")
    parser.add_argument("--camera-frame", action="store_true", help="Map SpaceMouse XY relative to MuJoCo camera azimuth")
    parser.add_argument("--lock-rotation", action="store_true", help="Start with wrist orientation locked (XYZ only)")
    parser.add_argument("--hz", type=float, default=50.0, help="Control loop rate in Hz")
    args = parser.parse_args(argv)

    robot_spec = ROBOT_SPECS[args.robot]
    calibration, cal_source = _build_initial_calibration(
        args,
        default_standpoint=str(robot_spec["default_standpoint"]),
    )
    try:
        mouse = HidApiSpaceMouse(calibration=calibration, auto_load=False)
    except Exception as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1

    resolved_mode = (
        str(robot_spec["control_mode"]) if args.control_mode == "auto" else str(args.control_mode)
    )
    resolved_rot = "off" if args.lock_rotation else args.rot_mode
    ctrl = Full6DoFMuJoCoController(
        robot=args.robot,
        scene=args.scene,
        xml_path=args.xml,
        calibration=calibration,
        speed_scale=float(args.speed),
        enable_rotation=not bool(args.lock_rotation),
        camera_relative=bool(args.camera_frame),
        control_mode=resolved_mode,
        rot_mode=resolved_rot,
        dyn_gain=args.dyn_gain,
        gripper_close_z_retract_m=0.0 if args.no_close_retract else None,
        require_neutral=(resolved_mode == "hiqp_lead" and not bool(args.no_neutral_gate)),
    )

    hz = max(10.0, float(args.hz))
    control_dt = 1.0 / hz
    physics_dt = float(ctrl.model.opt.timestep)
    n_substeps = max(1, int(round(control_dt / max(1e-5, physics_dt))))
    key_queue: queue.SimpleQueue[int] = queue.SimpleQueue()

    _print_banner(ctrl, mouse, cal_source, hz)

    try:
        with mujoco.viewer.launch_passive(ctrl.model, ctrl.data, key_callback=key_queue.put) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = list(robot_spec["cam_lookat"])
                viewer.cam.distance = float(robot_spec["cam_distance"])
                viewer.cam.elevation = float(robot_spec["cam_elevation"])
                viewer.cam.azimuth = float(robot_spec["cam_azimuth"])
                viewer.sync()

            while viewer.is_running():
                tick_start = time.monotonic()

                while not key_queue.empty():
                    keycode = key_queue.get_nowait()
                    with viewer.lock():
                        msg = ctrl.handle_keycode(keycode)
                        mouse.set_calibration(ctrl.calibration)
                    if msg:
                        print(msg, flush=True)

                sample = mouse.read()
                with viewer.lock():
                    cam_az = float(viewer.cam.azimuth)
                    ctrl.step(
                        sample,
                        dt=control_dt,
                        cam_azimuth_deg=cam_az,
                        n_substeps=n_substeps,
                    )
                    viewer.sync()

                elapsed = time.monotonic() - tick_start
                if elapsed < control_dt:
                    time.sleep(control_dt - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        mouse.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
