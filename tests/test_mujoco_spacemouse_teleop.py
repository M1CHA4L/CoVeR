"""Offline unit tests for native MuJoCo full 6-DoF SpaceMouse controller."""
from __future__ import annotations

import unittest

import numpy as np

from cover.real_robot.spacemouse_driver import SpaceMouseSample, _load_calibration_cls
from experiments.usb_insertion.mujoco_spacemouse_teleop import (
    SCENE_SPECS,
    UR7E_SCENE_SPECS,
    Full6DoFMuJoCoController,
    orthonormalize_rot,
    rodrigues_matrix,
    rotate_xy_6d,
)


def _sample(axes, *, buttons=(False, False), gripper_command=0) -> SpaceMouseSample:
    return SpaceMouseSample(
        axes=np.asarray(axes, dtype=float),
        buttons=buttons,
        axis_time=0.0,
        gripper_command=gripper_command,
    )


class MuJoCoSpaceMouseTeleopTests(unittest.TestCase):
    def test_all_scenes_load_and_reset(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="franka_default", feel="crisp")
        for scene in SCENE_SPECS:
            ctrl = Full6DoFMuJoCoController(scene=scene, calibration=cal)
            tcp = ctrl.data.site_xpos[ctrl._pinch].copy()
            self.assertTrue(np.all(np.isfinite(tcp)), msg=f"NaN tcp in {scene}")
            self.assertEqual(ctrl.down_rot.shape, (3, 3))
            np.testing.assert_allclose(ctrl.down_rot.T @ ctrl.down_rot, np.eye(3), atol=1e-6)
            self.assertAlmostEqual(float(np.linalg.det(ctrl.down_rot)), 1.0, places=5)

    def test_full_6dof_translation_rotation_and_gripper(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="franka_default", feel="crisp")
        ctrl = Full6DoFMuJoCoController(scene="pick_cube", calibration=cal)

        # +X translation
        p0 = ctrl.data.site_xpos[ctrl._pinch].copy()
        for _ in range(15):
            ctrl.step(_sample([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dt=0.02, n_substeps=10)
        p_x = ctrl.data.site_xpos[ctrl._pinch].copy()
        self.assertGreater(float(p_x[0] - p0[0]), 0.02)

        # -Y translation +Z lift
        for _ in range(15):
            ctrl.step(_sample([0.0, -1.0, 1.0, 0.0, 0.0, 0.0]), dt=0.02, n_substeps=10)
        p_yz = ctrl.data.site_xpos[ctrl._pinch].copy()
        self.assertLess(float(p_yz[1] - p_x[1]), -0.02)
        self.assertGreater(float(p_yz[2] - p_x[2]), 0.02)

        # 3-axis wrist rotation (roll, pitch, yaw)
        r0 = ctrl.data.site_xmat[ctrl._pinch].reshape(3, 3).copy()
        for _ in range(25):
            ctrl.step(_sample([0.0, 0.0, 0.0, 0.9, -0.8, 1.0]), dt=0.02, n_substeps=10)
        r1 = ctrl.data.site_xmat[ctrl._pinch].reshape(3, 3).copy()
        np.testing.assert_allclose(r1.T @ r1, np.eye(3), atol=1e-5)
        self.assertAlmostEqual(float(np.linalg.det(r1)), 1.0, places=5)
        rot_angle = float(np.arccos(np.clip((np.trace(r1 @ r0.T) - 1.0) * 0.5, -1.0, 1.0)))
        self.assertGreater(rot_angle, 0.15)

        # Re-level orientation returns close to down_rot.
        ctrl.relevel_orientation()
        for _ in range(25):
            ctrl.step(_sample([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dt=0.02, n_substeps=10)
        r_lvl = ctrl.data.site_xmat[ctrl._pinch].reshape(3, 3).copy()
        lvl_err = float(np.arccos(np.clip((np.trace(r_lvl @ ctrl.down_rot.T) - 1.0) * 0.5, -1.0, 1.0)))
        self.assertLess(lvl_err, 0.15)

        # Gripper close (-1 / right button) and open (+1 / left button).
        ctrl.step(_sample([0.0] * 6, buttons=(False, True), gripper_command=-1), dt=0.02, n_substeps=5)
        self.assertEqual(float(ctrl.data.ctrl[ctrl._gripper]), 240.0)
        ctrl.step(_sample([0.0] * 6, buttons=(True, False), gripper_command=1), dt=0.02, n_substeps=5)
        self.assertEqual(float(ctrl.data.ctrl[ctrl._gripper]), 0.0)

    def test_camera_relative_mapping_and_hotkeys(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="franka_default", feel="crisp")
        ctrl = Full6DoFMuJoCoController(scene="pick_cube", calibration=cal)

        # Direct rotation helper checks.
        v = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        np.testing.assert_allclose(rotate_xy_6d(v, 0.0), v, atol=1e-9)
        np.testing.assert_allclose(rotate_xy_6d(v, 90.0), [0.0, 1.0, 0.0, 0.0, 1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(rotate_xy_6d(v, 180.0), [-1.0, 0.0, 0.0, -1.0, 0.0, 0.0], atol=1e-9)

        # Camera-relative step at azimuth=90 maps +X input to -Y target_pos (yaw=-90deg).
        ctrl.camera_relative = True
        p0 = ctrl.target_pos.copy()
        for _ in range(10):
            ctrl.step(_sample([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dt=0.02, cam_azimuth_deg=90.0, n_substeps=2)
        self.assertLess(float(ctrl.target_pos[1] - p0[1]), -0.01)

        # Hotkeys: O (lock rotation), C (camera), G (gripper), 2 (standpoint), F (feel), Z, B, [, ], L, R.
        self.assertIn("OFF", ctrl.handle_keycode(ord("O")) or "")
        self.assertFalse(ctrl.enable_rotation)
        self.assertIn("Robot-base", ctrl.handle_keycode(ord("C")) or "")
        self.assertFalse(ctrl.camera_relative)
        self.assertIn("CLOSED", ctrl.handle_keycode(ord("G")) or "")
        self.assertEqual(ctrl.gripper_cmd, 240.0)
        self.assertIn("ur_behind_base", ctrl.handle_keycode(ord("2")) or "")
        self.assertEqual(ctrl.calibration.xy_yaw_deg, -90.0)
        self.assertIn("[Feel]", ctrl.handle_keycode(ord("F")) or "")
        self.assertIn("[Z Sign]", ctrl.handle_keycode(ord("Z")) or "")
        self.assertIn("True", ctrl.handle_keycode(ord("B")) or "")
        s0 = ctrl.speed_scale
        ctrl.handle_keycode(ord("]"))
        self.assertGreater(ctrl.speed_scale, s0)
        ctrl.handle_keycode(ord("["))
        self.assertAlmostEqual(ctrl.speed_scale, s0, places=6)
        self.assertIn("[Level]", ctrl.handle_keycode(ord("L")) or "")
        self.assertIn("[Reset]", ctrl.handle_keycode(ord("R")) or "")
        self.assertIsNone(ctrl.handle_keycode(ord(" ")))

    def test_anti_windup_leash_and_so3_helpers(self):
        r = rodrigues_matrix(np.array([0.3, -0.4, 0.5]))
        r2 = orthonormalize_rot(r + 1e-4)
        np.testing.assert_allclose(r2.T @ r2, np.eye(3), atol=1e-9)

        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="franka_default", feel="fast")
        ctrl = Full6DoFMuJoCoController(scene="pick_cube", calibration=cal, pos_leash=0.08)

        # Continuously drive downward past floor limit and verify leash holds.
        for _ in range(80):
            ctrl.step(_sample([0.0, 0.0, -1.0, 0.0, 0.0, 0.0]), dt=0.02, n_substeps=10)
        actual_pos = ctrl.data.site_xpos[ctrl._pinch].copy()
        self.assertGreaterEqual(float(ctrl.target_pos[2]), 0.014 - 1e-9)
        self.assertLessEqual(float(np.linalg.norm(ctrl.target_pos - actual_pos)), 0.08 + 1e-5)

    def test_ur7e_all_scenes_load_reset_and_downward_orientation(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="ur_behind_base", feel="crisp")
        for scene in UR7E_SCENE_SPECS:
            ctrl = Full6DoFMuJoCoController(robot="ur7e", scene=scene, calibration=cal)
            self.assertEqual(len(ctrl._arm_dofs), 6)
            tcp = ctrl.data.site_xpos[ctrl._pinch].copy()
            self.assertTrue(np.all(np.isfinite(tcp)), msg=f"NaN tcp in ur7e {scene}")
            np.testing.assert_allclose(tcp, [0.0, 0.48, 0.19], atol=0.02)
            # Pinch Z points straight down toward table (-Z).
            self.assertLess(float(ctrl.down_rot[2, 2]), -0.99)
            np.testing.assert_allclose(ctrl.down_rot.T @ ctrl.down_rot, np.eye(3), atol=1e-6)

    def test_ur7e_full_6dof_translation_rotation_and_gripper(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="ur_behind_base", feel="crisp")
        ctrl = Full6DoFMuJoCoController(robot="ur7e", scene="pick_cube", calibration=cal)
        self.assertEqual(ctrl.control_mode, "hiqp_lead")

        # Forward push under ur_behind_base (-90 deg) -> [0, +1, 0] (+Y_base), ~7 cm/s at dyn_gain=2.0.
        p0 = ctrl.data.site_xpos[ctrl._pinch].copy()
        fwd_mapped = cal.map_raw_axes([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(fwd_mapped[:2], [0.0, 1.0], atol=1e-6)
        for _ in range(35):  # 0.70 s
            ctrl.step(_sample(fwd_mapped), dt=0.02, n_substeps=10)
        p_fwd = ctrl.data.site_xpos[ctrl._pinch].copy()
        dy = float(p_fwd[1] - p0[1])
        self.assertGreater(dy, 0.030)
        self.assertLess(dy, 0.065)

        # Right push + pull UP (+X_base, +Z_base).
        right_up_mapped = cal.map_raw_axes([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        for _ in range(35):
            ctrl.step(_sample(right_up_mapped), dt=0.02, n_substeps=10)
        p_ru = ctrl.data.site_xpos[ctrl._pinch].copy()
        self.assertGreater(float(p_ru[0] - p_fwd[0]), 0.020)
        self.assertGreater(float(p_ru[2] - p_fwd[2]), 0.020)

        # Tool-frame right-multiplication sign check: +Rz spins around tool +Z (= -world Z when pointing down).
        r0 = ctrl.data.site_xmat[ctrl._pinch].reshape(3, 3).copy()
        for _ in range(40):
            ctrl.step(_sample([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), dt=0.02, n_substeps=10)
        r1 = ctrl.data.site_xmat[ctrl._pinch].reshape(3, 3).copy()
        np.testing.assert_allclose(r1.T @ r1, np.eye(3), atol=1e-5)
        r_tool_delta = r0.T @ r1  # Tool-frame delta rotation
        cos_a = float(np.clip((np.trace(r_tool_delta) - 1.0) * 0.5, -1.0, 1.0))
        yaw_angle = float(np.arccos(cos_a))
        self.assertGreater(yaw_angle, 0.12)
        # Positive tool-Z twist: (r_tool_delta[1,0] - r_tool_delta[0,1]) > 0.
        self.assertGreater(float(r_tool_delta[1, 0] - r_tool_delta[0, 1]), 0.1)

        ctrl.relevel_orientation()
        for _ in range(35):
            ctrl.step(_sample([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dt=0.02, n_substeps=10)
        r_lvl = ctrl.data.site_xmat[ctrl._pinch].reshape(3, 3).copy()
        lvl_err = float(np.arccos(np.clip((np.trace(r_lvl @ ctrl.down_rot.T) - 1.0) * 0.5, -1.0, 1.0)))
        self.assertLess(lvl_err, 0.15)

        # Robotiq 2F-85 close lifts target_pos[2] by +0.014 m; open leaves it unchanged.
        z_before_close = float(ctrl.target_pos[2])
        ctrl.step(_sample([0.0] * 6, buttons=(False, True), gripper_command=-1), dt=0.02, n_substeps=5)
        self.assertEqual(float(ctrl.data.ctrl[ctrl._gripper]), 240.0)
        self.assertAlmostEqual(float(ctrl.target_pos[2]) - z_before_close, 0.014, places=5)

        z_before_open = float(ctrl.target_pos[2])
        ctrl.step(_sample([0.0] * 6, buttons=(True, False), gripper_command=1), dt=0.02, n_substeps=5)
        self.assertEqual(float(ctrl.data.ctrl[ctrl._gripper]), 0.0)
        self.assertAlmostEqual(float(ctrl.target_pos[2]), z_before_open, places=5)

    def test_ur7e_brake_latch_rot_modes_and_neutral_gate(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="ur_behind_base", feel="crisp")
        ctrl = Full6DoFMuJoCoController(
            robot="ur7e",
            scene="pick_cube",
            calibration=cal,
            require_neutral=True,
        )
        self.assertFalse(ctrl.neutral_seen)

        # Non-zero input ignored until neutral zero sample arrives.
        p0 = ctrl.target_pos.copy()
        ctrl.step(_sample([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), dt=0.02, n_substeps=5)
        self.assertFalse(ctrl.neutral_seen)
        np.testing.assert_allclose(ctrl.target_pos, p0, atol=1e-9)

        # Neutral sample unlocks motion.
        ctrl.step(_sample([0.0] * 6), dt=0.02, n_substeps=5)
        self.assertTrue(ctrl.neutral_seen)

        # Drive +Y then release to confirm braking stops and latches target onto actual TCP.
        for _ in range(15):
            ctrl.step(_sample([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), dt=0.02, n_substeps=10)
        self.assertTrue(ctrl.motion_active)
        for _ in range(12):
            ctrl.step(_sample([0.0] * 6), dt=0.02, n_substeps=10)
        self.assertFalse(ctrl.motion_active)
        actual_pos = ctrl.data.site_xpos[ctrl._pinch].copy()
        np.testing.assert_allclose(ctrl.target_pos, actual_pos, atol=2e-3)

        # Hotkey [O] cycles hiqp_lead rot modes: full -> yaw (5-DoF) -> off -> full.
        self.assertEqual(ctrl.rot_mode, "full")
        self.assertIn("5-DoF", ctrl.handle_keycode(ord("O")) or "")
        self.assertEqual(ctrl.rot_mode, "yaw")

        # Under 5-DoF yaw mode, pure tilt input does not rotate wrist while yaw spins.
        r_yaw0 = ctrl.target_rot.copy()
        for _ in range(8):
            ctrl.step(_sample([0.0, 0.0, 0.0, 1.0, 1.0, 0.0]), dt=0.02, n_substeps=2)
        np.testing.assert_allclose(ctrl.target_rot, r_yaw0, atol=1e-7)
        for _ in range(10):
            ctrl.step(_sample([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), dt=0.02, n_substeps=2)
        ang_yaw = float(np.arccos(np.clip((np.trace(ctrl.target_rot @ r_yaw0.T) - 1.0) * 0.5, -1.0, 1.0)))
        self.assertGreater(ang_yaw, 0.02)

        self.assertIn("off", ctrl.handle_keycode(ord("O")) or "")
        self.assertEqual(ctrl.rot_mode, "off")
        self.assertIn("full", ctrl.handle_keycode(ord("O")) or "")
        self.assertEqual(ctrl.rot_mode, "full")

    def test_ur7e_camera_relative_azimuth(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="ur_behind_base", feel="crisp")
        ctrl = Full6DoFMuJoCoController(robot="ur7e", scene="pick_cube", calibration=cal, camera_relative=True)
        fwd_mapped = cal.map_raw_axes([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # [0, +1, 0] (+Y_base)

        # Default UR7e camera azimuth=90.0 is identity -> +Y_base.
        p0 = ctrl.target_pos.copy()
        for _ in range(12):
            ctrl.step(_sample(fwd_mapped), dt=0.02, cam_azimuth_deg=90.0, n_substeps=2)
        self.assertGreater(float(ctrl.target_pos[1] - p0[1]), 0.01)

        # Orbit camera +90 deg (azimuth=180.0) -> +Y_base input rotates to -X_base.
        ctrl.reset()
        p1 = ctrl.target_pos.copy()
        for _ in range(12):
            ctrl.step(_sample(fwd_mapped), dt=0.02, cam_azimuth_deg=180.0, n_substeps=2)
        self.assertLess(float(ctrl.target_pos[0] - p1[0]), -0.01)


if __name__ == "__main__":
    unittest.main()
