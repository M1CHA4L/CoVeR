"""Offline unit tests for UR7e SpaceMouse orientation, feel shaping, and calibration wizard."""
from __future__ import annotations

from math import expm1
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

_HIL_INFRA = Path(os.environ.get("HIL_SERL_ROOT", str(Path.home() / "hil-serl-main"))) / "serl_robot_infra"
if _HIL_INFRA.is_dir() and str(_HIL_INFRA) not in sys.path:
    sys.path.insert(0, str(_HIL_INFRA))

from franka_env.spacemouse.calibration import (  # noqa: E402
    SpaceMouseCalibration,
    load_spacemouse_calibration,
    solve_xy_yaw_from_forward_push,
)


@unittest.skipUnless(_HIL_INFRA.is_dir(), "hil-serl-main serl_robot_infra not present")
class SpaceMouseCalibrationTests(unittest.TestCase):
    def test_identity_calibration_is_exact_noop(self):
        cal = SpaceMouseCalibration.identity()
        raw = np.array([-0.5, 0.25, 0.8, 0.5, -0.5, 0.3], dtype=float)
        mapped = cal.map_raw_axes(raw)
        np.testing.assert_allclose(mapped, raw, atol=1e-12)

        # Zero deadzone cuts below 0.08 / 0.12 without rescaling above threshold.
        sub = np.array([0.07, 0.09, -0.079, 0.20, -0.40, 0.11], dtype=float)
        shaped = cal.shape_axes(sub, allow_yaw=True, allow_tilt=True)
        self.assertEqual(shaped[0], 0.0)
        self.assertAlmostEqual(shaped[1], 0.09, places=9)
        self.assertEqual(shaped[2], 0.0)
        self.assertEqual(shaped[3], 0.0)
        self.assertAlmostEqual(shaped[4], -(0.40 - 0.28) / (1.0 - 0.28), places=9)
        self.assertEqual(shaped[5], 0.0)

    def test_standpoint_presets_and_forward_push_solver(self):
        # Raw Franka forward push is [-1, 0]; right push is [0, +1].
        cal_behind = SpaceMouseCalibration.from_presets(standpoint="ur_behind_base", feel="crisp")
        fwd = cal_behind.map_raw_axes(np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        right = cal_behind.map_raw_axes(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(fwd[:2], [0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(right[:2], [1.0, 0.0], atol=1e-9)

        cal_facing = SpaceMouseCalibration.from_presets(standpoint="ur_facing_arm", feel="crisp")
        fwd_f = cal_facing.map_raw_axes(np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        right_f = cal_facing.map_raw_axes(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(fwd_f[:2], [0.0, -1.0], atol=1e-9)
        np.testing.assert_allclose(right_f[:2], [-1.0, 0.0], atol=1e-9)

        # Solver accurately recovers -90, +90, 0, 180 from measured pushes.
        self.assertAlmostEqual(
            solve_xy_yaw_from_forward_push(np.array([-0.9, 0.1]), np.array([0.0, 1.0]), snap_deg=90.0),
            -90.0,
        )
        self.assertAlmostEqual(
            solve_xy_yaw_from_forward_push(np.array([-0.9, -0.1]), np.array([0.0, -1.0]), snap_deg=90.0),
            90.0,
        )
        self.assertAlmostEqual(
            solve_xy_yaw_from_forward_push(np.array([-1.0, 0.0]), np.array([-1.0, 0.0]), snap_deg=90.0),
            0.0,
        )
        self.assertAlmostEqual(
            solve_xy_yaw_from_forward_push(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), snap_deg=90.0),
            180.0,
        )

    def test_feel_shaping_deadzone_rescale_expo_and_zero_offset(self):
        cal = SpaceMouseCalibration.from_presets(
            standpoint="franka_default",
            feel="crisp",
            zero_offset=(0.05, -0.04, 0.0, 0.0, 0.0, 0.0),
        )
        # Resting sample at zero_offset cancels to exactly 0 after mapping + shaping.
        resting = cal.map_raw_axes(np.array([0.05, -0.04, 0.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(resting, np.zeros(6), atol=1e-12)

        # At deadzone edge (0.10 + eps), continuous rescaling starts near 0 (no jump to 0.10).
        just_above = cal.shape_axes(np.array([0.1001, 0.55, 1.0, 0.0, 0.0, 0.0]))
        self.assertGreater(just_above[0], 0.0)
        self.assertLess(just_above[0], 1e-4)

        # Expo > 1 suppresses small/mid deflections relative to linear u = (0.55 - 0.10) / 0.90 = 0.5.
        expected_mid = 0.5**cal.expo_xyz
        self.assertAlmostEqual(just_above[1], expected_mid, places=7)
        self.assertLess(just_above[1], 0.5)
        # Full deflection reaches exact 1.0.
        self.assertAlmostEqual(just_above[2], 1.0, places=9)

    def test_crisp_brake_stops_faster_than_legacy_and_zero_tau_halts_immediately(self):
        def simulate_brake_steps(cal: SpaceMouseCalibration, dt: float = 0.02) -> int:
            filt = 1.0
            for step in range(1, 50):
                alpha = 1.0 if cal.brake_filter_tau_s <= 0.0 else -expm1(-dt / cal.brake_filter_tau_s)
                filt += alpha * (0.0 - filt)
                if abs(filt) <= cal.brake_stop_fraction:
                    return step
            return 50

        legacy = SpaceMouseCalibration.identity()
        crisp = SpaceMouseCalibration.from_presets(standpoint="ur_behind_base", feel="crisp")
        instant = SpaceMouseCalibration.from_presets(
            standpoint="ur_behind_base",
            feel="crisp",
            brake_filter_tau_s=0.0,
        )
        self.assertLess(simulate_brake_steps(crisp), simulate_brake_steps(legacy))
        self.assertEqual(simulate_brake_steps(instant), 1)

    def test_button_swap_and_json_roundtrip(self):
        cal = SpaceMouseCalibration.from_presets(
            standpoint="ur_behind_base",
            feel="precision",
            axis_signs=(1.0, 1.0, -1.0, 1.0, 1.0, -1.0),
            swap_gripper_buttons=True,
        )
        self.assertEqual(cal.map_buttons((True, False), 1), ((False, True), -1))
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "cal.json"
            cal.save(out_path)
            loaded, used_path = load_spacemouse_calibration(out_path)
            self.assertEqual(used_path, out_path)
            self.assertEqual(loaded.to_dict(), cal.to_dict())

        # Env override works when no explicit path is passed.
        with TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "env_cal.json"
            cal.save(env_path)
            old_env = os.environ.get("SPACEMOUSE_CALIBRATION_PATH")
            os.environ["SPACEMOUSE_CALIBRATION_PATH"] = str(env_path)
            try:
                loaded_env, used_env = load_spacemouse_calibration(None)
                self.assertEqual(used_env, env_path)
                self.assertEqual(loaded_env.xy_yaw_deg, -90.0)
            finally:
                if old_env is None:
                    os.environ.pop("SPACEMOUSE_CALIBRATION_PATH", None)
                else:
                    os.environ["SPACEMOUSE_CALIBRATION_PATH"] = old_env

    def test_calibrate_cli_no_hardware_preset_writes_valid_json(self):
        scripts_dir = _HIL_INFRA / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from calibrate_ur_spacemouse import main as cal_main  # type: ignore

        with TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "spacemouse_calibration.json"
            cal_main(
                [
                    "--output",
                    str(out_file),
                    "--standpoint",
                    "ur_behind_base",
                    "--feel",
                    "crisp",
                    "--invert-z",
                    "--swap-buttons",
                    "--no-hardware",
                ]
            )
            loaded, _ = load_spacemouse_calibration(out_file)
            self.assertEqual(loaded.xy_yaw_deg, -90.0)
            self.assertEqual(loaded.feel_preset, "crisp")
            self.assertEqual(loaded.axis_signs[2], -1.0)
            self.assertTrue(loaded.swap_gripper_buttons)


if __name__ == "__main__":
    unittest.main()
