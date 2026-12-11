"""Offline unit tests for Linux hidraw / cython-hidapi SpaceMouse driver & MuJoCo teleop controller."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
from struct import pack
import tempfile
import unittest

import numpy as np

from cover.envs import make_task_env
from cover.real_robot.spacemouse_driver import (
    HidApiSpaceMouse,
    _HidrawDevice,
    _load_calibration_cls,
    decode_hid_packet,
    enumerate_hidraw_devices,
    parse_hidraw_uevent,
    state_to_base_axes,
)
from experiments.usb_insertion.teleop_spacemouse_sim import SimTeleopController


class _FakeHidDevice:
    def __init__(self, *, fail_open: bool = False) -> None:
        self.packets: deque[list[int] | bytes] = deque()
        self.fail_open = fail_open
        self.closed = False

    def open_path(self, _path) -> None:
        if self.fail_open:
            raise OSError("open failed")

    def open(self, _vid: int, _pid: int) -> None:
        if self.fail_open:
            raise OSError("open failed")

    def set_nonblocking(self, _flag: int) -> None:
        pass

    def read(self, _size: int):
        return self.packets.popleft() if self.packets else []

    def close(self) -> None:
        self.closed = True


class SpaceMouseSimDriverTests(unittest.TestCase):
    def test_decode_hid_packet_combined_and_split_channels(self):
        # Combined 13-byte Wireless BT packet (matches test_ur_spacemouse_input.py values).
        st1: dict = {}
        pkt = pack("<B6h", 1, 700, 350, -350, 175, 350, -350)
        upd_ax, upd_bt = decode_hid_packet(pkt, st1)
        self.assertTrue(upd_ax and not upd_bt)
        np.testing.assert_allclose(state_to_base_axes(st1), [1.0, 1.0, 1.0, 1.0, 0.5, 1.0], atol=1e-6)

        # Split channel 1 + channel 2 (SpaceMouse Compact / Navigator).
        st2: dict = {}
        decode_hid_packet(pack("<B3h", 1, 175, -350, -175), st2)
        decode_hid_packet(pack("<B3h", 2, 350, 175, -175), st2)
        np.testing.assert_allclose(state_to_base_axes(st2), [-1.0, 0.5, 0.5, 0.5, 1.0, 0.5], atol=1e-6)

        # Channel 3 buttons.
        _, u_b1 = decode_hid_packet(bytes([3, 1, 0, 0, 0]), st2)
        self.assertTrue(u_b1)
        self.assertEqual(st2["buttons"], (True, False))
        decode_hid_packet(bytes([3, 2, 0, 0, 0]), st2)
        self.assertEqual(st2["buttons"], (False, True))

    def test_hidapi_spacemouse_mocked_rotation_swap_and_udev_error(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(
            standpoint="ur_behind_base",
            feel="crisp",
            swap_gripper_buttons=True,
        )
        fake_dev = _FakeHidDevice()
        enum_list = [
            {
                "path": b"1-1.4:1.0",
                "vendor_id": 0x256F,
                "product_id": 0xC63A,
                "product_string": "3Dconnexion SpaceMouse Wireless BT",
            }
        ]
        mouse = HidApiSpaceMouse(
            calibration=cal,
            device_factory=lambda: fake_dev,
            enumerate_fn=lambda *a: enum_list,
        )
        self.addCleanup(mouse.close)
        self.assertEqual(mouse.device_name, "SpaceMouse Wireless BT")

        # HID y=-350 -> raw base=[-1, 0] -> ur_behind_base (-90deg) rotates to [0, +1] (+Y_base).
        fake_dev.packets.append(pack("<B6h", 1, 0, -350, 0, 0, 0, 0))
        s_fwd = mouse.read()
        np.testing.assert_allclose(s_fwd.axes[:2], [0.0, 1.0], atol=1e-6)

        # Hot-swap calibration to franka_default (0 deg).
        mouse.set_calibration(SpaceMouseCalibration.from_presets(standpoint="franka_default", feel="crisp"))
        fake_dev.packets.append(pack("<B6h", 1, 0, -350, 0, 0, 0, 0))
        s_franka = mouse.read()
        np.testing.assert_allclose(s_franka.axes[:2], [-1.0, 0.0], atol=1e-6)

        # Button tap edge under swap_gripper_buttons=True.
        mouse.set_calibration(cal)
        fake_dev.packets.extend([bytes([3, 1, 0, 0, 0]), bytes([3, 0, 0, 0, 0])])
        s_btn = mouse.read()
        self.assertEqual(s_btn.buttons, (False, False))
        self.assertEqual(s_btn.gripper_command, -1)

        # Permission error produces actionable udev rules message.
        with self.assertRaisesRegex(PermissionError, "99-spacemouse.rules"):
            HidApiSpaceMouse(
                calibration=cal,
                device_factory=lambda: _FakeHidDevice(fail_open=True),
                enumerate_fn=lambda *a: enum_list,
            )

    def test_sim_teleop_controller_pick_cube_and_usb_insertion(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="franka_default", feel="crisp")
        fake_dev = _FakeHidDevice()
        enum_list = [{"path": b"sim", "vendor_id": 0x256F, "product_id": 0xC63A}]
        mouse = HidApiSpaceMouse(
            calibration=cal,
            device_factory=lambda: fake_dev,
            enumerate_fn=lambda *a: enum_list,
        )
        self.addCleanup(mouse.close)
        ctrl = SimTeleopController(cal)

        # Test 4-DoF pick_cube: Right button closes gripper (+1.0), Left button opens (-1.0).
        pick_env = make_task_env("pick_cube", render_size=64)
        self.addCleanup(pick_env.close)
        pick_env.reset(seed=19)
        fake_dev.packets.append(pack("<B6h", 1, 0, 0, -350, 0, 0, 0))  # z=+1 -> UP
        fake_dev.packets.append(bytes([3, 2, 0, 0, 0]))  # right button -> CLOSE
        act_close = ctrl.step_action(mouse.read(), task="pick_cube", dt=0.04)
        self.assertEqual(act_close.shape, (4,))
        self.assertGreater(act_close[2], 0.5)
        self.assertEqual(act_close[3], 1.0)
        pick_env.step(act_close)

        # Test 3-DoF usb_insertion: Z=+1 (pull UP) maps to negative depth action (retract).
        usb_env = make_task_env("usb_insertion", render_size=64)
        self.addCleanup(usb_env.close)
        usb_env.reset(seed=19)
        ctrl.reset_state()
        fake_dev.packets.append(pack("<B6h", 1, 0, 0, -350, 0, 0, 0))
        act_usb = ctrl.step_action(mouse.read(), task="usb_insertion", dt=0.04)
        self.assertEqual(act_usb.shape, (3,))
        self.assertLess(act_usb[2], -0.5)
        usb_env.step(act_usb)

        # Neutral zero input quickly brakes filtered output to 0.0 under crisp preset.
        fake_dev.packets.append(pack("<B6h", 1, 0, 0, 0, 0, 0, 0))
        zero_sample = mouse.read()
        for _ in range(5):
            act_brake = ctrl.step_action(zero_sample, task="usb_insertion", dt=0.04)
        np.testing.assert_allclose(act_brake, np.zeros(3), atol=1e-6)

    def test_parse_hidraw_uevent_and_enumerate_sysfs(self):
        self.assertIsNone(parse_hidraw_uevent("HID_NAME=NoIdHere\n"))
        self.assertIsNone(parse_hidraw_uevent("HID_ID=0003:ZZZZ:0001\n"))

        with tempfile.TemporaryDirectory() as tmp:
            sys_root = Path(tmp) / "hidraw"
            dev_root = Path(tmp) / "dev"
            dev_root.mkdir()
            for name, hid_id, hid_name, phys in [
                ("hidraw0", "0003:00001532:000000C1", "Razer Mouse", "usb-1/input0"),
                ("hidraw10", "0003:0000256F:0000C63A", "3Dconnexion SpaceMouse Wireless BT", "usb-1.4/input1"),
                ("hidraw8", "0003:0000256F:0000C63A", "3Dconnexion SpaceMouse Wireless BT", "usb-1.4/input0"),
            ]:
                uev = sys_root / name / "device" / "uevent"
                uev.parent.mkdir(parents=True)
                uev.write_text(
                    f"HID_ID={hid_id}\nHID_NAME={hid_name}\nHID_PHYS={phys}\n",
                    encoding="utf-8",
                )

            all_devs = enumerate_hidraw_devices(sysfs_root=sys_root, dev_root=dev_root)
            self.assertEqual(len(all_devs), 3)

            sm_devs = enumerate_hidraw_devices(
                0x256F,
                0xC63A,
                sysfs_root=sys_root,
                dev_root=dev_root,
            )
            self.assertEqual([d["path"] for d in sm_devs], [str(dev_root / "hidraw8"), str(dev_root / "hidraw10")])
            self.assertEqual(sm_devs[0]["product_string"], "3Dconnexion SpaceMouse Wireless BT")
            self.assertEqual(sm_devs[0]["backend"], "hidraw")

    def test_hidraw_device_nonblocking_pipe_and_spacemouse_read(self):
        SpaceMouseCalibration, _ = _load_calibration_cls()
        cal = SpaceMouseCalibration.from_presets(standpoint="ur_behind_base", feel="crisp")
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        self.addCleanup(lambda: os.close(w_fd))

        class _PipeBackedHidraw(_HidrawDevice):
            def open_path(self, _path) -> None:
                pass

        pipe_dev = _PipeBackedHidraw(fd=r_fd)
        self.addCleanup(pipe_dev.close)

        mouse = HidApiSpaceMouse(
            calibration=cal,
            device_factory=lambda: pipe_dev,
            enumerate_fn=lambda *a: [
                {"path": "/dev/hidraw8", "vendor_id": 0x256F, "product_id": 0xC63A}
            ],
        )
        self.addCleanup(mouse.close)

        # Empty non-blocking pipe returns b"" without raising BlockingIOError.
        self.assertEqual(pipe_dev.read(64), b"")

        os.write(w_fd, pack("<B6h", 1, 0, -350, 0, 0, 0, 0))
        s_axes = mouse.read()
        np.testing.assert_allclose(s_axes.axes[:2], [0.0, 1.0], atol=1e-6)

        os.write(w_fd, bytes([3, 1, 0, 0, 0]))
        s_btn1 = mouse.read()
        self.assertEqual(s_btn1.buttons, (True, False))
        self.assertEqual(s_btn1.gripper_command, 1)

        pipe_dev.close()
        pipe_dev.close()  # Idempotent close.


if __name__ == "__main__":
    unittest.main()
