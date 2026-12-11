"""Linux hidraw + cython-hidapi SpaceMouse driver compatible with CoVeR & UR7e calibration."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any

import numpy as np

KNOWN_3DCONNEXION_PIDS: dict[tuple[int, int], str] = {
    (0x256F, 0xC63A): "SpaceMouse Wireless BT",
    (0x256F, 0xC62E): "SpaceMouse Wireless",
    (0x256F, 0xC62F): "SpaceMouse Wireless Receiver",
    (0x256F, 0xC652): "3Dconnexion Universal Receiver",
    (0x256F, 0xC635): "SpaceMouse Compact",
    (0x256F, 0xC632): "SpaceMouse Pro Wireless",
    (0x256F, 0xC641): "SpaceMouse USB",
    (0x046D, 0xC626): "SpaceNavigator",
    (0x046D, 0xC62B): "SpaceMouse Pro",
}

UDEV_HINT = (
    "无法打开 SpaceMouse HID 设备（通常因 /dev/hidraw* 或 /dev/bus/usb/* 默认为 root 权限）。请执行一次下面命令解锁权限后重试：\n"
    "  printf 'KERNEL==\"hidraw*\", ATTRS{idVendor}==\"256f\", MODE=\"0666\"\\n"
    "SUBSYSTEM==\"usb\", ATTR{idVendor}==\"256f\", MODE=\"0666\"\\n' | "
    "sudo tee /etc/udev/rules.d/99-spacemouse.rules\n"
    "  sudo udevadm control --reload-rules && sudo udevadm trigger"
)


_HIDRAW_INDEX_RE = re.compile(r"^hidraw(\d+)$")


def parse_hidraw_uevent(text: str) -> dict[str, Any] | None:
    """Parse ``/sys/class/hidraw/hidrawN/device/uevent`` into VID/PID metadata."""
    kv: dict[str, str] = {}
    for line in str(text).splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()
    hid_id = kv.get("HID_ID", "")
    parts = hid_id.split(":")
    if len(parts) != 3:
        return None
    try:
        vendor_id = int(parts[1], 16)
        product_id = int(parts[2], 16)
    except ValueError:
        return None
    return {
        "vendor_id": vendor_id,
        "product_id": product_id,
        "product_string": kv.get("HID_NAME", ""),
        "phys": kv.get("HID_PHYS", ""),
    }


def enumerate_hidraw_devices(
    vendor_id: int | None = None,
    product_id: int | None = None,
    *,
    sysfs_root: str | Path = "/sys/class/hidraw",
    dev_root: str | Path = "/dev",
) -> list[dict[str, Any]]:
    """Enumerate Linux ``/dev/hidraw*`` HID nodes from sysfs uevent files."""
    sys_dir = Path(sysfs_root)
    if not sys_dir.is_dir():
        return []

    def _sort_key(p: Path) -> tuple[int, str]:
        m = _HIDRAW_INDEX_RE.match(p.name)
        return (int(m.group(1)) if m else sys.maxsize, p.name)

    try:
        entries = sorted(sys_dir.iterdir(), key=_sort_key)
    except OSError:
        return []

    matches: list[dict[str, Any]] = []
    dev_dir = Path(dev_root)
    for entry in entries:
        if not entry.name.startswith("hidraw"):
            continue
        uevent_path = entry / "device" / "uevent"
        try:
            text = uevent_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        parsed = parse_hidraw_uevent(text)
        if parsed is None:
            continue
        vid = int(parsed["vendor_id"])
        pid = int(parsed["product_id"])
        if vendor_id is not None and vid != int(vendor_id):
            continue
        if product_id is not None and pid != int(product_id):
            continue
        matches.append(
            {
                "path": str(dev_dir / entry.name),
                "vendor_id": vid,
                "product_id": pid,
                "product_string": str(parsed.get("product_string", "")),
                "phys": str(parsed.get("phys", "")),
                "backend": "hidraw",
            }
        )
    # Prefer primary /input0 interfaces first when multiple hidraw nodes share VID/PID.
    matches.sort(key=lambda item: (0 if str(item.get("phys", "")).endswith("/input0") else 1))
    return matches


class _HidrawDevice:
    """Minimal non-blocking ``/dev/hidrawN`` reader matching the hidapi `.read`/`.close` interface."""

    def __init__(self, fd: int | None = None) -> None:
        self._fd: int | None = fd

    def open_path(self, path: str | bytes) -> None:
        dev_path = path.decode("utf-8", errors="replace") if isinstance(path, (bytes, bytearray)) else str(path)
        self._fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)

    def set_nonblocking(self, _flag: int) -> None:
        if self._fd is not None and hasattr(os, "set_blocking"):
            os.set_blocking(self._fd, False)

    def read(self, size: int = 64) -> bytes:
        if self._fd is None:
            return b""
        try:
            return os.read(self._fd, int(size))
        except BlockingIOError:
            return b""

    def close(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            os.close(fd)


@dataclass(frozen=True)
class SpaceMouseSample:
    """Single SpaceMouse sample matching ur_input.SpaceMouseSample contract."""

    axes: np.ndarray
    buttons: tuple[bool, bool]
    axis_time: float | None
    gripper_command: int = 0


def _load_calibration_cls():
    hil_infra = Path(os.environ.get("HIL_SERL_ROOT", str(Path.home() / "hil-serl-main"))) / "serl_robot_infra"
    if hil_infra.is_dir() and str(hil_infra) not in sys.path:
        sys.path.insert(0, str(hil_infra))
    from franka_env.spacemouse.calibration import (  # type: ignore
        SpaceMouseCalibration,
        load_spacemouse_calibration,
    )

    return SpaceMouseCalibration, load_spacemouse_calibration


def decode_hid_packet(
    packet: bytes | bytearray | list[int],
    state: dict[str, Any],
    *,
    axis_scale: float = 350.0,
) -> tuple[bool, bool]:
    """Decode one 3Dconnexion HID packet into mutable state dict.

    Returns ``(updated_axes, updated_buttons)``.
    Matches ``hil-serl-main/serl_robot_infra/franka_env/spacemouse/pyspacemouse.py``
    channel/sign conventions bit-for-bit.
    """
    raw = bytes(int(b) & 0xFF for b in packet)
    if not raw:
        return False, False
    ch = raw[0]
    if ch == 1 and len(raw) >= 13:
        x, y, z, pitch, roll, yaw = struct.unpack_from("<6h", raw, 1)
        inv = 1.0 / float(axis_scale)
        state["x"] = float(x) * inv
        state["y"] = float(-y) * inv
        state["z"] = float(-z) * inv
        state["pitch"] = float(-pitch) * inv
        state["roll"] = float(-roll) * inv
        state["yaw"] = float(yaw) * inv
        return True, False
    if ch == 1 and len(raw) >= 7:
        x, y, z = struct.unpack_from("<3h", raw, 1)
        inv = 1.0 / float(axis_scale)
        state["x"] = float(x) * inv
        state["y"] = float(-y) * inv
        state["z"] = float(-z) * inv
        return True, False
    if ch == 2 and len(raw) >= 7:
        pitch, roll, yaw = struct.unpack_from("<3h", raw, 1)
        inv = 1.0 / float(axis_scale)
        state["pitch"] = float(-pitch) * inv
        state["roll"] = float(-roll) * inv
        state["yaw"] = float(yaw) * inv
        return True, False
    if ch == 3 and len(raw) >= 2:
        bits = raw[1]
        state["buttons"] = (bool(bits & 0x01), bool(bits & 0x02))
        return False, True
    return False, False


def state_to_base_axes(state: dict[str, Any]) -> np.ndarray:
    """Convert decoded SpaceMouse state into HIL-SERL base axis order [-y, x, z, -roll, -pitch, -yaw]."""
    return np.clip(
        [
            -float(state.get("y", 0.0)),
            float(state.get("x", 0.0)),
            float(state.get("z", 0.0)),
            -float(state.get("roll", 0.0)),
            -float(state.get("pitch", 0.0)),
            -float(state.get("yaw", 0.0)),
        ],
        -1.0,
        1.0,
    ).astype(float)


class HidApiSpaceMouse:
    """Non-blocking SpaceMouse reader using Linux ``/dev/hidraw*`` (preferred) or ``hid`` + shared calibration."""

    def __init__(
        self,
        calibration: Any = None,
        *,
        vendor_id: int | None = None,
        product_id: int | None = None,
        auto_load: bool = True,
        device_factory: Any = None,
        enumerate_fn: Any = None,
        prefer_hidraw: bool = True,
    ) -> None:
        SpaceMouseCalibration, load_spacemouse_calibration = _load_calibration_cls()
        if isinstance(calibration, SpaceMouseCalibration):
            self.calibration = calibration
            self.calibration_path = None
        elif calibration is not None:
            self.calibration, self.calibration_path = load_spacemouse_calibration(calibration, strict=True)
        elif auto_load:
            self.calibration, self.calibration_path = load_spacemouse_calibration(None)
        else:
            self.calibration = SpaceMouseCalibration.identity()
            self.calibration_path = None

        dev: Any = None
        dev_info: dict[str, Any] | None = None
        backend = "hidapi"

        if device_factory is not None or enumerate_fn is not None:
            if enumerate_fn is None or device_factory is None:
                import hid  # type: ignore

                if enumerate_fn is None:
                    enumerate_fn = hid.enumerate
                if device_factory is None:
                    device_factory = hid.device
            dev_info = self._select_device(enumerate_fn, vendor_id=vendor_id, product_id=product_id)
            dev = self._open_device(device_factory, dev_info)
        else:
            hidraw_error: tuple[dict[str, Any], OSError] | None = None
            if prefer_hidraw and sys.platform.startswith("linux"):
                try:
                    candidate_info = self._select_device(
                        enumerate_hidraw_devices,
                        vendor_id=vendor_id,
                        product_id=product_id,
                    )
                except RuntimeError:
                    candidate_info = None
                if candidate_info is not None:
                    try:
                        dev = self._open_device(_HidrawDevice, candidate_info)
                        dev_info = candidate_info
                        backend = "hidraw"
                    except PermissionError as exc:
                        hidraw_error = (candidate_info, exc)
                    except OSError as exc:
                        hidraw_error = (candidate_info, exc)

            if dev is None:
                try:
                    import hid  # type: ignore
                except Exception as import_exc:
                    if hidraw_error is not None:
                        raise hidraw_error[1] from import_exc
                    raise RuntimeError("No usable SpaceMouse HID backend available") from import_exc

                try:
                    dev_info = self._select_device(hid.enumerate, vendor_id=vendor_id, product_id=product_id)
                except RuntimeError:
                    if hidraw_error is not None:
                        raise hidraw_error[1]
                    raise
                try:
                    dev = self._open_device(hid.device, dev_info)
                    backend = "hidapi"
                except PermissionError:
                    if hidraw_error is not None:
                        raise hidraw_error[1]
                    raise

        assert dev_info is not None
        self._dev = dev
        self.backend = backend
        self.device_name = str(dev_info["name"])
        self.device_path = dev_info.get("path")
        self._state: dict[str, Any] = {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "buttons": (False, False),
        }
        self._axis_time: float | None = None
        self._prev_buttons: tuple[bool, bool] = (False, False)

    @staticmethod
    def _open_device(device_factory: Any, dev_info: dict[str, Any]) -> Any:
        dev = device_factory()
        try:
            if dev_info.get("path"):
                dev.open_path(dev_info["path"])
            else:
                dev.open(int(dev_info["vendor_id"]), int(dev_info["product_id"]))
            dev.set_nonblocking(1)
        except OSError as exc:
            try:
                dev.close()
            except Exception:
                pass
            raise PermissionError(
                f"Failed to open {dev_info['name']} ({dev_info['vendor_id']:#06x}:{dev_info['product_id']:#06x}): "
                f"{exc}\n{UDEV_HINT}"
            ) from exc
        return dev

    @staticmethod
    def _select_device(
        enumerate_fn: Any,
        *,
        vendor_id: int | None,
        product_id: int | None,
    ) -> dict[str, Any]:
        if vendor_id is not None and product_id is not None:
            candidates = enumerate_fn(int(vendor_id), int(product_id))
            if candidates:
                info = dict(candidates[0])
                info["name"] = KNOWN_3DCONNEXION_PIDS.get(
                    (int(vendor_id), int(product_id)),
                    info.get("product_string") or "3Dconnexion SpaceMouse",
                )
                return info
            raise RuntimeError(f"Requested SpaceMouse {vendor_id:#06x}:{product_id:#06x} not found")

        all_devs = list(enumerate_fn())
        # Prioritize exact known PIDs, then any 3Dconnexion vendor 0x256F device.
        for d in all_devs:
            key = (int(d.get("vendor_id", 0)), int(d.get("product_id", 0)))
            if key in KNOWN_3DCONNEXION_PIDS:
                info = dict(d)
                info["name"] = KNOWN_3DCONNEXION_PIDS[key]
                return info
        for d in all_devs:
            if int(d.get("vendor_id", 0)) == 0x256F:
                info = dict(d)
                info["name"] = str(d.get("product_string") or "3Dconnexion SpaceMouse")
                return info
        raise RuntimeError("No 3Dconnexion SpaceMouse HID device detected")

    def set_calibration(self, calibration: Any) -> None:
        self.calibration = calibration

    def read_raw(self) -> SpaceMouseSample:
        gripper_command = 0
        for _ in range(256):
            pkt = self._dev.read(64)
            if not pkt:
                return SpaceMouseSample(
                    axes=state_to_base_axes(self._state),
                    buttons=self._prev_buttons,
                    axis_time=self._axis_time,
                    gripper_command=gripper_command,
                )
            upd_axes, upd_btn = decode_hid_packet(pkt, self._state)
            if upd_axes:
                self._axis_time = time.monotonic()
            if upd_btn:
                left, right = self._state["buttons"]
                if left and not right and not self._prev_buttons[0]:
                    gripper_command = 1
                elif right and not left and not self._prev_buttons[1]:
                    gripper_command = -1
                self._prev_buttons = (left, right)
        raise RuntimeError("SpaceMouse HID reports cannot be drained")

    def read(self) -> SpaceMouseSample:
        raw = self.read_raw()
        axes = self.calibration.map_raw_axes(raw.axes)
        buttons, gripper_command = self.calibration.map_buttons(raw.buttons, raw.gripper_command)
        return SpaceMouseSample(
            axes=axes,
            buttons=buttons,
            axis_time=raw.axis_time,
            gripper_command=gripper_command,
        )

    def close(self) -> None:
        if getattr(self, "_dev", None) is not None:
            try:
                self._dev.close()
            except Exception:
                pass
            self._dev = None
