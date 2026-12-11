#!/usr/bin/env python3
"""Live MuJoCo SpaceMouse teleoperation & feel-tuning sandbox.

Lets you test real 3Dconnexion SpaceMouse hardware (via cython-hidapi `hid`)
directly on MuJoCo continuous-control tasks (`pick_cube`, `usb_insertion`,
`place_in_bin`, `push_cube`), tune XY alignment / feel / braking / speed live
with hotkeys, and save the calibration JSON shared with real UR7e HiL-SERL.
"""
from __future__ import annotations

import argparse
from math import expm1
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cover.envs import TASK_SPECS, make_task_env
from cover.envs.tabletop_envs import two_view_frame
from cover.real_robot.spacemouse_driver import (
    HidApiSpaceMouse,
    SpaceMouseSample,
    _load_calibration_cls,
)

SUPPORTED_TASKS = ("pick_cube", "usb_insertion", "place_in_bin", "push_cube")
STANDPOINT_KEYS = ("franka_default", "ur_behind_base", "ur_facing_arm", "franka_opposite")
FEEL_KEYS = ("crisp", "precision", "fast", "legacy")


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


class _KeyboardFallbackMouse:
    """Optional WASD+R/F fallback when running UI without physical SpaceMouse."""

    def __init__(self, calibration: Any) -> None:
        self.calibration = calibration
        self.calibration_path = None
        self.device_name = "Keyboard Fallback (No HID)"
        self._keys: set[str] = set()
        self._gripper_cmd = 0
        self._buttons = (False, False)

    def set_calibration(self, calibration: Any) -> None:
        self.calibration = calibration

    def on_key_press(self, ks: str) -> None:
        self._keys.add(ks)
        if ks in ("o", "bracketleft"):
            self._gripper_cmd = 1
            self._buttons = (True, False)
        elif ks in ("p", "bracketright"):
            self._gripper_cmd = -1
            self._buttons = (False, True)

    def on_key_release(self, ks: str) -> None:
        self._keys.discard(ks)
        if ks in ("o", "bracketleft", "p", "bracketright"):
            self._buttons = (False, False)

    def read_raw(self) -> SpaceMouseSample:
        # Output Franka-base axes matching HidApiSpaceMouse.read_raw()
        fwd = float("w" in self._keys) - float("s" in self._keys)
        right = float("d" in self._keys) - float("a" in self._keys)
        up = float("r" in self._keys or "up" in self._keys) - float("f" in self._keys or "down" in self._keys)
        raw_base = np.array([-fwd, right, up, 0.0, 0.0, 0.0], dtype=float)
        gcmd = self._gripper_cmd
        self._gripper_cmd = 0
        return SpaceMouseSample(axes=raw_base, buttons=self._buttons, axis_time=time.monotonic(), gripper_command=gcmd)

    def read(self) -> SpaceMouseSample:
        raw = self.read_raw()
        axes = self.calibration.map_raw_axes(raw.axes)
        btns, gcmd = self.calibration.map_buttons(raw.buttons, raw.gripper_command)
        return SpaceMouseSample(axes=axes, buttons=btns, axis_time=raw.axis_time, gripper_command=gcmd)

    def close(self) -> None:
        pass


class SimTeleopController:
    """Applies UR7e TeleopSession shaping + LPF + gripper latch to MuJoCo task actions."""

    def __init__(self, calibration: Any) -> None:
        self.calibration = calibration
        self.axes_filt = np.zeros(6, dtype=float)
        self.last_raw = np.zeros(6, dtype=float)
        self.last_shaped = np.zeros(6, dtype=float)
        self.gripper_closed = False

    def reset_state(self) -> None:
        self.axes_filt.fill(0.0)
        self.last_raw.fill(0.0)
        self.last_shaped.fill(0.0)
        self.gripper_closed = False

    def step_action(
        self,
        sample: SpaceMouseSample,
        *,
        task: str,
        dt: float,
        raw_axes: np.ndarray | None = None,
    ) -> np.ndarray:
        # sample from HidApiSpaceMouse.read() is already calibration-mapped (matches TeleopSession.step).
        self.last_raw = np.asarray(sample.axes if raw_axes is None else raw_axes, dtype=float).copy()
        shaped = self.calibration.shape_axes(sample.axes, allow_yaw=False, allow_tilt=False)
        self.last_shaped = shaped.copy()

        moving = bool(np.any(shaped))
        tau = float(self.calibration.input_filter_tau_s if moving else self.calibration.brake_filter_tau_s)
        alpha = 1.0 if tau <= 0.0 else -expm1(-max(1e-4, float(dt)) / tau)
        self.axes_filt += alpha * (shaped - self.axes_filt)
        if not moving and float(np.max(np.abs(self.axes_filt))) <= float(self.calibration.brake_stop_fraction):
            self.axes_filt.fill(0.0)

        left_btn, right_btn = sample.buttons
        if sample.gripper_command > 0 or (left_btn and not right_btn):
            self.gripper_closed = False
        elif sample.gripper_command < 0 or (right_btn and not left_btn):
            self.gripper_closed = True

        pos_scale = float(self.calibration.position_scale_m) if self.calibration.position_scale_m is not None else 0.035
        speed_gain = float(np.clip(pos_scale / 0.035, 0.25, 2.0))
        vx, vy, vz = self.axes_filt[:3] * speed_gain

        if task == "usb_insertion":
            # In PandaUSBInsertionEnv, positive z action inserts downward (+depth).
            return np.clip([vx, vy, -vz], -1.0, 1.0).astype(np.float32)
        if task == "push_cube":
            return np.clip([vx, vy, vz], -1.0, 1.0).astype(np.float32)
        grip_act = 1.0 if self.gripper_closed else -1.0
        return np.clip([vx, vy, vz, grip_act], -1.0, 1.0).astype(np.float32)


class SpaceMousePlaygroundWindow:
    """Real-time Tkinter dashboard for testing SpaceMouse teleop & live calibration on MuJoCo."""

    W = 1180
    H = 660

    def __init__(
        self,
        *,
        task: str,
        calibration: Any,
        cal_source: str,
        device_name: str,
        fallback_kb: _KeyboardFallbackMouse | None = None,
    ) -> None:
        import tkinter as tk
        from PIL import ImageTk

        self.task = task
        self.calibration = calibration
        self.cal_source = cal_source
        self.device_name = device_name
        self.fallback_kb = fallback_kb
        self.closed = False
        self.reset_requested = False
        self.save_requested = False
        self.switch_task_requested = False
        self.preset_requested: str | None = None
        self.cycle_feel_requested = False
        self.invert_z_requested = False
        self.swap_buttons_requested = False
        self.speed_delta = 0.0
        self.status_banner: tuple[str, float] | None = None

        self._itk = ImageTk
        self._photo = None
        self._f_title = _load_font(19, bold=True)
        self._f_head = _load_font(14, bold=True)
        self._f_txt = _load_font(13, bold=False)
        self._f_sm = _load_font(12, bold=False)

        root = tk.Tk()
        root.title("CoVeR SpaceMouse MuJoCo Teleop & Calibration Sandbox")
        root.configure(bg="#0f172a")
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.bind("<KeyPress>", self._on_key_press)
        root.bind("<KeyRelease>", self._on_key_release)
        label = tk.Label(root, bd=0, bg="#0f172a")
        label.pack()
        root.update_idletasks()
        root.update()
        self._root = root
        self._label = label

    def _on_close(self) -> None:
        self.closed = True

    def _on_key_press(self, event: Any) -> None:
        ks = str(getattr(event, "keysym", "")).lower()
        if self.fallback_kb is not None:
            self.fallback_kb.on_key_press(ks)
        if ks == "q":
            self._on_close()
        elif ks == "r" and self.fallback_kb is None:
            self.reset_requested = True
        elif ks == "space":
            self.reset_requested = True
        elif ks == "s" and self.fallback_kb is None:
            self.save_requested = True
        elif ks in ("t", "tab"):
            self.switch_task_requested = True
        elif ks in ("1", "2", "3", "4"):
            self.preset_requested = STANDPOINT_KEYS[int(ks) - 1]
        elif ks == "f" and self.fallback_kb is None:
            self.cycle_feel_requested = True
        elif ks == "z":
            self.invert_z_requested = True
        elif ks == "b":
            self.swap_buttons_requested = True
        elif ks in ("plus", "equal", "kp_add"):
            self.speed_delta += 0.005
        elif ks in ("minus", "underscore", "kp_subtract"):
            self.speed_delta -= 0.005
        elif ks == "k":
            self.save_requested = True

    def _on_key_release(self, event: Any) -> None:
        if self.fallback_kb is not None:
            self.fallback_kb.on_key_release(str(getattr(event, "keysym", "")).lower())

    def flash_banner(self, text: str, duration_s: float = 3.0) -> None:
        self.status_banner = (text, time.monotonic() + duration_s)

    def _draw_axis_bar(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        w: int,
        label: str,
        val: float,
        color: tuple[int, int, int],
    ) -> None:
        draw.text((x, y), f"{label:<8s} {val:+5.2f}", fill=(226, 232, 240), font=self._f_sm)
        bx0, by0, bx1, by1 = x + 108, y + 2, x + w, y + 14
        draw.rectangle((bx0, by0, bx1, by1), fill=(15, 23, 42), outline=(71, 85, 105), width=1)
        mid = (bx0 + bx1) // 2
        draw.line((mid, by0, mid, by1), fill=(100, 116, 139), width=1)
        offset = int(np.clip(val, -1.0, 1.0) * (bx1 - bx0) / 2.0)
        if offset >= 0:
            draw.rectangle((mid, by0 + 1, mid + offset, by1 - 1), fill=color)
        else:
            draw.rectangle((mid + offset, by0 + 1, mid, by1 - 1), fill=color)

    def render_and_show(
        self,
        frame_rgb: np.ndarray,
        ctrl: SimTeleopController,
        info: dict[str, Any],
        *,
        fps: float,
    ) -> None:
        if self.closed:
            return
        canvas = Image.new("RGB", (self.W, self.H), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.rounded_rectangle((14, 10, self.W - 14, 56), radius=8, fill=(30, 41, 59), outline=(71, 85, 105), width=2)
        draw.text((26, 20), f"SpaceMouse MuJoCo Teleop Test  |  Task: {self.task}", fill=(248, 250, 252), font=self._f_title)
        draw.text((self.W - 360, 24), f"{self.device_name[:30]}  |  {fps:4.1f} Hz", fill=(56, 189, 248), font=self._f_sm)

        # Left dual-view camera (768 x 384)
        succ = bool(info.get("is_success", False))
        border_col = (16, 185, 129) if succ else (56, 189, 248)
        draw.rounded_rectangle((14, 64, 798, 464), radius=8, fill=(17, 24, 39), outline=border_col, width=3)
        view_img = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).resize((768, 384), Image.Resampling.BILINEAR)
        canvas.paste(view_img, (22, 72))
        draw.text((32, 78), "Front Camera (Looking -X)", fill=(248, 250, 252), font=self._f_sm)
        draw.text((416, 78), "Side Camera (Looking +Y)", fill=(248, 250, 252), font=self._f_sm)

        # Right live axis & calibration card (810..1166, 64..544)
        rx_l, ry_t, rx_r, ry_b = 810, 64, self.W - 14, 544
        draw.rounded_rectangle((rx_l, ry_t, rx_r, ry_b), radius=8, fill=(24, 32, 48), outline=(71, 85, 105), width=2)
        x = rx_l + 14
        y = ry_t + 14

        draw.text((x, y), "Axis & Braking Monitor", fill=(56, 189, 248), font=self._f_head)
        y += 24
        for idx, ax_name in enumerate(("Raw X", "Raw Y", "Raw Z")):
            self._draw_axis_bar(draw, x, y, 326, ax_name, float(ctrl.last_raw[idx]), (148, 163, 184))
            y += 20
        y += 6
        for idx, ax_name in enumerate(("LPF X", "LPF Y", "LPF Z")):
            self._draw_axis_bar(draw, x, y, 326, ax_name, float(ctrl.axes_filt[idx]), (16, 185, 129))
            y += 20
        y += 10
        grip_txt = "CLOSED (Right btn)" if ctrl.gripper_closed else "OPEN (Left btn)"
        draw.text((x, y), f"Gripper: {grip_txt}", fill=(251, 191, 36) if ctrl.gripper_closed else (52, 211, 153), font=self._f_head)
        y += 26
        draw.line((rx_l + 12, y, rx_r - 12, y), fill=(51, 65, 85), width=1)
        y += 12

        draw.text((x, y), "Task Telemetry", fill=(52, 211, 153), font=self._f_head)
        y += 22
        if self.task == "usb_insertion":
            off = info.get("offset_mm", [0.0, 0.0])
            draw.text((x, y), f"Depth: {info.get('depth_mm', 0.0):+5.2f} mm  Offset: ({off[0]:+.1f}, {off[1]:+.1f}) mm", fill=(226, 232, 240), font=self._f_txt)
        elif self.task == "pick_cube":
            draw.text((x, y), f"Lift: {info.get('lift_m', 0.0)*100:+5.2f} cm  Dist: {info.get('dist_m', 0.0)*100:4.2f} cm", fill=(226, 232, 240), font=self._f_txt)
        else:
            draw.text((x, y), f"Success: {succ}", fill=(226, 232, 240), font=self._f_txt)
        y += 20
        draw.text((x, y), f"Task Success: {'YES!' if succ else 'no'}", fill=(52, 211, 153) if succ else (248, 113, 113), font=self._f_head)
        y += 26
        draw.line((rx_l + 12, y, rx_r - 12, y), fill=(51, 65, 85), width=1)
        y += 12

        cal = self.calibration
        draw.text((x, y), "Active SpaceMouse Calibration", fill=(251, 191, 36), font=self._f_head)
        y += 22
        draw.text((x, y), f"Standpoint: {cal.standpoint_preset} ({cal.xy_yaw_deg:+.0f} deg)", fill=(226, 232, 240), font=self._f_txt)
        y += 19
        draw.text((x, y), f"Feel: {cal.feel_preset} | dz={cal.deadzone_xyz:.2f} | expo={cal.expo_xyz:.1f}", fill=(226, 232, 240), font=self._f_txt)
        y += 19
        pos_cm = (float(cal.position_scale_m) if cal.position_scale_m is not None else 0.035) * 100.0
        draw.text((x, y), f"Tau(in/brk)={cal.input_filter_tau_s:.3f}/{cal.brake_filter_tau_s:.3f}s | Speed={pos_cm:.1f}cm", fill=(226, 232, 240), font=self._f_sm)
        y += 19
        draw.text((x, y), f"Z sign={cal.axis_signs[2]:+.0f} | Swap Buttons={cal.swap_gripper_buttons}", fill=(226, 232, 240), font=self._f_sm)
        y += 19
        draw.text((x, y), f"Source: {self.cal_source[-38:]}", fill=(148, 163, 184), font=self._f_sm)

        # Bottom controls bar
        draw.rounded_rectangle((14, 554, self.W - 14, self.H - 12), radius=8, fill=(24, 32, 48), outline=(71, 85, 105), width=2)
        if self.status_banner is not None and time.monotonic() < self.status_banner[1]:
            draw.rounded_rectangle((24, 562, self.W - 24, 598), radius=6, fill=(6, 78, 59), outline=(52, 211, 153), width=2)
            draw.text((36, 571), self.status_banner[0], fill=(167, 243, 208), font=self._f_head)
            cy = 606
        else:
            cy = 566
        draw.text(
            (26, cy),
            "Live Tuning Hotkeys:  [1]=0deg(Franka/Front)  [2]=-90deg(UR Behind)  [3]=+90deg(UR Facing)  [4]=180deg",
            fill=(226, 232, 240),
            font=self._f_txt,
        )
        draw.text(
            (26, cy + 22),
            "[F]=Cycle Feel(crisp/prec/fast/legacy)  [Z]=Invert Z  [B]=Swap Buttons  [+/-]=Speed  [T]=Task  [Space]=Reset  [S]=Save JSON  [Q]=Quit",
            fill=(148, 163, 184),
            font=self._f_sm,
        )

        try:
            self._photo = self._itk.PhotoImage(image=canvas)
            self._label.configure(image=self._photo)
            self._root.update_idletasks()
            self._root.update()
        except Exception:
            self.closed = True

    def close(self) -> None:
        if getattr(self, "_root", None) is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MuJoCo live SpaceMouse teleoperation & calibration test")
    parser.add_argument("--task", choices=SUPPORTED_TASKS, default="pick_cube")
    parser.add_argument("--calibration", default=None, help="Optional calibration JSON path")
    parser.add_argument("--standpoint", choices=STANDPOINT_KEYS, default=None)
    parser.add_argument("--feel", choices=FEEL_KEYS, default=None)
    parser.add_argument("--render-size", type=int, default=224)
    parser.add_argument("--hz", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--keyboard-fallback", action="store_true", help="Allow testing UI with keyboard if HID fails")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    SpaceMouseCalibration, load_spacemouse_calibration = _load_calibration_cls()

    if args.standpoint or args.feel:
        cal = SpaceMouseCalibration.from_presets(
            standpoint=args.standpoint or "franka_default",
            feel=args.feel or "crisp",
        )
        cal_src = "CLI preset"
    elif args.calibration:
        cal, p = load_spacemouse_calibration(args.calibration, strict=True)
        cal_src = str(p)
    else:
        cal, p = load_spacemouse_calibration(None)
        if p is None:
            # Default MuJoCo front camera matches franka_default (0deg), with crisp braking feel.
            cal = SpaceMouseCalibration.from_presets(standpoint="franka_default", feel="crisp")
            cal_src = "default (franka_default + crisp, unsaved)"
        else:
            cal_src = str(p)

    fallback_kb: _KeyboardFallbackMouse | None = None
    try:
        mouse: Any = HidApiSpaceMouse(calibration=cal, auto_load=False)
        dev_name = mouse.device_name
    except PermissionError as exc:
        if not args.keyboard_fallback:
            print(f"\n{exc}\n", file=sys.stderr, flush=True)
            sys.exit(1)
        print(f"[Warning] {exc}\nStarting in keyboard fallback mode (WASD+R/F, O/P gripper).", flush=True)
        mouse = _KeyboardFallbackMouse(cal)
        fallback_kb = mouse
        dev_name = mouse.device_name

    task_idx = SUPPORTED_TASKS.index(args.task)
    env = make_task_env(args.task, render_size=int(args.render_size))
    ctrl = SimTeleopController(cal)
    win = SpaceMousePlaygroundWindow(
        task=args.task,
        calibration=cal,
        cal_source=cal_src,
        device_name=dev_name,
        fallback_kb=fallback_kb,
    )

    period = 1.0 / max(1.0, float(args.hz))
    _, info = env.reset(seed=int(args.seed))
    last_t = time.monotonic()
    fps_ema = float(args.hz)

    try:
        while not win.closed:
            t_start = time.monotonic()
            dt = max(1e-3, t_start - last_t)
            last_t = t_start
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            sample = mouse.read()
            act = ctrl.step_action(sample, task=SUPPORTED_TASKS[task_idx], dt=dt)
            _, _, term, trunc, info = env.step(act)
            if term or trunc:
                _, info = env.reset(seed=int(args.seed))
                ctrl.reset_state()

            frame = two_view_frame(SUPPORTED_TASKS[task_idx], env)
            win.render_and_show(frame, ctrl, info, fps=fps_ema)

            if win.preset_requested is not None:
                preset = win.preset_requested
                win.preset_requested = None
                from franka_env.spacemouse.calibration import STANDPOINT_PRESETS  # type: ignore

                cal = SpaceMouseCalibration.from_dict(
                    {
                        **cal.to_dict(),
                        "standpoint_preset": preset,
                        "xy_yaw_deg": STANDPOINT_PRESETS[preset]["xy_yaw_deg"],
                    }
                )
                mouse.set_calibration(cal)
                ctrl.calibration = cal
                win.calibration = cal
                win.flash_banner(f"Standpoint switched to {preset} ({cal.xy_yaw_deg:+.0f} deg)")

            if win.cycle_feel_requested:
                win.cycle_feel_requested = False
                from franka_env.spacemouse.calibration import FEEL_PRESETS  # type: ignore

                cur_f = cal.feel_preset if cal.feel_preset in FEEL_KEYS else "crisp"
                nxt_f = FEEL_KEYS[(FEEL_KEYS.index(cur_f) + 1) % len(FEEL_KEYS)]
                cal = SpaceMouseCalibration.from_dict({**cal.to_dict(), "feel_preset": nxt_f, **FEEL_PRESETS[nxt_f]})
                mouse.set_calibration(cal)
                ctrl.calibration = cal
                win.calibration = cal
                win.flash_banner(f"Feel switched to '{nxt_f}' (tau_brake={cal.brake_filter_tau_s:.3f}s)")

            if win.invert_z_requested:
                win.invert_z_requested = False
                signs = list(cal.axis_signs)
                signs[2] *= -1.0
                cal = SpaceMouseCalibration.from_dict({**cal.to_dict(), "axis_signs": signs})
                mouse.set_calibration(cal)
                ctrl.calibration = cal
                win.calibration = cal
                win.flash_banner(f"Z axis sign inverted -> {cal.axis_signs[2]:+.0f}")

            if win.swap_buttons_requested:
                win.swap_buttons_requested = False
                cal = SpaceMouseCalibration.from_dict(
                    {**cal.to_dict(), "swap_gripper_buttons": not cal.swap_gripper_buttons}
                )
                mouse.set_calibration(cal)
                ctrl.calibration = cal
                win.calibration = cal
                win.flash_banner(f"Gripper buttons swapped -> {cal.swap_gripper_buttons}")

            if abs(win.speed_delta) > 1e-9:
                cur_m = float(cal.position_scale_m) if cal.position_scale_m is not None else 0.035
                nxt_m = float(np.clip(cur_m + win.speed_delta, 0.010, 0.070))
                win.speed_delta = 0.0
                cal = SpaceMouseCalibration.from_dict({**cal.to_dict(), "position_scale_m": nxt_m})
                mouse.set_calibration(cal)
                ctrl.calibration = cal
                win.calibration = cal
                win.flash_banner(f"Teleop speed position_scale -> {nxt_m*100:.1f} cm")

            if win.switch_task_requested:
                win.switch_task_requested = False
                env.close()
                task_idx = (task_idx + 1) % len(SUPPORTED_TASKS)
                win.task = SUPPORTED_TASKS[task_idx]
                env = make_task_env(win.task, render_size=int(args.render_size))
                _, info = env.reset(seed=int(args.seed))
                ctrl.reset_state()
                win.flash_banner(f"Switched MuJoCo task to {win.task}")

            if win.reset_requested:
                win.reset_requested = False
                _, info = env.reset(seed=int(args.seed))
                ctrl.reset_state()
                win.flash_banner("Scene reset")

            if win.save_requested:
                win.save_requested = False
                saved_p = cal.save(args.calibration)
                win.cal_source = str(saved_p)
                win.flash_banner(f"SAVED calibration to {saved_p}!")
                print(f"[Saved Calibration] {saved_p}: {cal.summary()}", flush=True)

            elapsed = time.monotonic() - t_start
            if period > elapsed:
                time.sleep(period - elapsed)
    finally:
        win.close()
        env.close()
        mouse.close()


if __name__ == "__main__":
    main()
