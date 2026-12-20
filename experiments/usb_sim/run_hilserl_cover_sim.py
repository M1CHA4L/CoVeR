#!/usr/bin/env python3
"""Complete interactive HiL-SERL + CoVeR MuJoCo USB Insertion workbench.

Reproduces the full human-in-the-loop RL pipeline locally in MuJoCo:
  1) Human demo collection (Keyboard WASD+R/F / optional calibrated SpaceMouse) + expert warmup demos
  2) Real-time RLPD (50% demo_buffer + 50% online_replay) MultiStepSAC actor/learner loop
  3) Live human intervention (immediate takeover on any key/SpaceMouse input + X early-reset hotkey)
  4) Live Qwen3-VL-2B + CoVeRHTTPServer verification, IPW-LOO gate, retroactive replay relabeling,
     and guarded promotion of confirmed human-intervened trajectories into demo_buffer
  5) Periodic / on-demand held-out evaluation across all 9 unseen sockets + cover.log_audit logs
"""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass, replace
import json
from math import ceil, cos, radians, sin
from pathlib import Path
import sys
from tempfile import mkdtemp
import threading
import time
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from lerobot.rl.buffer import ReplayBuffer

from cover import pixel_sac as px
from cover.envs import TASK_SPECS, make_task_env
from cover.envs.tabletop_envs import expert_action, obs_vec_from_step, two_view_frame
from cover.log_audit import audit_operator_logs, load_records
from cover.paths import MODEL_PATH as DEFAULT_MODEL_PATH, RESULTS_DIR, hil_infra_dir
from cover.real_robot.cover_server import (
    CoVeRHTTPServer,
    CoVeRRealRobotEngine,
    MockVideoScorer,
    QwenVisualVideoScorer,
)
from cover.real_robot.hilserl_bridge import CoVeRHTTPClient
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner
from cover.transitions import (
    assert_done_trunc_unchanged,
    record_decoupled_episode,
    summarize_replay_decoupling,
)
from cover.usb_rollouts import CAL_SEEDS, EVAL_SEEDS, TRAIN_SEEDS


def _load_pil_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _load_pil_bold(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


@dataclass
class SimEpisodeRecord:
    episode_index: int
    episode_id: str
    seed: int
    start_slot: int
    end_slot: int
    n_steps: int
    true_success: int
    depth_mm: float
    offset_x_mm: float
    offset_y_mm: float
    vlm_score: float
    vlm_reward: int
    verifier_reward: int
    initial_reward: float
    current_reward: float
    had_intervention: bool
    intervention_steps: int
    intervention_count: int
    early_reset: bool
    promoted_to_demo: bool
    gate_active: bool
    suggest_audit: bool
    reason: str
    final_frame: np.ndarray
    raw_steps: list[tuple]
    intvn_step_indices: list[int]
    confirmed_outcome: str | None = None
    demo_end_slot: int | None = None


class HumanTeleopController:
    """Combines held keyboard keys and optional calibrated SpaceMouse for real-time takeover."""

    def __init__(
        self, use_spacemouse: bool = False, *, camera_frame: bool = False, spacemouse_feel: str | None = None,
    ) -> None:
        self._keys_down: set[str] = set()
        self._mouse = None
        self._cal = None
        self._camera_frame = camera_frame
        self._spacemouse_feel = spacemouse_feel
        self._camera_cos = 1.0
        self._camera_sin = 0.0
        if use_spacemouse:
            self._init_spacemouse()

    def set_camera_azimuth(self, azimuth: float) -> None:
        heading = radians(azimuth - 180.0)
        self._camera_cos, self._camera_sin = cos(heading), sin(heading)

    def _simulation_calibration(self, calibration):
        changes = {}
        if self._camera_frame:
            changes.update(xy_yaw_deg=0.0, standpoint_preset="franka_default")
        if self._spacemouse_feel is not None:
            from franka_env.spacemouse.calibration import FEEL_PRESETS

            changes.update(FEEL_PRESETS[self._spacemouse_feel], feel_preset=self._spacemouse_feel)
        return replace(calibration, **changes) if changes else calibration

    def _camera_action(self, x: float, y: float, up: float) -> np.ndarray:
        # Convert the camera's horizontal axes to world XY, then to USB socket coordinates.
        wx = self._camera_cos * x - self._camera_sin * y
        wy = self._camera_sin * x + self._camera_cos * y
        scale = max(1.0, abs(wx), abs(wy))
        return np.array([wx / scale, -wy / scale, -up], dtype=np.float32)

    def _init_spacemouse(self) -> None:
        try:
            from cover.real_robot.spacemouse_driver import HidApiSpaceMouse

            mouse = HidApiSpaceMouse(auto_load=True)
            self._mouse = mouse
            self._cal = self._simulation_calibration(mouse.calibration)
            mouse.set_calibration(self._cal)
            src = str(mouse.calibration_path) if mouse.calibration_path else "uncalibrated default"
            print(f"[Teleop] SpaceMouse ({mouse.device_name}, {src}): {mouse.calibration.summary()}", flush=True)
            return
        except PermissionError as exc:
            print(f"[Teleop] {exc}", flush=True)
            self._mouse = None
            return
        except Exception as first_exc:
            hil_infra = hil_infra_dir()
            if hil_infra.is_dir() and str(hil_infra) not in sys.path:
                sys.path.insert(0, str(hil_infra))
            try:
                from franka_env.spacemouse.calibration import load_spacemouse_calibration  # type: ignore
                from franka_env.spacemouse.ur_input import URSpaceMouse  # type: ignore

                cal, cal_path = load_spacemouse_calibration(None)
                cal = self._simulation_calibration(cal)
                self._cal = cal
                self._mouse = URSpaceMouse(calibration=cal)
                src = str(cal_path) if cal_path else "uncalibrated default"
                print(f"[Teleop] SpaceMouse ready ({src}): {cal.summary()}", flush=True)
            except Exception as exc:
                print(
                    f"[Teleop] SpaceMouse unavailable ({first_exc} | fallback: {exc}); "
                    "continuing with keyboard WASD+R/F.",
                    flush=True,
                )
                self._mouse = None

    def on_key_press(self, keysym: str) -> None:
        self._keys_down.add(str(keysym).lower())

    def on_key_release(self, keysym: str) -> None:
        self._keys_down.discard(str(keysym).lower())

    def clear_keys(self) -> None:
        self._keys_down.clear()

    def poll_action(self) -> np.ndarray | None:
        """Return 3-DoF action [dx, dy, dz_down] when human is commanding, else None."""
        dx = float("d" in self._keys_down or "right" in self._keys_down) - float(
            "a" in self._keys_down or "left" in self._keys_down
        )
        dy = float("w" in self._keys_down) - float("s" in self._keys_down)
        dz = float("f" in self._keys_down or "down" in self._keys_down) - float(
            "r" in self._keys_down or "up" in self._keys_down
        )
        fine = 0.35 if ("shift_l" in self._keys_down or "shift_r" in self._keys_down) else 1.0
        if dx != 0.0 or dy != 0.0 or dz != 0.0:
            act = self._camera_action(-dy, dx, -dz) if self._camera_frame else np.array([dx, dy, dz], np.float32)
            return act * fine

        if self._mouse is not None and self._cal is not None:
            try:
                sample = self._mouse.read()
                if sample.axis_time is None or time.monotonic() - sample.axis_time > 0.2:
                    return None
                x, y, up = self._cal.shape_axes(sample.axes, allow_yaw=False, allow_tilt=False)[:3]
                # USB env action[2] > 0 inserts deeper (+depth downward), whereas SpaceMouse Z > 0 lifts up.
                act = self._camera_action(x, y, up) if self._camera_frame else np.array([x, y, -up], np.float32)
                if np.any(np.abs(act) > 1e-6):
                    return act * fine
            except Exception as exc:
                print(f"[Teleop] SpaceMouse read error ({exc}); disabling SpaceMouse.", flush=True)
                self.close()
        return None

    def close(self) -> None:
        if self._mouse is not None:
            try:
                self._mouse.close()
            except Exception:
                pass
            self._mouse = None


class HiLSERLLiveWindow:
    """Interactive Tkinter workbench for HiL-SERL RLPD + Human Intervention + CoVeR Auditing."""

    W = 1220
    H = 720
    needs_step_frames = True

    def __init__(self, enabled: bool, teleop: HumanTeleopController, step_delay_ms: int = 70) -> None:
        self.enabled = bool(enabled)
        self.teleop = teleop
        self.step_delay_ms = int(step_delay_ms)
        self.fast_mode = False
        self.closed = False
        self.paused = False
        self.early_reset_requested = False
        self.eval_requested = False
        self._confirm_choice: str | None = None
        self._async_confirm_choice: str | None = None
        self._in_confirm_prompt = False
        self._photo = None
        self._root = None
        self._label = None
        self._itk = None

        self._f_title = _load_pil_bold(19)
        self._f_head = _load_pil_bold(14)
        self._f_txt = _load_pil_font(13)
        self._f_sm = _load_pil_font(12)

        if not self.enabled:
            return
        try:
            import tkinter as tk
            from PIL import ImageTk
        except ImportError as exc:
            raise SystemExit(f"USB simulator GUI requires Tkinter and Pillow ImageTk ({exc}). Use --headless for a scripted run.") from exc

        self._itk = ImageTk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            raise SystemExit(f"Cannot open USB simulator GUI ({exc}). Set DISPLAY or use --headless.") from exc
        root.title("HiL-SERL + CoVeR Live USB Workbench | Teleop, Intervention, RLPD SAC & VLM Audit")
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
        self.paused = False
        if self._confirm_choice is None:
            self._confirm_choice = "skip"

    def _on_key_press(self, event: Any) -> None:
        ks = str(getattr(event, "keysym", "")).lower()
        self.teleop.on_key_press(ks)
        if ks == "q":
            self._on_close()
        elif ks == "space":
            self.paused = not self.paused
        elif ks == "m":
            self.fast_mode = not self.fast_mode
        elif ks == "x":
            self.early_reset_requested = True
        elif ks == "e":
            self.eval_requested = True
        elif ks == "y":
            val = "success"
            if self._in_confirm_prompt:
                self._confirm_choice = val
            else:
                self._async_confirm_choice = val
        elif ks == "n":
            val = "failure"
            if self._in_confirm_prompt:
                self._confirm_choice = val
            else:
                self._async_confirm_choice = val
        elif ks in ("return", "kp_enter"):
            if self._in_confirm_prompt:
                self._confirm_choice = "skip"

    def consume_async_confirm(self) -> str | None:
        choice = self._async_confirm_choice
        self._async_confirm_choice = None
        return choice

    def _on_key_release(self, event: Any) -> None:
        ks = str(getattr(event, "keysym", "")).lower()
        self.teleop.on_key_release(ks)

    def current_delay_ms(self) -> int:
        if not self.enabled:
            return 0
        return 10 if self.fast_mode else self.step_delay_ms

    def scene_overview(self, env) -> np.ndarray | None:
        return env.unwrapped.render_overview()

    def publish_episode(self, record: SimEpisodeRecord, hud: dict[str, Any]) -> None:
        """Update the most recently scored episode when a separate audit panel is in use."""

    def _render(
        self,
        frame_rgb: np.ndarray,
        hud: dict[str, Any],
        *,
        overview_rgb: np.ndarray,
        prompt_line: str | None = None,
    ) -> Image.Image:
        canvas = Image.new("RGB", (self.W, self.H), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)

        # Top header
        owner = str(hud.get("owner", "POLICY"))
        if owner == "HUMAN":
            badge_bg, badge_fg, badge_txt = (120, 53, 15), (253, 224, 71), "HUMAN TAKEOVER!"
            cam_border = (251, 191, 36)
        elif owner == "DEMO":
            badge_bg, badge_fg, badge_txt = (14, 116, 144), (165, 243, 252), "HUMAN DEMO"
            cam_border = (34, 211, 238)
        elif owner == "EVAL":
            badge_bg, badge_fg, badge_txt = (30, 58, 138), (191, 219, 254), "HELD-OUT EVAL"
            cam_border = (96, 165, 250)
        else:
            badge_bg, badge_fg, badge_txt = (6, 78, 59), (167, 243, 208), "POLICY AUTO"
            cam_border = (52, 211, 153)

        draw.rounded_rectangle((14, 10, self.W - 14, 56), radius=8, fill=(30, 41, 59), outline=(71, 85, 105), width=2)
        draw.text((26, 20), str(hud.get("stage", "HiL-SERL + CoVeR")), fill=(248, 250, 252), font=self._f_title)
        draw.rounded_rectangle((740, 16, 945, 50), radius=6, fill=badge_bg, outline=cam_border, width=2)
        draw.text((754, 24), badge_txt, fill=badge_fg, font=self._f_head)
        spd_lbl = f"Speed[M]: {'FAST' if self.fast_mode else f'{self.step_delay_ms}ms'}"
        pause_lbl = "PAUSED" if self.paused else spd_lbl
        draw.text((965, 25), f"{pause_lbl} | [Q] Quit", fill=(251, 191, 36) if self.paused else (148, 163, 184), font=self._f_sm)

        # Whole-arm overview beside the two reward camera feeds.
        draw.rounded_rectangle((14, 64, 798, 462), radius=8, fill=(17, 24, 39), outline=cam_border, width=3)
        canvas.paste(Image.fromarray(overview_rgb), (22, 71))
        front, side = np.split(frame_rgb, 2, axis=1)
        for view, y in ((front, 71), (side, 271)):
            canvas.paste(Image.fromarray(view).resize((184, 184), Image.Resampling.BILINEAR), (606, y))
        for x, y, label in ((22, 71, "Arm overview"), (606, 71, "Front close-up"), (606, 271, "Side close-up")):
            draw.rectangle((x, y, x + 109, y + 21), fill=(17, 24, 39))
            draw.text((x + 6, y + 4), label, fill=(248, 250, 252), font=self._f_sm)

        # Below video: 2D XY Alignment Radar + Insertion Depth Gauge (y=470..562)
        draw.rounded_rectangle((14, 470, 798, 562), radius=8, fill=(24, 32, 48), outline=(71, 85, 105), width=2)
        # XY radar box
        rx0, ry0, rx1, ry1 = 26, 478, 206, 554
        draw.rectangle((rx0, ry0, rx1, ry1), fill=(15, 23, 42), outline=(100, 116, 139), width=1)
        rcx, rcy = (rx0 + rx1) // 2, (ry0 + ry1) // 2
        draw.line((rx0, rcy, rx1, rcy), fill=(51, 65, 85), width=1)
        draw.line((rcx, ry0, rcx, ry1), fill=(51, 65, 85), width=1)
        # Socket aperture box (~+-2.5mm scaled over +-12mm range)
        ap_px = int(2.5 / 12.0 * (rx1 - rx0) / 2.0)
        ap_py = int(2.5 / 12.0 * (ry1 - ry0) / 2.0)
        draw.rectangle((rcx - ap_px, rcy - ap_py, rcx + ap_px, rcy + ap_py), outline=(16, 185, 129), width=2)
        ox = float(hud.get("offset_x_mm", 0.0))
        oy = float(hud.get("offset_y_mm", 0.0))
        dx_px = int(np.clip(ox / 12.0, -1.0, 1.0) * ((rx1 - rx0) / 2.0 - 4))
        dy_px = int(np.clip(-oy / 12.0, -1.0, 1.0) * ((ry1 - ry0) / 2.0 - 4))
        off_norm = float(np.hypot(ox, oy))
        dot_col = (52, 211, 153) if off_norm <= 2.2 else ((251, 191, 36) if off_norm <= 5.0 else (248, 113, 113))
        draw.ellipse((rcx + dx_px - 5, rcy + dy_px - 5, rcx + dx_px + 5, rcy + dy_px + 5), fill=dot_col, outline=(255, 255, 255))
        draw.text((rx0 + 4, ry0 + 2), "XY Align", fill=(148, 163, 184), font=self._f_sm)

        # Depth bar (x=222..784)
        bx0, by0, bx1, by1 = 224, 502, 782, 532
        dep = float(hud.get("depth_mm", 0.0))
        gt = hud.get("true_success")
        draw.text(
            (224, 478),
            f"Step {hud.get('step', 0)}/{hud.get('horizon', 25)} | Offset=({ox:+.2f}, {oy:+.2f}) mm | Depth={dep:+.2f} mm (Full >= 9.0 mm)",
            fill=(226, 232, 240),
            font=self._f_txt,
        )
        draw.rectangle((bx0, by0, bx1, by1), fill=(15, 23, 42), outline=(100, 116, 139), width=1)
        fill_frac = float(np.clip((dep + 15.0) / 30.0, 0.0, 1.0))
        thresh_x = bx0 + int((9.0 + 15.0) / 30.0 * (bx1 - bx0))
        zero_x = bx0 + int((0.0 + 15.0) / 30.0 * (bx1 - bx0))
        bar_col = (16, 185, 129) if gt else ((56, 189, 248) if dep >= 2.0 else (100, 116, 139))
        draw.rectangle((bx0 + 1, by0 + 1, max(bx0 + 2, bx0 + int(fill_frac * (bx1 - bx0))), by1 - 1), fill=bar_col)
        draw.line((zero_x, by0 - 4, zero_x, by1 + 4), fill=(148, 163, 184), width=2)
        draw.line((thresh_x, by0 - 5, thresh_x, by1 + 5), fill=(251, 191, 36), width=3)
        draw.text((bx0, 538), "-15mm", fill=(100, 116, 139), font=self._f_sm)
        draw.text((zero_x - 10, 538), "0mm", fill=(148, 163, 184), font=self._f_sm)
        draw.text((thresh_x - 18, 538), "9mm+", fill=(251, 191, 36), font=self._f_sm)
        gt_str = "FULL SEAT" if gt else ("NOT SEATED" if gt is not None else "-")
        draw.text((685, 538), gt_str, fill=(52, 211, 153) if gt else (248, 113, 113), font=self._f_sm)

        # Right telemetry card (x=810..1206, y=64..562)
        rx_l, ry_t, rx_r, ry_b = 810, 64, self.W - 14, 562
        draw.rounded_rectangle((rx_l, ry_t, rx_r, ry_b), radius=8, fill=(24, 32, 48), outline=(71, 85, 105), width=2)
        x = rx_l + 14
        y = ry_t + 14
        draw.text((x, y), "HiL-SERL RLPD Learner", fill=(52, 211, 153), font=self._f_head)
        y += 22
        draw.text(
            (x, y),
            f"Demo Buffer: {hud.get('demo_size', 0)} (+{hud.get('promoted_steps', 0)} human intvn)",
            fill=(226, 232, 240),
            font=self._f_txt,
        )
        y += 20
        draw.text(
            (x, y),
            f"Online Replay: {hud.get('replay_size', 0)}  |  Active FPs: {hud.get('replay_fp', 0)}",
            fill=(248, 113, 113) if hud.get("replay_fp", 0) > 0 else (226, 232, 240),
            font=self._f_txt,
        )
        y += 20
        draw.text(
            (x, y),
            f"Human Intvn: ep={hud.get('ep_intvn_pct', 0.0):4.1f}%  roll={hud.get('roll_intvn_pct', 0.0):4.1f}%",
            fill=(253, 224, 71) if hud.get("ep_intvn_pct", 0.0) > 0 else (226, 232, 240),
            font=self._f_txt,
        )
        y += 20
        draw.text((x, y), f"SAC Updates: {hud.get('sac_updates', 0)}   Temp(a): {hud.get('temp', 0.02):.4f}", fill=(226, 232, 240), font=self._f_txt)
        y += 20
        draw.text(
            (x, y),
            f"Loss C={hud.get('loss_critic', 0.0):.4f}  A={hud.get('loss_actor', 0.0):.4f}  max|Q|={hud.get('max_abs_q', 0.0):.2f}",
            fill=(203, 213, 225),
            font=self._f_sm,
        )
        y += 22
        draw.text((x, y), f"Held-Out Eval (9 Unseen): {hud.get('eval_str', '0 / 9 (0.0%)')}", fill=(96, 165, 250), font=self._f_head)
        y += 28
        draw.line((rx_l + 12, y, rx_r - 12, y), fill=(51, 65, 85), width=1)
        y += 12

        draw.text((x, y), "Qwen3-VL + CoVeR Reward Auditor", fill=(251, 191, 36), font=self._f_head)
        y += 22
        v_sc, v_thr = hud.get("vlm_score"), hud.get("vlm_threshold")
        draw.text(
            (x, y),
            f"VLM Score: {f'{v_sc:+.3f}' if v_sc is not None else '-'}  (thr {f'{v_thr:+.3f}' if v_thr is not None else '-'})",
            fill=(226, 232, 240),
            font=self._f_txt,
        )
        y += 20
        draw.text((x, y), f"Raw VLM: {hud.get('vlm_reward', '-')}   CoVeR Issued: {hud.get('issued_reward', '-')}", fill=(226, 232, 240), font=self._f_txt)
        y += 20
        gate_on = bool(hud.get("gate_active"))
        draw.text(
            (x, y),
            f"IPW-LOO Gate: {'ACTIVE' if gate_on else 'COLD'} (ESS={hud.get('gate_ess', 0.0):.1f}, q={hud.get('q_conf', 0.0):.2f})",
            fill=(52, 211, 153) if gate_on else (148, 163, 184),
            font=self._f_txt,
        )
        y += 20
        draw.text((x, y), f"Reason: {str(hud.get('reason', '-'))[:38]}", fill=(203, 213, 225), font=self._f_sm)
        y += 24
        draw.text((x, y), f"Raw VLM: Acc={hud.get('raw_acc', 0.0)*100:4.1f}%  FP={hud.get('raw_fp', 0)}", fill=(148, 163, 184), font=self._f_sm)
        y += 18
        draw.text((x, y), f"CoVeR  : Acc={hud.get('cov_acc', 0.0)*100:4.1f}%  FP={hud.get('cov_fp', 0)}", fill=(52, 211, 153), font=self._f_sm)

        # Bottom controls & history card (y=570..708)
        bx_l, by_t, bx_r, by_b = 14, 570, self.W - 14, self.H - 12
        draw.rounded_rectangle(
            (bx_l, by_t, bx_r, by_b),
            radius=8,
            fill=(24, 32, 48),
            outline=(251, 191, 36) if prompt_line else (71, 85, 105),
            width=2,
        )
        if prompt_line:
            draw.rounded_rectangle((bx_l + 10, by_t + 8, bx_r - 10, by_t + 48), radius=6, fill=(69, 26, 3), outline=(251, 191, 36), width=2)
            draw.text((bx_l + 20, by_t + 18), prompt_line, fill=(253, 224, 71), font=self._f_head)
            hy = by_t + 54
        else:
            draw.text(
                (bx_l + 14, by_t + 8),
                "Controls: [W/A/S/D]=XY [R/F]=Z [Shift]=Fine [X]=EarlyReset | Anytime [Y/N]=Confirm Last Ep | [E]=Eval [M]=Speed [Q]=Quit",
                fill=(148, 163, 184),
                font=self._f_sm,
            )
            hy = by_t + 30

        for entry_text, entry_col in list(hud.get("history", []))[-5:]:
            if hy > by_b - 18:
                break
            draw.text((bx_l + 16, hy), entry_text, fill=entry_col, font=self._f_sm)
            hy += 19
        return canvas

    def pump_events(self) -> None:
        if not self.enabled or self._root is None or self.closed:
            return
        try:
            self._root.update_idletasks()
            self._root.update()
        except Exception:
            self.closed = True

    def show(
        self,
        frame_rgb: np.ndarray | None,
        hud: dict[str, Any],
        *,
        overview_rgb: np.ndarray | None,
        delay_ms: int | None = None,
    ) -> None:
        if not self.enabled or self.closed or self._root is None:
            return
        eff_delay = self.current_delay_ms() if delay_ms is None else int(delay_ms)
        while not self.closed:
            try:
                canvas = self._render(frame_rgb, hud, overview_rgb=overview_rgb, prompt_line=hud.get("prompt_line"))
                self._photo = self._itk.PhotoImage(image=canvas)
                self._label.configure(image=self._photo)
                self.pump_events()
            except Exception:
                self.closed = True
                return
            if not self.paused:
                break
            time.sleep(0.03)
        if eff_delay > 0:
            deadline = time.perf_counter() + eff_delay / 1000.0
            while time.perf_counter() < deadline and not self.closed:
                self.pump_events()
                if self.paused:
                    deadline += 0.03
                time.sleep(0.004)

    def ask_confirm(
        self,
        frame_rgb: np.ndarray,
        hud: dict[str, Any],
        prompt_line: str,
        *,
        overview_rgb: np.ndarray | None,
        timeout_s: float = 0.0,
    ) -> str:
        """Return 'success', 'failure', or 'skip'."""
        if not self.enabled or self._root is None:
            return "skip"
        if self.closed:
            return "skip"
        self.teleop.clear_keys()
        self._confirm_choice = None
        self._in_confirm_prompt = True
        deadline = time.monotonic() + timeout_s if timeout_s > 0.0 else None
        try:
            while self._confirm_choice is None and not self.closed:
                if deadline is not None:
                    rem = max(0.0, deadline - time.monotonic())
                    banner = f"{prompt_line} ({rem:.1f}s)"
                    if rem <= 0.0:
                        return "skip"
                else:
                    banner = prompt_line
                try:
                    canvas = self._render(frame_rgb, hud, overview_rgb=overview_rgb, prompt_line=banner)
                    self._photo = self._itk.PhotoImage(image=canvas)
                    self._label.configure(image=self._photo)
                    self.pump_events()
                except Exception:
                    self.closed = True
                    return "skip"
                time.sleep(0.015)
            return self._confirm_choice or "skip"
        finally:
            self._in_confirm_prompt = False

    def close(self) -> None:
        self.teleop.close()
        if self._root is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None


class NativeCoVeRWindow(HiLSERLLiveWindow):
    """Native MuJoCo camera and a separate, episode-bound Y/N panel."""

    W = 438
    H = 575
    needs_step_frames = False
    _CHOICES = ((18, 158, "Y  Success", "success"), (167, 307, "N  Failure", "failure"),
                (316, 420, "Skip", "skip"))

    def __init__(self, teleop: HumanTeleopController, step_delay_ms: int) -> None:
        super().__init__(enabled=True, teleop=teleop, step_delay_ms=step_delay_ms)
        self._viewer = None
        self._view_model = None
        self._view_data = None
        self._state = None
        self._record: SimEpisodeRecord | None = None
        self._hud: dict[str, Any] = {"stage": "Preparing simulation"}
        self._root.title("CoVeR | Reward Review")
        self._root.resizable(False, False)
        self._root.geometry(f"+{max(0, self._root.winfo_screenwidth() - self.W - 24)}+65")
        self._root.bind("<FocusOut>", lambda _: self.teleop.clear_keys())
        self._label.bind("<Button-1>", self._on_button)
        self._repaint()

    def _submit(self, choice: str) -> None:
        if self._in_confirm_prompt and self._confirm_choice is None and not self.closed:
            self._confirm_choice = choice

    def _on_key_press(self, event: Any) -> None:
        key = str(getattr(event, "keysym", "")).lower()
        choices = {"y": "success", "n": "failure", "return": "skip", "kp_enter": "skip"}
        if key in choices:
            self._submit(choices[key])
        else:
            super()._on_key_press(event)

    def _on_button(self, event: Any) -> None:
        if 490 <= event.y <= 531:
            for left, right, _, choice in self._CHOICES:
                if left <= event.x <= right:
                    self._submit(choice)
                    break

    def scene_overview(self, env) -> None:
        import mujoco
        from mujoco import viewer

        sim = env.unwrapped
        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        if self._viewer is None:
            # Synchronize a display copy so viewer controls cannot rewrite the rollout.
            self._view_model = copy(sim.model)
            self._view_data = mujoco.MjData(self._view_model)
            self._state = np.zeros(mujoco.mj_stateSize(sim.model, state_spec))
            mujoco.mj_getState(sim.model, sim.data, self._state, state_spec)
            mujoco.mj_setState(self._view_model, self._view_data, self._state, state_spec)
            mujoco.mj_forward(self._view_model, self._view_data)
            self._viewer = viewer.launch_passive(self._view_model, self._view_data)
            with self._viewer.lock():
                self._viewer.cam.lookat[:] = (0.24, 0.0, 0.33)
                self._viewer.cam.distance = 1.20
                self._viewer.cam.azimuth = 110
                self._viewer.cam.elevation = -27
            self._root.lift()
        if not self._viewer.is_running():
            self._on_close()
            return
        mujoco.mj_getState(sim.model, sim.data, self._state, state_spec)
        with self._viewer.lock():
            mujoco.mj_setState(self._view_model, self._view_data, self._state, state_spec)
            mujoco.mj_forward(self._view_model, self._view_data)
        self._viewer.sync(state_only=True)
        with self._viewer.lock():
            self.teleop.set_camera_azimuth(float(self._viewer.cam.azimuth))

    def pump_events(self) -> None:
        if self._viewer is not None and not self._viewer.is_running():
            self._on_close()
        super().pump_events()

    def publish_episode(self, record: SimEpisodeRecord, hud: dict[str, Any]) -> None:
        self._record, self._hud = record, hud
        self._repaint()

    def _repaint(self) -> None:
        if self.closed or self._root is None:
            return
        self._photo = self._itk.PhotoImage(image=self._render(None, self._hud, overview_rgb=None))
        self._label.configure(image=self._photo)
        self.pump_events()

    def _render(
        self, frame_rgb: np.ndarray | None, hud: dict[str, Any], *, overview_rgb: np.ndarray | None,
        prompt_line: str | None = None,
    ) -> Image.Image:
        self._hud = hud
        canvas = Image.new("RGB", (self.W, self.H), (14, 23, 32))
        draw = ImageDraw.Draw(canvas)
        text = (237, 244, 249)
        soft = (163, 183, 199)
        cyan = (110, 219, 239)
        card = (24, 38, 50)
        line = (49, 69, 84)
        record = self._record
        active = bool(prompt_line and self._in_confirm_prompt and self._confirm_choice is None)

        draw.text((18, 13), "CoVeR Reward Review", fill=text, font=self._f_title)
        draw.text((18, 39), f"{str(hud.get('stage', ''))[:48]}  |  Updates {hud.get('sac_updates', 0):,}",
                  fill=soft, font=self._f_sm)
        draw.rounded_rectangle((18, 62, 420, 264), radius=9, fill=card, outline=line)
        if record is None:
            draw.text((35, 152), "Waiting for the first scored episode", fill=soft, font=self._f_txt)
        else:
            preview = Image.fromarray(record.final_frame).resize((398, 194), Image.Resampling.BILINEAR)
            canvas.paste(preview, (20, 66))
            draw.rectangle((22, 69, 180, 90), fill=card)
            draw.text((28, 73), f"{record.episode_id}  FINAL FRAME", fill=text, font=self._f_sm)

        rows = (("Qwen", "—" if record is None else str(record.vlm_reward)),
                ("CoVeR issued", "—" if record is None else f"{record.initial_reward:.0f}"),
                ("Replay reward", "—" if record is None else f"{record.current_reward:.0f}"))
        for index, (label, value) in enumerate(rows):
            x = 18 + 137 * index
            draw.rounded_rectangle((x, 278, x + 128, 344), radius=8, fill=card, outline=line)
            draw.text((x + 10, 285), label, fill=soft, font=self._f_sm)
            draw.text((x + 10, 307), value, fill=cyan if index == 2 else text, font=self._f_title)
        if record is not None:
            threshold = hud.get("vlm_threshold")
            info = f"Score {record.vlm_score:+.3f}"
            if threshold is not None:
                info += f"   /   Threshold {threshold:+.3f}"
            draw.text((18, 358), info, fill=soft, font=self._f_sm)
            draw.text((18, 380), f"Verifier gate: {'active' if hud.get('gate_active') else 'collecting feedback'}",
                      fill=soft, font=self._f_sm)
        owners = {"HUMAN": "Teleop", "POLICY": "SAC", "DEMO": "Demonstration", "EVAL": "Evaluation"}
        owner = owners.get(hud.get("owner"), "Waiting")
        draw.text((18, 403), f"Step {hud.get('step', 0)}/{hud.get('horizon', 0)}   |   Control: {owner}",
                  fill=cyan if owner == "Teleop" else soft, font=self._f_sm)
        status = "Awaiting a scored rollout"
        if record is not None:
            if active:
                status = f"Label {record.episode_id}: USB fully seated?"
                if prompt_line.endswith("s)"):
                    status += "  " + prompt_line.rsplit(" ", 1)[-1]
            elif record.confirmed_outcome is not None:
                status = f"{record.episode_id}  ·  Recorded {record.confirmed_outcome.upper()}"
            else:
                status = f"{record.episode_id}  ·  No label recorded"
        draw.rounded_rectangle((18, 430, 420, 474), radius=8, fill=card, outline=cyan if active else line)
        draw.text((29, 444), status, fill=cyan if active else soft, font=self._f_txt)
        for left, right, label, choice in self._CHOICES:
            fill = (33, 68, 68) if choice == "success" else (75, 53, 52) if choice == "failure" else card
            draw.rounded_rectangle((left, 490, right, 531), radius=8, fill=fill if active else card, outline=line)
            draw.text(((left + right) // 2, 511), label, fill=text if active else soft, font=self._f_head, anchor="mm")
        draw.text((18, 548), "Audit panel: Y / N / Enter   ·   Teleop: SpaceMouse or WASD + R/F",
                  fill=soft, font=self._f_sm)
        return canvas

    def close(self) -> None:
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.close()
            cutoff = time.monotonic() + 0.5
            while self._viewer.is_running() and time.monotonic() < cutoff:
                time.sleep(0.01)
            self._viewer = None
        super().close()


def _reward_frame_stride(horizon: int) -> int:
    # Qwen consumes at most 16 frames. Reserve one for reset and always sample the final step.
    return max(6, ceil(horizon / 15))


def _should_prompt_for_audit(
    record: SimEpisodeRecord,
    args: argparse.Namespace,
    prompts_used: int,
    last_prompt_episode: int | None,
) -> bool:
    if args.confirm_mode == "every":
        return True
    if args.confirm_mode != "selective" or prompts_used >= args.max_audit_prompts:
        return False
    if last_prompt_episode is not None and record.episode_index - last_prompt_episode < args.audit_gap_episodes:
        return False
    return record.suggest_audit


def _update_hud_metrics(
    hud: dict[str, Any],
    info: dict[str, Any],
    step_t: int,
    horizon: int,
) -> None:
    off = info["offset_mm"]
    hud.update(
        {
            "step": int(step_t),
            "horizon": int(horizon),
            "depth_mm": float(info["depth_mm"]),
            "offset_x_mm": float(off[0]),
            "offset_y_mm": float(off[1]),
            "true_success": int(info["is_success"]),
        }
    )


def _policy_state(env, obs, info, action, t, horizon, visual):
    if visual:
        return px.pixel_obs_from_env("usb_insertion", env, action, t, horizon)
    state = obs_vec_from_step("usb_insertion", obs, info, action, t, horizon)
    return {OBS_KEY: torch.as_tensor(state).reshape(1, -1)}


def _policy_input(state, device):
    if px.IMAGE_KEYS[0] not in state:
        return state
    return px.normalize_pixel_obs({k: v.unsqueeze(0) for k, v in state.items()}, device)


def _paired_frame(env, state):
    if px.IMAGE_KEYS[0] in state and env.unwrapped._render_specs.height == px.IMAGE_SIZE:
        return torch.cat([state[k] for k in px.IMAGE_KEYS], dim=2).permute(1, 2, 0).numpy()
    return two_view_frame("usb_insertion", env)


@torch.no_grad()
def evaluate_held_out(
    eval_w,
    policy,
    horizon: int,
    *,
    window: HiLSERLLiveWindow | None = None,
    hud: dict[str, Any] | None = None,
    delay_ms: int = 20,
) -> dict[str, Any]:
    was_train = policy.training
    visual = policy.actor.encoder.has_images
    device = next(policy.parameters()).device
    policy.eval()
    solved = 0
    depths = []
    details = []
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for s in EVAL_SEEDS:
                obs, info = eval_w.reset(seed=int(s))
                pa = np.zeros(3, dtype=np.float32)
                st = _policy_state(eval_w, obs, info, pa, 0, horizon, visual)
                for t in range(1, horizon + 1):
                    _, _, mean = policy.actor(_policy_input(st, device))
                    act_t = mean.tanh()
                    act_np = act_t.squeeze(0).cpu().numpy()
                    nobs, _, _, _, info = eval_w.step(act_np)
                    st = _policy_state(eval_w, nobs, info, act_np, t, horizon, visual)
                    pa = act_np
                    if window is not None and window.enabled and not window.closed and hud is not None:
                        hud["owner"] = "EVAL"
                        hud["stage"] = f"Held-Out Eval | Unseen Socket {s}"
                        _update_hud_metrics(hud, info, t, horizon)
                        window.show(
                            _paired_frame(eval_w, st) if window.needs_step_frames else None, hud,
                            overview_rgb=window.scene_overview(eval_w), delay_ms=delay_ms,
                        )
                succ = int(info["is_success"])
                solved += succ
                depths.append(float(info["depth_mm"]))
                details.append({"seed": int(s), "success": succ, "depth_mm": float(info["depth_mm"])})
    finally:
        policy.train(was_train)
    return {
        "solved": solved,
        "total": len(EVAL_SEEDS),
        "rate": float(solved / len(EVAL_SEEDS)),
        "mean_depth_mm": float(np.mean(depths)),
        "details": details,
    }


@torch.no_grad()
def _measure_max_abs_q(learner, replay: ReplayBuffer, end_slots: list[int]) -> float:
    if not end_slots:
        return 0.0
    if isinstance(replay, px.LivePixelReplay):
        device = next(learner.policy.parameters()).device
        peak = 0.0
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for start in range(0, len(end_slots), 32):
                batch = replay.fetch(end_slots[start:start+32])
                obs = px.normalize_pixel_obs(batch["state"], device)
                qs = learner._critic_forward(obs, batch["action"].to(device), use_target=False)
                peak = max(peak, float(qs.min(dim=0).values.abs().max()))
        return peak
    s_all = {OBS_KEY: replay.states[OBS_KEY][end_slots]}
    a_all = replay.actions[end_slots]
    q_all = learner._critic_forward(s_all, a_all, use_target=False).min(dim=0).values
    return float(q_all.abs().max().item())


def _confusion(records: list[SimEpisodeRecord], *, use_current: bool) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for r in records:
        pred = 1 if (r.current_reward >= 0.5 if use_current else r.vlm_reward == 1) else 0
        gt = int(r.true_success)
        tp += int(pred == 1 and gt == 1)
        fp += int(pred == 1 and gt == 0)
        fn += int(pred == 0 and gt == 1)
        tn += int(pred == 0 and gt == 0)
    total = max(1, len(records))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": float((tp + tn) / total),
        "precision": tp / (tp + fp) if tp + fp else None,
        "predicted_positive": tp + fp,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def run_hilserl_session(
    args: argparse.Namespace,
    *,
    scripted_teleop_fn: Callable[[int, int, dict[str, Any]], tuple[np.ndarray | None, bool]] | None = None,
    scripted_confirm_fn: Callable[[SimEpisodeRecord], str] | None = None,
    scripted_async_confirm_fn: Callable[[int, int, SimEpisodeRecord], str | None] | None = None,
) -> dict[str, Any]:
    """Run the full HiL-SERL + CoVeR MuJoCo USB session (interactive GUI or scripted headless)."""
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir is not None else None
    if out_dir is not None and ((out_dir / "logs").exists() or (out_dir / "session_summary.json").exists()):
        raise SystemExit(f"A USB simulator session already exists in {out_dir}. Choose a new --out-dir.")

    spec = TASK_SPECS["usb_insertion"]
    horizon = int(spec["horizon"] if args.episode_steps is None else args.episode_steps)
    if not 1 <= horizon <= 120:
        raise SystemExit("--episode-steps must be between 1 and the USB environment limit of 120.")
    if args.max_audit_prompts < 0 or args.audit_gap_episodes < 0:
        raise SystemExit("Audit prompt limits and spacing must be non-negative.")
    frame_stride = _reward_frame_stride(horizon)
    visual = args.visual_sac
    conformal_mode = args.conformal_mode or ("loo" if visual else "insample")
    device = torch.device(args.device if visual else "cpu")
    if visual and device.type == "cuda" and not torch.cuda.is_available():
        if not args.mock_scorer:
            raise SystemExit("CUDA unavailable. Use --device cpu for CPU inference.")
        device = torch.device("cpu")
    if visual:
        try:
            bc_steps, critic_steps, demo_pct = px.visual_setup(args.profile, args.bc_steps, args.critic_steps, args.demo_pct)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    render_size = int(args.render_size) if args.render_size is not None else (128 if visual or args.headless else 192)
    schedule = args.schedule or ("fresh" if visual else "legacy")
    if args.spacemouse_camera_frame and not args.native_viewer:
        raise SystemExit("--spacemouse-camera-frame requires --native-viewer.")
    teleop = HumanTeleopController(
        use_spacemouse=bool(args.spacemouse),
        camera_frame=args.spacemouse_camera_frame,
        spacemouse_feel=args.spacemouse_feel,
    )
    try:
        if args.native_viewer:
            window = NativeCoVeRWindow(teleop=teleop, step_delay_ms=int(args.step_delay_ms))
        else:
            window = HiLSERLLiveWindow(
                enabled=not args.headless,
                teleop=teleop,
                step_delay_ms=int(args.step_delay_ms),
            )
    except BaseException:
        teleop.close()
        raise

    try:
        if out_dir is None:
            sessions_dir = RESULTS_DIR / "hilserl_usb_live_session"
            sessions_dir.mkdir(parents=True, exist_ok=True)
            out_dir = Path(mkdtemp(prefix="run-", dir=sessions_dir))
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
        log_dir = out_dir / "logs"
        log_dir.mkdir()
    except FileExistsError:
        window.close()
        raise SystemExit(f"A USB simulator session already exists in {out_dir}. Choose a new --out-dir.") from None
    except OSError:
        window.close()
        raise
    print(f"[USB session] Output: {out_dir.resolve()}", flush=True)

    ew = make_task_env("usb_insertion", render_size=render_size)
    evw = make_task_env("usb_insertion", render_size=render_size)

    hud: dict[str, Any] = {
        "stage": "Stage 1: Demo Collection",
        "owner": "DEMO",
        "horizon": horizon,
        "step": 0,
        "depth_mm": 0.0,
        "offset_x_mm": 0.0,
        "offset_y_mm": 0.0,
        "true_success": 0,
        "demo_size": 0,
        "promoted_steps": 0,
        "replay_size": 0,
        "replay_fp": 0,
        "ep_intvn_pct": 0.0,
        "roll_intvn_pct": 0.0,
        "sac_updates": 0,
        "loss_critic": 0.0,
        "loss_actor": 0.0,
        "temp": float(spec["temp_init"]),
        "max_abs_q": 0.0,
        "eval_str": "0 / 9 (0.0%)",
        "vlm_score": None,
        "vlm_threshold": None,
        "vlm_reward": "-",
        "issued_reward": "-",
        "gate_active": False,
        "gate_ess": 0.0,
        "q_conf": 0.0,
        "reason": "collecting demos",
        "raw_acc": 0.0,
        "raw_fp": 0,
        "cov_acc": 0.0,
        "cov_fp": 0,
        "history": [],
        "prompt_line": None,
    }

    demo_trs: list[tuple] = []
    pos_clips: list[np.ndarray] = []

    # 1a) Optional live human demonstrations (teleop via keyboard/SpaceMouse)
    if args.human_demos > 0 and window.enabled:
        print(f"[Stage 1] Waiting for {args.human_demos} human demonstration(s)...", flush=True)
        collected = 0
        attempt = 0
        while collected < args.human_demos and not window.closed:
            seed_d = TRAIN_SEEDS[attempt % len(TRAIN_SEEDS)]
            attempt += 1
            obs, info = ew.reset(seed=seed_d)
            pa = np.zeros(3, dtype=np.float32)
            st = _policy_state(ew, obs, info, pa, 0, horizon, visual)
            cur_f = _paired_frame(ew, st)
            frames = [cur_f]
            raw_steps: list[tuple] = []
            window.early_reset_requested = False

            for t in range(1, horizon + 1):
                if window.closed:
                    break
                hud["owner"] = "DEMO"
                hud["stage"] = f"Stage 1: Teleop Demo {collected + 1}/{args.human_demos} (Drive Depth >= 9mm, X=Retry)"
                _update_hud_metrics(hud, info, t - 1, horizon)
                window.show(cur_f, hud, overview_rgb=window.scene_overview(ew))
                if window.early_reset_requested or window.closed:
                    break

                act_np = teleop.poll_action()
                if act_np is None:
                    act_np = np.zeros(3, dtype=np.float32)
                act_t = torch.as_tensor(act_np, dtype=torch.float32).reshape(1, -1)
                nobs, _, env_term, env_trunc, info = ew.step(act_np)
                nst = _policy_state(ew, nobs, info, act_np, t, horizon, visual)
                is_succ = bool(info["is_success"])
                stop_now = bool(env_term or env_trunc or t == horizon)
                capture = t % frame_stride == 0 or stop_now
                cur_f = _paired_frame(ew, nst) if capture or window.needs_step_frames else None
                if capture:
                    frames.append(cur_f)
                raw_steps.append((st, act_t, nst, t, bool(env_term), bool(env_trunc), is_succ))
                st, pa = nst, act_np
                if stop_now:
                    break

            if window.closed:
                break
            if raw_steps and not window.early_reset_requested and bool(info["is_success"]):
                collected += 1
                ep_trs = record_decoupled_episode(
                    raw_steps, episode_reward=1.0, horizon=horizon, terminate_on_success=False
                )
                demo_trs.extend(ep_trs)
                pos_clips.append(np.stack(frames))
                hud["demo_size"] = len(demo_trs)
                hud["history"].append((f"[HUMAN DEMO {collected}] Saved {len(ep_trs)} steps (depth={info['depth_mm']:.1f}mm)", (34, 211, 238)))
                print(f"  Human demo {collected}/{args.human_demos} succeeded (depth={info['depth_mm']:.1f}mm)", flush=True)
            else:
                hud["history"].append((f"[DEMO RETRY] Incomplete (depth={info['depth_mm']:.1f}mm < 9.0mm)", (251, 146, 60)))

    # 1b) Automated expert demos to complete warmup buffer & 5 positive VLM calibration clips
    rng_demo = np.random.default_rng(args.seed)
    auto_seeds = (*CAL_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS)[: max(0, int(args.auto_demos))]
    if len(auto_seeds) < 5 and len(pos_clips) < 5:
        auto_seeds = (*CAL_SEEDS, *TRAIN_SEEDS)[: max(5, len(auto_seeds))]
    for demo_index, s in enumerate(auto_seeds, start=1):
        if window.closed:
            break
        obs, info = ew.reset(seed=int(s))
        pa = np.zeros(3, dtype=np.float32)
        st = _policy_state(ew, obs, info, pa, 0, horizon, visual)
        need_clip = len(pos_clips) < 5
        frames = [_paired_frame(ew, st)] if need_clip else None
        raw_steps = []
        for t in range(1, horizon + 1):
            a = expert_action("usb_insertion", info, t, rng_demo)
            nobs, _, env_term, env_trunc, info = ew.step(a)
            nst = _policy_state(ew, nobs, info, a, t, horizon, visual)
            is_succ = bool(info["is_success"])
            stop_now = bool(env_term or env_trunc or t == horizon)
            if frames is not None and (t % frame_stride == 0 or stop_now):
                frames.append(_paired_frame(ew, nst))
            raw_steps.append((st, torch.as_tensor(a).reshape(1, -1), nst, t, bool(env_term), bool(env_trunc), is_succ))
            st, pa = nst, a
            if args.native_viewer:
                hud["owner"] = "DEMO"
                hud["stage"] = f"Expert demonstration {demo_index}/{len(auto_seeds)}"
                window.show(None, hud, overview_rgb=window.scene_overview(ew), delay_ms=12)
                if window.closed:
                    break
            if stop_now:
                break
        final_succ = bool(info["is_success"])
        if visual and (not final_succ or len(raw_steps) != horizon):
            continue
        if final_succ and frames is not None and len(pos_clips) < 5:
            pos_clips.append(np.stack(frames))
        demo_trs.extend(
            record_decoupled_episode(
                raw_steps, episode_reward=float(final_succ), horizon=horizon, terminate_on_success=False
            )
        )
    hud["demo_size"] = len(demo_trs)
    if len(pos_clips) < 3:
        raise RuntimeError(f"Expected >= 3 positive calibration clips, got {len(pos_clips)}")

    if args.mock_scorer:
        scorer: Callable[[np.ndarray], tuple[float, np.ndarray]] = MockVideoScorer()
    else:
        print(f"[Stage 1] Loading Qwen3-VL-2B ({args.model_path}) on {args.device}...", flush=True)
        scorer = QwenVisualVideoScorer(
            args.model_path,
            device=args.device,
            instruction=spec["instruction"],
            two_view=True,
        )

    with torch.random.fork_rng(devices=["cuda"] if (not args.mock_scorer and torch.cuda.is_available()) else []):
        pairs = [scorer(clip) for clip in pos_clips]
    anchor_scores = [p[0] for p in pairs]
    anchor_feats = np.stack([p[1] for p in pairs])
    vlm_threshold = float(np.nextafter(min(anchor_scores), -np.inf))
    hud["vlm_threshold"] = vlm_threshold
    dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
    np.fill_diagonal(dmat, np.inf)
    finite_mins = np.where(np.isfinite(dmat.min(axis=1)), dmat.min(axis=1), 0.10)
    radius = float(max(0.01, np.median(finite_mins) / 2.0))

    engine = CoVeRRealRobotEngine(
        scorer,
        log_dir=log_dir,
        vlm_threshold=vlm_threshold,
        radius=radius,
        audit_probability=0.10,
        alpha=0.05,
        gate_min_audited=4,
        conformal_mode=conformal_mode,
        seed=args.seed,
    )
    server = CoVeRHTTPServer(("127.0.0.1", 0), engine)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        client = CoVeRHTTPClient(f"http://127.0.0.1:{server.server_address[1]}", timeout_s=30.0)
        for idx, clip in enumerate(pos_clips, start=1):
            client.add_anchor(clip, label=1, episode_id=f"demo_anchor_{idx}", source="demo")

        # Each exploration step can enter each buffer at most once. Keep terminal slots
        # stable throughout the session so delayed feedback cannot target an overwritten slot.
        capacity = len(demo_trs) + max(0, int(args.episodes)) * horizon + 1
        if visual:
            demo_buf = px.LivePixelReplay(capacity, horizon, 3)
            online_replay = px.LivePixelReplay(capacity, horizon, 3)
            for tr in demo_trs:
                demo_buf.add(*tr, imitate=True)
            learner = px.new_pixel_sac_learner("usb_insertion", args.seed, device)
            learner.bootstrap_on_trunc = bool(args.bootstrap_on_trunc)
            policy = learner.policy
            print(f"[USB] Dual RGB SAC on {device}, {demo_buf.size // horizon} demos, "
                  f"{bc_steps} BC / {critic_steps} critic warmup steps, demo replay {demo_pct}%", flush=True)
            px.bc_warmstart(learner, demo_buf, steps=bc_steps, seed=args.seed, device=device)
            px.critic_warmstart(learner, demo_buf, steps=critic_steps, seed=args.seed, device=device)
            batches = px.make_pixel_batches(demo_buf, online_replay, np.random.default_rng(args.seed),
                                            device, demo_pct=demo_pct)
        else:
            demo_buf = ReplayBuffer(capacity=capacity, device="cpu", use_drq=False)
            online_replay = ReplayBuffer(capacity=capacity, device="cpu", use_drq=False)
            for tr in demo_trs:
                demo_buf.add(*tr)
                online_replay.add(*tr)

            policy, learner = new_sac_learner(
                int(spec["state_dim"]),
                int(spec["action_dim"]),
                args.seed,
                discount=float(spec["discount"]),
                temperature_init=float(spec["temp_init"]),
                target_entropy=spec["target_entropy"],
                bootstrap_on_trunc=bool(args.bootstrap_on_trunc),
            )
            batches = make_rlpd_uniform_iter(demo_buf, online_replay, np.random.default_rng(args.seed), batch_size=64)

        records: list[SimEpisodeRecord] = []
        ep_by_id: dict[str, SimEpisodeRecord] = {}
        eval_points: list[dict[str, Any]] = []
        demo_promotions: list[dict[str, Any]] = []
        promoted_steps_total = 0

        ev0 = evaluate_held_out(evw, policy, horizon)
        eval_points.append({"episode": 0, "solved": ev0["solved"], "total": ev0["total"], "rate": ev0["rate"]})
        hud["eval_str"] = f"{ev0['solved']} / {ev0['total']} ({ev0['rate']*100:.1f}%)"
        hud["demo_size"] = demo_buf.size
        hud["replay_size"] = online_replay.size

        sched = px.visual_schedule(args.seed, int(args.episodes), schedule)
        relabel_version = 0
        pending_rewards: dict[str, float] = {}
        online_relabels = demo_relabels = 0

        def _apply_pending_relabels() -> dict[str, int]:
            nonlocal relabel_version, online_relabels, demo_relabels
            rel = client.get_relabel_updates(since_version=relabel_version)
            pending_rewards.update(rel.get("updates") or {})
            targets = [ep_id for ep_id in pending_rewards if ep_id in ep_by_id]
            revoked = restored = 0
            if targets:
                buffers = (online_replay, demo_buf)
                boundaries = [
                    (buf.dones[:buf.size].clone(), buf.truncateds[:buf.size].clone(), buf.size)
                    for buf in buffers
                ]
                for ep_id in targets:
                    rec = ep_by_id[ep_id]
                    old_r = float(online_replay.rewards[rec.end_slot])
                    new_r = float(pending_rewards[ep_id])
                    online_replay.rewards[rec.end_slot] = new_r
                    online_relabels += int(old_r != new_r)
                    rec.current_reward = new_r
                    if rec.demo_end_slot is not None:
                        demo_relabels += int(float(demo_buf.rewards[rec.demo_end_slot]) != new_r)
                        demo_buf.rewards[rec.demo_end_slot] = new_r
                    revoked += int(old_r >= 0.5 > new_r and rec.true_success == 0)
                    restored += int(old_r < 0.5 <= new_r and rec.true_success == 1)
                for buf, (saved_d, saved_t, size) in zip(buffers, boundaries, strict=True):
                    assert_done_trunc_unchanged(buf, saved_d, saved_t, size)
                for ep_id in targets:
                    del pending_rewards[ep_id]
            relabel_version = int(rel.get("relabel_version", relabel_version))
            return {"n_updated": len(targets), "revoked": revoked, "restored": restored}

        def _promote_intvn(rec: SimEpisodeRecord, reason_tag: str) -> None:
            nonlocal promoted_steps_total
            if rec.promoted_to_demo or not rec.intvn_step_indices:
                return
            n_interventions = len(rec.intvn_step_indices)
            # Nonterminal intervention steps have zero immediate reward.
            packed_all = record_decoupled_episode(
                rec.raw_steps,
                episode_reward=float(rec.current_reward),
                horizon=horizon,
                terminate_on_success=False,
            )
            for idx_s in rec.intvn_step_indices:
                if idx_s == len(packed_all) - 1:
                    rec.demo_end_slot = demo_buf.position
                demo_buf.add(*packed_all[idx_s])
            rec.promoted_to_demo = True
            promoted_steps_total += n_interventions
            demo_promotions.append(
                {
                    "episode_id": rec.episode_id,
                    "n_intvn_steps": n_interventions,
                    "reason": reason_tag,
                }
            )
            hud["demo_size"] = demo_buf.size
            hud["promoted_steps"] = promoted_steps_total
            hud["history"].append(
                (f"[+DEMO BUFFER] {rec.episode_id}: promoted {n_interventions} human steps ({reason_tag})", (34, 211, 238))
            )

        def _handle_confirmation(
            rec: SimEpisodeRecord,
            choice: str,
            *,
            event_type: str,
            observed_ep_idx: int,
        ) -> None:
            if choice not in ("success", "failure") or rec.confirmed_outcome is not None:
                return
            client.confirm_episode(
                rec.episode_id,
                choice,
                event_type=event_type,
                observed_episode_index=observed_ep_idx,
            )
            rec.confirmed_outcome = choice
            rel_stats = _apply_pending_relabels()
            st_now = client.status()
            hud["gate_active"] = bool(st_now["gate_active"])
            hud["gate_ess"] = float(st_now["gate"].get("ess", 0.0))
            hud["q_conf"] = float(st_now["q_conf"])
            hud["replay_fp"] = sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0)
            prefix = "ASYNC " if event_type == "async_operator_hotkey" else ""
            if rel_stats["revoked"] or rel_stats["restored"] or event_type == "async_operator_hotkey":
                hud["history"].append(
                    (
                        f"[{prefix}CONFIRM v{relabel_version}] {rec.episode_id} -> {choice} "
                        f"(revoked {rel_stats['revoked']} FP)",
                        (96, 165, 250),
                    )
                )
            if args.intvn_demo_policy == "confirmed_only" and rec.had_intervention and choice == "success":
                _promote_intvn(rec, f"{event_type}_success")

        audit_prompts_used = 0
        last_prompt_episode: int | None = None
        for ep_idx in range(1, int(args.episodes) + 1):
            if window.closed:
                break
            ep_id = f"ep_{ep_idx:05d}"
            obs, info = ew.reset(seed=int(sched[ep_idx - 1]))
            pa = np.zeros(3, dtype=np.float32)
            st = _policy_state(ew, obs, info, pa, 0, horizon, visual)
            frames = [_paired_frame(ew, st)]
            raw_steps: list[tuple] = []
            intvn_indices: list[int] = []
            in_intvn = False
            intvn_count = 0
            early_reset = False
            window.early_reset_requested = False

            for t in range(1, horizon + 1):
                if window.closed:
                    break
                if window.eval_requested:
                    window.eval_requested = False
                    ev_now = evaluate_held_out(evw, policy, horizon, window=window, hud=hud, delay_ms=25)
                    hud["eval_str"] = f"{ev_now['solved']} / {ev_now['total']} ({ev_now['rate']*100:.1f}%)"

                prev_unconfirmed = next(
                    (r for r in reversed(records) if r.confirmed_outcome is None and not r.early_reset),
                    None,
                )
                async_choice = None
                if prev_unconfirmed is not None:
                    if scripted_async_confirm_fn is not None:
                        async_choice = scripted_async_confirm_fn(ep_idx, t, prev_unconfirmed)
                    elif window.enabled:
                        async_choice = window.consume_async_confirm()
                if prev_unconfirmed is not None and async_choice in ("success", "failure"):
                    _handle_confirmation(
                        prev_unconfirmed,
                        async_choice,
                        event_type="async_operator_hotkey",
                        observed_ep_idx=ep_idx,
                    )

                human_act = None
                if scripted_teleop_fn is not None:
                    human_act, trig_early = scripted_teleop_fn(ep_idx, t, info)
                    if trig_early:
                        window.early_reset_requested = True
                else:
                    window.pump_events()
                    human_act = teleop.poll_action()

                if human_act is not None:
                    act_np = np.asarray(human_act, dtype=np.float32).reshape(3)
                    act_t = torch.as_tensor(act_np).reshape(1, -1)
                    intvn_indices.append(t - 1)
                    if not in_intvn:
                        intvn_count += 1
                    in_intvn = True
                    hud["owner"] = "HUMAN"
                else:
                    in_intvn = False
                    with torch.no_grad():
                        act_t = policy.select_action(_policy_input(st, device)).cpu()
                    act_np = act_t.squeeze(0).numpy()
                    hud["owner"] = "POLICY"

                nobs, _, env_term, env_trunc, info = ew.step(act_np)
                nst = _policy_state(ew, nobs, info, act_np, t, horizon, visual)
                if window.early_reset_requested:
                    early_reset = True
                    env_term = True
                is_succ = bool(info["is_success"])
                stop_now = bool(env_term or env_trunc or t == horizon or early_reset)
                capture = t % frame_stride == 0 or stop_now
                need_frame = capture or (window.enabled and window.needs_step_frames)
                cur_frame = _paired_frame(ew, nst) if need_frame else None
                if capture:
                    frames.append(cur_frame)
                raw_steps.append((st, act_t, nst, t, bool(env_term), bool(env_trunc), is_succ))
                st, pa = nst, act_np

                if window.enabled:
                    hud["stage"] = f"HiL-SERL Online Training | Ep {ep_idx}/{args.episodes}"
                    hud["ep_intvn_pct"] = 100.0 * len(intvn_indices) / float(t)
                    _update_hud_metrics(hud, info, t, horizon)
                    window.show(cur_frame, hud, overview_rgb=window.scene_overview(ew))

                if stop_now:
                    break

            if window.closed:
                break

            video = np.stack(frames)
            truth = int(info["is_success"]) and not early_reset
            had_intvn = len(intvn_indices) > 0
            off = info["offset_mm"]
            with torch.random.fork_rng(devices=["cuda"] if (not args.mock_scorer and torch.cuda.is_available()) else []):
                resp = client.score_episode(
                    ep_id,
                    ep_idx,
                    video,
                    had_intervention=had_intvn,
                    early_reset=early_reset,
                    episode_length=len(raw_steps),
                )
            issued_r = float(resp["issued_reward"])
            ep_trs = record_decoupled_episode(
                raw_steps, episode_reward=issued_r, horizon=horizon, terminate_on_success=False
            )
            start_slot = online_replay.position
            for tr in ep_trs:
                online_replay.add(*tr)
            end_slot = online_replay.position - 1

            rec = SimEpisodeRecord(
                episode_index=ep_idx,
                episode_id=ep_id,
                seed=int(sched[ep_idx - 1]),
                start_slot=start_slot,
                end_slot=end_slot,
                n_steps=len(raw_steps),
                true_success=int(truth),
                depth_mm=float(info["depth_mm"]),
                offset_x_mm=float(off[0]),
                offset_y_mm=float(off[1]),
                vlm_score=float(resp["vlm_score"]),
                vlm_reward=int(resp["vlm_reward"]),
                verifier_reward=int(resp["verifier_reward"]),
                initial_reward=issued_r,
                current_reward=issued_r,
                had_intervention=had_intvn,
                intervention_steps=len(intvn_indices),
                intervention_count=intvn_count,
                early_reset=early_reset,
                promoted_to_demo=False,
                gate_active=bool(resp["gate_active"]),
                suggest_audit=bool(resp.get("suggest_audit", False)),
                reason=str(resp["reason"]),
                final_frame=video[-1].copy(),
                raw_steps=raw_steps,
                intvn_step_indices=intvn_indices,
                confirmed_outcome="failure" if early_reset else None,
            )
            records.append(rec)
            ep_by_id[ep_id] = rec

            # Update HUD telemetry before confirmation prompt
            raw_s = _confusion(records, use_current=False)
            cov_s = _confusion(records, use_current=True)
            hud.update(
                {
                    "replay_size": online_replay.size,
                    "replay_fp": sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0),
                    "ep_intvn_pct": 100.0 * rec.intervention_steps / float(max(1, rec.n_steps)),
                    "roll_intvn_pct": 100.0 * np.mean([r.intervention_steps / float(max(1, r.n_steps)) for r in records[-10:]]),
                    "vlm_score": rec.vlm_score,
                    "vlm_reward": rec.vlm_reward,
                    "issued_reward": f"{rec.current_reward:.0f}",
                    "gate_active": rec.gate_active,
                    "gate_ess": float(resp.get("gate_ess", 0.0)),
                    "reason": rec.reason,
                    "raw_acc": raw_s["accuracy"],
                    "raw_fp": raw_s["fp"],
                    "cov_acc": cov_s["accuracy"],
                    "cov_fp": cov_s["fp"],
                }
            )

            window.publish_episode(rec, hud)
            # Optional selective / non-blocking human confirmation
            choice = "skip"
            if not early_reset:
                if scripted_confirm_fn is not None:
                    choice = scripted_confirm_fn(rec)
                elif window.enabled and _should_prompt_for_audit(rec, args, audit_prompts_used, last_prompt_episode):
                    audit_prompts_used += 1
                    last_prompt_episode = ep_idx
                    tag_why = "INTVN" if had_intvn else "AUDIT"
                    prompt = (
                        f"[{tag_why}] {ep_id} depth={rec.depth_mm:.1f}mm intvn={rec.intervention_steps}/{rec.n_steps} | "
                        f"VLM={rec.vlm_reward} CoVeR={rec.current_reward:.0f} -> [Y]=Success [N]=Failure [Enter]=Skip"
                    )
                    choice = window.ask_confirm(
                        rec.final_frame, hud, prompt,
                        overview_rgb=window.scene_overview(ew), timeout_s=float(args.auto_continue_s),
                    )

            if choice in ("success", "failure"):
                _handle_confirmation(
                    rec,
                    choice,
                    event_type="operator_cli",
                    observed_ep_idx=ep_idx,
                )

            # The service can issue relabels without a local Y/N, including during an early reset.
            # Drain them after registering the episode and before promotion or SAC samples replay.
            _apply_pending_relabels()

            if had_intvn and args.intvn_demo_policy == "verifier_positive" and rec.current_reward >= 0.5:
                _promote_intvn(rec, "verifier_positive")
            elif had_intvn and args.intvn_demo_policy == "legacy" and (rec.current_reward >= 0.5 or rec.true_success):
                _promote_intvn(rec, "legacy")

            if visual:
                losses = px.train_pixel_updates(learner, batches, args.updates_per_ep,
                                                tuning=px.ONLINE_PROFILES[args.profile])
            else:
                losses = {}
                for _ in range(int(args.updates_per_ep)):
                    losses = learner.update(batches).losses
            hud["sac_updates"] += int(args.updates_per_ep)
            window.publish_episode(rec, hud)
            for key in ("loss_actor", "loss_critic"):
                if key in losses:
                    hud[key] = float(losses[key])
            hud["temp"] = float(learner.temperature)
            hud["max_abs_q"] = _measure_max_abs_q(learner, online_replay, [r.end_slot for r in records])

            raw_s = _confusion(records, use_current=False)
            cov_s = _confusion(records, use_current=True)
            hud["raw_acc"] = raw_s["accuracy"]
            hud["raw_fp"] = raw_s["fp"]
            hud["cov_acc"] = cov_s["accuracy"]
            hud["cov_fp"] = cov_s["fp"]
            hud["replay_fp"] = sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0)

            tag = "EARLY_RST" if early_reset else ("TP" if rec.true_success and rec.current_reward >= 0.5 else ("FP->REV" if (not rec.true_success and rec.vlm_reward == 1 and rec.current_reward < 0.5) else ("FP" if rec.current_reward >= 0.5 else "TN")))
            col = (248, 113, 113) if tag in ("EARLY_RST", "FP") else ((96, 165, 250) if tag == "FP->REV" else ((52, 211, 153) if tag == "TP" else (148, 163, 184)))
            hud["history"].append(
                (
                    f"[{tag:<9s}] {ep_id} gt={rec.true_success} depth={rec.depth_mm:+5.1f}mm "
                    f"intvn={rec.intervention_steps:2d} vlm={rec.vlm_reward} cov={rec.current_reward:.0f}",
                    col,
                )
            )
            print(
                f"Ep {ep_idx:02d} | gt={rec.true_success} depth={rec.depth_mm:+5.1f}mm | "
                f"intvn={rec.intervention_steps}/{rec.n_steps} | vlm={rec.vlm_score:+6.3f}({rec.vlm_reward}) "
                f"| cov={rec.current_reward:.0f} | demo={demo_buf.size} replay_fp={hud['replay_fp']}",
                flush=True,
            )

            if args.eval_every > 0 and (ep_idx % int(args.eval_every) == 0 or ep_idx == int(args.episodes)):
                ev = evaluate_held_out(
                    evw,
                    policy,
                    horizon,
                    window=window if window.enabled else None,
                    hud=hud,
                    delay_ms=min(25, window.current_delay_ms()),
                )
                eval_points.append(
                    {
                        "episode": ep_idx,
                        "solved": ev["solved"],
                        "total": ev["total"],
                        "rate": ev["rate"],
                        "mean_depth_mm": ev["mean_depth_mm"],
                        "replay_fp": hud["replay_fp"],
                        "max_abs_q": hud["max_abs_q"],
                    }
                )
                hud["eval_str"] = f"{ev['solved']} / {ev['total']} ({ev['rate']*100:.1f}%)"
                print(
                    f"[Eval ep={ep_idx:02d}] held-out={ev['solved']}/{ev['total']} ({ev['rate']*100:.1f}%) "
                    f"| demo={demo_buf.size} replay_fp={hud['replay_fp']} max|Q|={hud['max_abs_q']:.3f}",
                    flush=True,
                )

        final_ev = evaluate_held_out(evw, policy, horizon)
        decoupling_audit = summarize_replay_decoupling(
            online_replay, [r.end_slot for r in records], [r.true_success for r in records]
        )
        ep_rows = load_records(log_dir / "episodes.jsonl") if (log_dir / "episodes.jsonl").is_file() else []
        ev_rows = load_records(log_dir / "events.jsonl") if (log_dir / "events.jsonl").is_file() else []
        log_audit_res = audit_operator_logs(ep_rows, ev_rows) if ep_rows else {}

        summary = {
            "config": {
                "seed": int(args.seed),
                "human_demos": int(args.human_demos),
                "auto_demos": int(args.auto_demos),
                "episodes": len(records),
                "updates_per_ep": int(args.updates_per_ep),
                "episode_steps": horizon,
                "step_delay_ms": args.step_delay_ms,
                "spacemouse_camera_frame": args.spacemouse_camera_frame,
                "spacemouse_feel": args.spacemouse_feel,
                "reward_frame_stride": frame_stride,
                "confirm_mode": args.confirm_mode,
                "audit_gap_episodes": args.audit_gap_episodes,
                "max_audit_prompts": args.max_audit_prompts,
                "audit_prompts_used": audit_prompts_used,
                "intvn_demo_policy": str(args.intvn_demo_policy),
                "mock_scorer": bool(args.mock_scorer),
                "native_viewer": bool(args.native_viewer),
                "policy_input": "dual_rgb_proprio" if visual else "state",
                "policy_device": str(device), "schedule": schedule,
                "conformal_mode": conformal_mode,
                "visual_profile": args.profile if visual else None,
                "demo_pct": demo_pct if visual else 50,
                "bc_steps": bc_steps if visual else 0,
                "critic_steps": critic_steps if visual else 0,
                "reward_frame_shape": [render_size, 2 * render_size, 3],
                "vlm_threshold": vlm_threshold,
                "radius": radius,
            },
            "elapsed_s": float(time.perf_counter() - t0),
            "demo_buffer_final_size": int(demo_buf.size),
            "online_replay_final_size": int(online_replay.size),
            "promoted_intvn_steps": int(promoted_steps_total),
            "sac_updates": int(hud["sac_updates"]),
            "visual_actor_updates": getattr(learner, "pixel_actor_steps", 0),
            "online_rewards_relabeled": online_relabels,
            "demo_rewards_relabeled": demo_relabels,
            "demo_buffer_promotions": demo_promotions,
            "raw_vlm_confusion": _confusion(records, use_current=False),
            "cover_confusion": _confusion(records, use_current=True),
            "eval_trajectory": eval_points,
            "final_held_out_eval": final_ev,
            "decoupling_audit": decoupling_audit,
            "log_audit": log_audit_res,
            "episodes": [
                {
                    "episode_index": r.episode_index,
                    "episode_id": r.episode_id,
                    "n_steps": r.n_steps,
                    "true_success": r.true_success,
                    "depth_mm": r.depth_mm,
                    "vlm_score": r.vlm_score,
                    "vlm_reward": r.vlm_reward,
                    "initial_reward": r.initial_reward,
                    "current_reward": r.current_reward,
                    "had_intervention": r.had_intervention,
                    "intervention_steps": r.intervention_steps,
                    "early_reset": r.early_reset,
                    "promoted_to_demo": r.promoted_to_demo,
                    "reason": r.reason,
                }
                for r in records
            ],
        }
        (out_dir / "session_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        window.close()
        ew.close()
        evw.close()
        server.shutdown()
        server.server_close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive HiL-SERL + CoVeR MuJoCo USB Insertion Workbench")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--visual-sac", action="store_true", help="Use front/side RGB + robot proprioception for SAC")
    parser.add_argument("--profile", choices=tuple(px.ONLINE_PROFILES), default="rlpd")
    parser.add_argument("--demo-pct", type=int, help="Visual replay demonstration percentage")
    parser.add_argument("--bc-steps", type=int, help="Visual actor warmup steps")
    parser.add_argument("--critic-steps", type=int, help="Visual critic warmup steps")
    parser.add_argument("--conformal-mode", choices=("loo", "insample"), help="Visual default: loo, state default: insample")
    parser.add_argument("--schedule", choices=("legacy","fresh"), help="Reset schedule (visual default: fresh)")
    parser.add_argument("--human-demos", type=int, default=2, help="Number of demos teleoperated live by user")
    parser.add_argument("--auto-demos", type=int, default=13, help="Expert warmup demos alongside human demos")
    parser.add_argument("--episodes", type=int, default=60, help="Total online RL episodes")
    parser.add_argument("--updates-per-ep", type=int, default=35)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--step-delay-ms", type=int, default=70, help="Step interval (ms) for comfortable human takeover")
    parser.add_argument("--episode-steps", type=int, help="Steps per USB episode, up to 120 (default: 25)")
    parser.add_argument(
        "--confirm-mode",
        choices=("selective", "async_only", "every"),
        default="selective",
        help="When to prompt at episode end: selective (verifier suggestions only), async_only (0 pause), or every",
    )
    parser.add_argument(
        "--max-audit-prompts",
        type=int,
        default=12,
        help="Total popup limit in selective mode, including human-intervened episodes",
    )
    parser.add_argument("--audit-gap-episodes", type=int, default=5,
                        help="Minimum episode-index distance between selective audit popups")
    parser.add_argument(
        "--auto-continue-s",
        type=float,
        default=3.0,
        help="Auto-skip selective prompt after S seconds (0 = wait indefinitely for Y/N/Enter)",
    )
    parser.add_argument("--render-size", type=int, help="Pixels per side of each reward camera (GUI: 192, headless: 128)")
    parser.add_argument(
        "--intvn-demo-policy",
        choices=("confirmed_only", "verifier_positive", "legacy"),
        default="confirmed_only",
    )
    parser.add_argument("--spacemouse", action="store_true", help="Enable calibrated SpaceMouse teleop + intervention")
    parser.add_argument("--spacemouse-camera-frame", action="store_true",
                        help="Align SpaceMouse and keyboard movement with the native viewer's heading")
    parser.add_argument("--spacemouse-feel", choices=("precision", "crisp", "fast", "legacy"),
                        help="Override the SpaceMouse response curve for this session")
    parser.add_argument("--mock-scorer", action="store_true", help="Use fast mock scorer instead of Qwen3-VL-2B")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true", help="Disable graphical windows")
    display.add_argument("--native-viewer", action="store_true",
                         help="Open the native MuJoCo viewer with a separate CoVeR Y/N panel")
    parser.add_argument(
        "--bootstrap-on-trunc",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--out-dir", help="Output directory for a new session (default: a unique results/hilserl_usb_live_session/run-* directory)"
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_hilserl_session(args)


if __name__ == "__main__":
    main()
