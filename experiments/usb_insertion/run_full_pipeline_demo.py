#!/usr/bin/env python3
"""End-to-end MuJoCo USB Insertion full-pipeline demo:
1) Expert demos + Qwen3-VL-2B calibration + CoVeRHTTPServer startup
2) Phase-1 online SAC exploration judged live via HTTP by Qwen3-VL + CoVeR
3) Delayed operator confirmations + IPW-LOO gate activation + retroactive replay relabeling
4) Phase-2 continued online RLPD training with zero extra human popups
5) Final held-out evaluation across 9 unseen sockets, log_audit report, plots, gallery & GIF
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from lerobot.rl.buffer import ReplayBuffer

from cover.envs import TASK_SPECS, make_task_env
from cover.envs.tabletop_envs import expert_action, obs_vec_from_step, two_view_frame
from cover.log_audit import audit_operator_logs, load_records
from cover.paths import MODEL_PATH as DEFAULT_MODEL_PATH, RESULTS_DIR
from cover.real_robot.cover_server import CoVeRHTTPServer, CoVeRRealRobotEngine, QwenVisualVideoScorer
from cover.real_robot.hilserl_bridge import CoVeRHTTPClient
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner
from cover.transitions import (
    assert_done_trunc_unchanged,
    record_decoupled_episode,
    summarize_replay_decoupling,
)
from cover.usb_rollouts import CAL_SEEDS, EVAL_SEEDS, TRAIN_SEEDS


@dataclass
class EpisodeRecord:
    episode_index: int
    episode_id: str
    phase: int
    seed: int
    start_slot: int
    end_slot: int
    n_steps: int
    true_success: int
    ever_success: int
    depth_mm: float
    offset_mm: float
    vlm_score: float
    vlm_reward: int
    verifier_reward: int
    initial_reward: float
    current_reward: float
    audit_prob: float
    suggest_audit: bool
    gate_active: bool
    reason: str
    final_frame: np.ndarray


def make_schedule(seed: int, episodes: int) -> list[int]:
    rng = random.Random(seed)
    out: list[int] = []
    while len(out) < episodes:
        block = list(TRAIN_SEEDS)
        rng.shuffle(block)
        out.extend(block)
    return out[:episodes]


def rollout_episode(
    env_w,
    reset_seed: int,
    policy,
    *,
    mode: str,
    horizon: int,
    capture: bool = True,
    on_step: Callable[[np.ndarray, int, dict[str, Any]], None] | None = None,
) -> tuple[list[tuple], dict[str, Any], np.ndarray | None]:
    obs, info = env_w.reset(seed=reset_seed)
    need_frames = capture or (on_step is not None)
    init_frame = two_view_frame("usb_insertion", env_w) if need_frames else None
    frames = [init_frame] if (capture and init_frame is not None) else None
    if on_step is not None and init_frame is not None:
        on_step(init_frame, 0, info)
    pa = np.zeros(3, dtype=np.float32)
    st = {OBS_KEY: torch.as_tensor(obs_vec_from_step("usb_insertion", obs, info, pa, 0, horizon)).reshape(1, -1)}
    raw_steps: list[tuple] = []
    ever_success = False

    for t in range(1, horizon + 1):
        if mode == "deterministic":
            with torch.no_grad():
                _, _, mean = policy.actor(st)
                act_t = mean.tanh()
        else:
            with torch.no_grad():
                act_t = policy.select_action(st)
        act_np = act_t.squeeze(0).numpy()
        nobs, _, env_term, env_trunc, info = env_w.step(act_np)
        nst = {
            OBS_KEY: torch.as_tensor(obs_vec_from_step("usb_insertion", nobs, info, act_np, t, horizon)).reshape(1, -1)
        }
        is_succ = bool(info["is_success"])
        ever_success = ever_success or is_succ
        stop_now = bool(env_term or env_trunc or t == horizon)
        cur_frame = two_view_frame("usb_insertion", env_w) if (on_step is not None or (capture and (t % 6 == 0 or stop_now))) else None
        if frames is not None and cur_frame is not None and (t % 6 == 0 or stop_now):
            frames.append(cur_frame)
        if on_step is not None and cur_frame is not None:
            on_step(cur_frame, t, info)
        raw_steps.append((st, act_t, nst, t, bool(env_term), bool(env_trunc), is_succ))
        st, pa = nst, act_np
        if stop_now:
            break

    out_info = dict(info)
    out_info["ever_success"] = bool(ever_success)
    out_info["terminal_success"] = bool(info["is_success"])
    return raw_steps, out_info, (np.stack(frames) if frames is not None else None)


def generate_expert_demos(
    env_w,
    seed: int,
    horizon: int,
    *,
    on_step: Callable[[np.ndarray, int, dict[str, Any], int], None] | None = None,
) -> tuple[list[tuple], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    demo_seeds = (*CAL_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS)
    demos: list[tuple] = []
    pos_clips: list[np.ndarray] = []

    for demo_idx, s in enumerate(demo_seeds, start=1):
        obs, info = env_w.reset(seed=s)
        pa = np.zeros(3, dtype=np.float32)
        st = {OBS_KEY: torch.as_tensor(obs_vec_from_step("usb_insertion", obs, info, pa, 0, horizon)).reshape(1, -1)}
        need_clip = len(pos_clips) < 5
        init_frame = two_view_frame("usb_insertion", env_w) if (need_clip or on_step is not None) else None
        frames = [init_frame] if (need_clip and init_frame is not None) else None
        if on_step is not None and init_frame is not None and demo_idx <= 3:
            on_step(init_frame, 0, info, demo_idx)
        raw_steps: list[tuple] = []
        for t in range(1, horizon + 1):
            a = expert_action("usb_insertion", info, t, rng)
            nobs, _, env_term, env_trunc, info = env_w.step(a)
            nst = {OBS_KEY: torch.as_tensor(obs_vec_from_step("usb_insertion", nobs, info, a, t, horizon)).reshape(1, -1)}
            is_succ = bool(info["is_success"])
            stop_now = bool(env_term or env_trunc or t == horizon)
            show_now = on_step is not None and demo_idx <= 3
            cur_frame = two_view_frame("usb_insertion", env_w) if (show_now or (frames is not None and (t % 6 == 0 or stop_now))) else None
            if frames is not None and cur_frame is not None and (t % 6 == 0 or stop_now):
                frames.append(cur_frame)
            if show_now and cur_frame is not None:
                on_step(cur_frame, t, info, demo_idx)
            raw_steps.append((st, torch.as_tensor(a).reshape(1, -1), nst, t, bool(env_term), bool(env_trunc), is_succ))
            st, pa = nst, a
            if stop_now:
                break
        final_succ = bool(info["is_success"])
        if final_succ and frames is not None and len(pos_clips) < 5:
            pos_clips.append(np.stack(frames))
        demos.extend(
            record_decoupled_episode(
                raw_steps,
                episode_reward=float(final_succ),
                horizon=horizon,
                terminate_on_success=False,
            )
        )
    if len(pos_clips) < 5:
        raise RuntimeError(f"Expected 5 positive expert clips, got {len(pos_clips)}")
    return demos, pos_clips


@torch.no_grad()
def evaluate_held_out(
    eval_w,
    policy,
    horizon: int,
    *,
    on_step: Callable[[np.ndarray, int, dict[str, Any], int], None] | None = None,
) -> dict[str, Any]:
    was_train = policy.training
    policy.eval()
    solved = 0
    depths = []
    details = []
    try:
        with torch.random.fork_rng(devices=[]):
            for s in EVAL_SEEDS:
                cb = (lambda f, t, inf, _s=s: on_step(f, t, inf, int(_s))) if on_step is not None else None
                steps, info, frames = rollout_episode(
                    eval_w, s, policy, mode="deterministic", horizon=horizon, capture=True, on_step=cb
                )
                succ = int(info["is_success"])
                dep = float(info["depth_mm"])
                off = float(np.linalg.norm(info["offset_mm"]))
                solved += succ
                depths.append(dep)
                details.append(
                    {
                        "seed": int(s),
                        "success": succ,
                        "depth_mm": dep,
                        "offset_mm": off,
                        "n_steps": len(steps),
                        "final_frame": frames[-1],
                    }
                )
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
def measure_critic_max_abs_q(learner, replay: ReplayBuffer, end_slots: list[int]) -> float:
    if not end_slots:
        return 0.0
    s_all = {OBS_KEY: replay.states[OBS_KEY][end_slots]}
    a_all = replay.actions[end_slots]
    q_all = learner._critic_forward(s_all, a_all, use_target=False).min(dim=0).values
    return float(q_all.abs().max().item())


def confusion_stats(records: list[EpisodeRecord], *, use_current: bool) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for r in records:
        pred = 1 if (r.current_reward >= 0.5 if use_current else r.vlm_reward == 1) else 0
        gt = int(r.true_success)
        tp += int(pred == 1 and gt == 1)
        fp += int(pred == 1 and gt == 0)
        fn += int(pred == 0 and gt == 1)
        tn += int(pred == 0 and gt == 0)
    total = max(1, len(records))
    acc = (tp + tn) / total
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": float(acc),
        "precision": prec,
        "predicted_positive": tp + fp,
        "recall": float(rec),
    }


def _load_pil_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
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


class LivePipelineWindow:
    """Real-time Tkinter dashboard displaying MuJoCo dual-view frames, judgments, RL stats & Y/N audits."""

    W = 1140
    H = 680

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.closed = False
        self.paused = False
        self._answer: int | None = None
        self._photo = None
        self._root = None
        self._label = None
        self._tk = None
        self._itk = None
        self._f_title = _load_pil_bold(20)
        self._f_head = _load_pil_bold(15)
        self._f_txt = _load_pil_font(13)
        self._f_sm = _load_pil_font(12)

        if not self.enabled:
            return
        import tkinter as tk
        from PIL import ImageTk

        self._tk = tk
        self._itk = ImageTk
        root = tk.Tk()
        root.title("CoVeR Live MuJoCo USB Insertion | Qwen3-VL + RLPD SAC")
        root.configure(bg="#0f172a")
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.bind("<KeyPress-q>", lambda _e: self._on_close())
        root.bind("<KeyPress-Q>", lambda _e: self._on_close())
        root.bind("<space>", lambda _e: self._toggle_pause())
        root.bind("<KeyPress-y>", lambda _e: self._set_answer(1))
        root.bind("<KeyPress-Y>", lambda _e: self._set_answer(1))
        root.bind("<KeyPress-n>", lambda _e: self._set_answer(0))
        root.bind("<KeyPress-N>", lambda _e: self._set_answer(0))
        label = tk.Label(root, bd=0, bg="#0f172a")
        label.pack()
        root.update_idletasks()
        root.update()
        self._root = root
        self._label = label

    def _on_close(self) -> None:
        self.closed = True
        self.paused = False
        if self._answer is None:
            self._answer = 0

    def _toggle_pause(self) -> None:
        self.paused = not self.paused

    def _set_answer(self, val: int) -> None:
        self._answer = int(val)

    def _render_canvas(
        self,
        frame_rgb: np.ndarray,
        hud: dict[str, Any],
        prompt_line: str | None = None,
    ) -> Image.Image:
        canvas = Image.new("RGB", (self.W, self.H), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)

        # Top status bar
        draw.rounded_rectangle((16, 12, self.W - 16, 58), radius=8, fill=(30, 41, 59), outline=(71, 85, 105), width=2)
        stage_text = str(hud.get("stage", "CoVeR Live MuJoCo Pipeline"))
        draw.text((28, 22), stage_text, fill=(248, 250, 252), font=self._f_title)
        ctrl_text = "[PAUSED - Press Space]" if self.paused else "[Space]=Pause  [Q]=Quit"
        draw.text((self.W - 245, 25), ctrl_text, fill=(251, 191, 36) if self.paused else (148, 163, 184), font=self._f_sm)

        # Left camera card (768 x 384 video inside 784 x 400 card)
        draw.rounded_rectangle((16, 68, 804, 468), radius=8, fill=(17, 24, 39), outline=(56, 189, 248), width=2)
        view_img = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).resize((768, 384), Image.Resampling.BILINEAR)
        canvas.paste(view_img, (24, 76))
        draw.text((34, 82), "Front View", fill=(248, 250, 252), font=self._f_sm)
        draw.text((418, 82), "Side View", fill=(248, 250, 252), font=self._f_sm)

        # Right telemetry panel
        rx0, ry0, rx1, ry1 = 816, 68, self.W - 16, 468
        draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=8, fill=(24, 32, 48), outline=(71, 85, 105), width=2)
        y = ry0 + 14
        x = rx0 + 14

        draw.text((x, y), "Physical State", fill=(56, 189, 248), font=self._f_head)
        y += 22
        gt_val = hud.get("true_success")
        gt_str = "SUCCESS" if gt_val else ("FAIL" if gt_val is not None else "-")
        gt_col = (52, 211, 153) if gt_val else ((248, 113, 113) if gt_val is not None else (203, 213, 225))
        draw.text((x, y), f"Step: {hud.get('step', '-')}/{hud.get('horizon', 25)}", fill=(226, 232, 240), font=self._f_txt)
        y += 19
        draw.text((x, y), f"Depth: {hud.get('depth_mm', 0.0):+5.2f} mm   Off: {hud.get('offset_mm', 0.0):.2f} mm", fill=(226, 232, 240), font=self._f_txt)
        y += 19
        draw.text((x, y), f"Physical GT: {gt_str}", fill=gt_col, font=self._f_head)
        y += 28

        draw.text((x, y), "Qwen3-VL + CoVeR Audit", fill=(251, 191, 36), font=self._f_head)
        y += 22
        v_sc = hud.get("vlm_score")
        v_thr = hud.get("vlm_threshold")
        sc_str = f"{v_sc:+.3f}" if v_sc is not None else "-"
        thr_str = f"{v_thr:+.3f}" if v_thr is not None else "-"
        draw.text((x, y), f"VLM Score: {sc_str}  (thr {thr_str})", fill=(226, 232, 240), font=self._f_txt)
        y += 19
        draw.text((x, y), f"Raw VLM: {hud.get('vlm_reward', '-')}   CoVeR: {hud.get('issued_reward', '-')}", fill=(226, 232, 240), font=self._f_txt)
        y += 19
        gate_str = f"ON (ess={hud.get('gate_ess', 0.0):.1f})" if hud.get("gate_active") else "OFF (cold)"
        draw.text((x, y), f"IPW Gate: {gate_str}", fill=(52, 211, 153) if hud.get("gate_active") else (148, 163, 184), font=self._f_txt)
        y += 19
        draw.text((x, y), f"Reason: {str(hud.get('reason', '-'))[:32]}", fill=(203, 213, 225), font=self._f_sm)
        y += 26

        draw.text((x, y), "RLPD MultiStepSAC Progress", fill=(52, 211, 153), font=self._f_head)
        y += 22
        draw.text((x, y), f"SAC Updates: {hud.get('sac_updates', 0)}   max|Q|: {hud.get('max_abs_q', 0.0):.3f}", fill=(226, 232, 240), font=self._f_txt)
        y += 19
        draw.text((x, y), f"Active Replay FPs: {hud.get('replay_fp', 0)}", fill=(248, 113, 113) if hud.get("replay_fp", 0) > 0 else (52, 211, 153), font=self._f_txt)
        y += 19
        draw.text((x, y), f"Held-out Eval: {hud.get('eval_str', '- / 9')}", fill=(96, 165, 250), font=self._f_head)
        y += 22
        draw.text((x, y), f"Raw Acc={hud.get('raw_acc', 0.0)*100:4.1f}% (FP={hud.get('raw_fp', 0)})", fill=(148, 163, 184), font=self._f_sm)
        y += 17
        draw.text((x, y), f"CoVeR Acc={hud.get('cov_acc', 0.0)*100:4.1f}% (FP={hud.get('cov_fp', 0)})", fill=(52, 211, 153), font=self._f_sm)

        # Bottom history & human prompt card
        bx0, by0, bx1, by1 = 16, 478, self.W - 16, self.H - 12
        outline_col = (251, 191, 36) if prompt_line else (71, 85, 105)
        draw.rounded_rectangle((bx0, by0, bx1, by1), radius=8, fill=(24, 32, 48), outline=outline_col, width=2)
        if prompt_line:
            draw.rounded_rectangle((bx0 + 12, by0 + 10, bx1 - 12, by0 + 58), radius=6, fill=(69, 26, 3), outline=(251, 191, 36), width=2)
            draw.text((bx0 + 24, by0 + 24), prompt_line, fill=(253, 224, 71), font=self._f_head)
            hy = by0 + 66
        else:
            draw.text((bx0 + 14, by0 + 10), "Recent Online Judgments & Events:", fill=(148, 163, 184), font=self._f_head)
            hy = by0 + 34

        for entry_text, entry_col in list(hud.get("history", []))[-7:]:
            if hy > by1 - 20:
                break
            draw.text((bx0 + 18, hy), entry_text, fill=entry_col, font=self._f_sm)
            hy += 20

        return canvas

    def show(self, frame_rgb: np.ndarray, hud: dict[str, Any], delay_ms: int = 0) -> None:
        if not self.enabled or self.closed or self._root is None:
            return
        while True:
            if self.closed:
                return
            try:
                canvas = self._render_canvas(frame_rgb, hud, prompt_line=hud.get("prompt_line"))
                self._photo = self._itk.PhotoImage(image=canvas)
                self._label.configure(image=self._photo)
                self._root.update_idletasks()
                self._root.update()
            except Exception:
                self.closed = True
                return
            if not self.paused:
                break
            time.sleep(0.03)
        if delay_ms > 0:
            deadline = time.perf_counter() + delay_ms / 1000.0
            while time.perf_counter() < deadline and not self.closed:
                try:
                    self._root.update()
                except Exception:
                    self.closed = True
                    return
                if self.paused:
                    deadline += 0.03
                time.sleep(0.005)

    def ask_human(self, frame_rgb: np.ndarray, hud: dict[str, Any], prompt_line: str) -> int:
        if not self.enabled or self._root is None:
            ans = input(f"\n{prompt_line} [y/N]: ").strip().lower()
            return 1 if ans in {"y", "yes", "1"} else 0
        if self.closed:
            return 0
        self._answer = None
        banner = f"{prompt_line}   Press [Y] = SUCCESS  |  [N] = FAILURE"
        while self._answer is None and not self.closed:
            try:
                canvas = self._render_canvas(frame_rgb, hud, prompt_line=banner)
                self._photo = self._itk.PhotoImage(image=canvas)
                self._label.configure(image=self._photo)
                self._root.update_idletasks()
                self._root.update()
            except Exception:
                self.closed = True
                return 0
            time.sleep(0.015)
        return 1 if self._answer == 1 else 0

    def close(self) -> None:
        if self._root is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None


def make_curves_figure(
    out_path: Path,
    eval_points: list[dict[str, Any]],
    records: list[EpisodeRecord],
    vlm_threshold: float,
    phase1_eps: int,
    raw_stats: dict[str, Any],
    cover_stats: dict[str, Any],
) -> None:
    W, H = 1600, 1080
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    f_title = _load_pil_bold(24)
    f_sub = _load_pil_bold(18)
    f_lbl = _load_pil_font(14)
    f_sm = _load_pil_font(12)

    draw.text(
        (36, 18),
        "MuJoCo USB Insertion Full Pipeline: Qwen3-VL + CoVeR HTTP Server + RLPD MultiStepSAC",
        fill=(15, 23, 42),
        font=f_title,
    )

    panels = [
        (36, 68, 780, 540),
        (820, 68, 1564, 540),
        (36, 575, 780, 1046),
        (820, 575, 1564, 1046),
    ]
    for rect in panels:
        draw.rounded_rectangle(rect, radius=10, fill=(255, 255, 255), outline=(203, 213, 225), width=2)

    def _map_pt(box, x, y, xmin, xmax, ymin, ymax):
        px0, py0, px1, py1 = box
        tx = (float(x) - xmin) / max(1e-9, xmax - xmin)
        ty = (float(y) - ymin) / max(1e-9, ymax - ymin)
        return int(round(px0 + tx * (px1 - px0))), int(round(py1 - ty * (py1 - py0)))

    total_eps = max(1, len(records))
    xs_eval = [p["episode"] for p in eval_points]

    # Panel 1: Held-out Eval & Rolling Online True Success
    p1 = (110, 128, 745, 472)
    draw.text((54, 82), "1. RL Policy Learning & Recovery Trajectory", fill=(15, 23, 42), font=f_sub)
    for ytick in (0, 25, 50, 75, 100):
        _, py = _map_pt(p1, 0, ytick, 0, total_eps, -5, 108)
        draw.line((p1[0], py, p1[2], py), fill=(226, 232, 240), width=1)
        draw.text((p1[0] - 42, py - 8), f"{ytick}%", fill=(100, 116, 139), font=f_sm)
    for xtick in range(0, total_eps + 1, 10):
        px, _ = _map_pt(p1, xtick, 0, 0, total_eps, -5, 108)
        draw.line((px, p1[1], px, p1[3]), fill=(241, 245, 249), width=1)
        draw.text((px - 10, p1[3] + 8), str(xtick), fill=(100, 116, 139), font=f_sm)
    draw.rectangle(p1, outline=(148, 163, 184), width=1)

    sx, _ = _map_pt(p1, phase1_eps + 0.5, 0, 0, total_eps, -5, 108)
    for yy in range(p1[1], p1[3], 10):
        draw.line((sx, yy, sx, min(yy + 5, p1[3])), fill=(245, 158, 11), width=2)

    roll_pts = [
        _map_pt(
            p1,
            records[i].episode_index,
            100.0 * np.mean([records[j].true_success for j in range(max(0, i - 4), i + 1)]),
            0,
            total_eps,
            -5,
            108,
        )
        for i in range(len(records))
    ]
    if len(roll_pts) >= 2:
        draw.line(roll_pts, fill=(16, 185, 129), width=3)

    eval_pts = [_map_pt(p1, p["episode"], p["rate"] * 100.0, 0, total_eps, -5, 108) for p in eval_points]
    if len(eval_pts) >= 2:
        draw.line(eval_pts, fill=(37, 99, 235), width=4)
    for px, py in eval_pts:
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(37, 99, 235), outline=(255, 255, 255))
    draw.text((120, 496), "Blue: Held-out (9 unseen sockets) | Green: Train 5-ep rolling | Amber: Stage 3 relabel", fill=(51, 65, 85), font=f_lbl)

    # Panel 2: VLM Score & Verification Decisions
    p2 = (894, 128, 1529, 472)
    draw.text((838, 82), "2. Per-Episode VLM Score vs CoVeR Decision", fill=(15, 23, 42), font=f_sub)
    all_sc = [r.vlm_score for r in records] + [vlm_threshold]
    smin = min(all_sc) - 0.15
    smax = max(all_sc) + 0.15
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = smin + frac * (smax - smin)
        _, py = _map_pt(p2, 0, yv, 0, total_eps, smin, smax)
        draw.line((p2[0], py, p2[2], py), fill=(226, 232, 240), width=1)
        draw.text((p2[0] - 58, py - 8), f"{yv:+.2f}", fill=(100, 116, 139), font=f_sm)
    draw.rectangle(p2, outline=(148, 163, 184), width=1)

    _, thr_y = _map_pt(p2, 0, vlm_threshold, 0, total_eps, smin, smax)
    for xx in range(p2[0], p2[2], 12):
        draw.line((xx, thr_y, min(xx + 6, p2[2]), thr_y), fill=(15, 23, 42), width=2)
    sx2, _ = _map_pt(p2, phase1_eps + 0.5, smin, 0, total_eps, smin, smax)
    for yy in range(p2[1], p2[3], 10):
        draw.line((sx2, yy, sx2, min(yy + 5, p2[3])), fill=(245, 158, 11), width=2)

    for r in records:
        px, py = _map_pt(p2, r.episode_index, r.vlm_score, 0, total_eps, smin, smax)
        if r.true_success == 1 and r.current_reward >= 0.5:
            col = (16, 185, 129)
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=col, outline=(255, 255, 255))
        elif r.true_success == 0 and r.vlm_reward == 1 and r.current_reward < 0.5:
            col = (37, 99, 235)
            draw.polygon([(px, py - 6), (px - 6, py + 5), (px + 6, py + 5)], fill=col, outline=(255, 255, 255))
        elif r.true_success == 0 and r.current_reward >= 0.5:
            draw.line((px - 5, py - 5, px + 5, py + 5), fill=(220, 38, 38), width=3)
            draw.line((px - 5, py + 5, px + 5, py - 5), fill=(220, 38, 38), width=3)
        elif r.true_success == 1 and r.current_reward < 0.5:
            draw.rectangle((px - 5, py - 5, px + 5, py + 5), fill=(249, 115, 22))
        else:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(100, 116, 139))
    draw.text((888, 496), "Green: TP | Blue Tri: VLM FP Revoked | Gray: TN | Red X: Rem FP | Orange: FN", fill=(51, 65, 85), font=f_lbl)

    # Panel 3: Replay FP Poison Count & Critic max|Q|
    p3 = (110, 635, 705, 978)
    draw.text((54, 590), "3. Replay Purification (FP Drop) & Critic max|Q|", fill=(15, 23, 42), font=f_sub)
    max_fp = max(1, max(p["replay_fp"] for p in eval_points))
    max_q = max(1.0, max(p["max_abs_q"] for p in eval_points) * 1.15)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        fv = frac * max_fp
        qv = frac * max_q
        _, py = _map_pt(p3, 0, fv, 0, total_eps, 0, max_fp * 1.1)
        draw.line((p3[0], py, p3[2], py), fill=(226, 232, 240), width=1)
        draw.text((p3[0] - 42, py - 8), f"{fv:.0f}", fill=(220, 38, 38), font=f_sm)
        draw.text((p3[2] + 8, py - 8), f"{qv:.2f}", fill=(124, 58, 237), font=f_sm)
    draw.rectangle(p3, outline=(148, 163, 184), width=1)

    sx3, _ = _map_pt(p3, phase1_eps + 0.5, 0, 0, total_eps, 0, max_fp * 1.1)
    for yy in range(p3[1], p3[3], 10):
        draw.line((sx3, yy, sx3, min(yy + 5, p3[3])), fill=(245, 158, 11), width=2)

    fp_pts = [_map_pt(p3, p["episode"], p["replay_fp"], 0, total_eps, 0, max_fp * 1.1) for p in eval_points]
    q_pts = [_map_pt(p3, p["episode"], p["max_abs_q"], 0, total_eps, 0, max_q) for p in eval_points]
    if len(fp_pts) >= 2:
        draw.line(fp_pts, fill=(220, 38, 38), width=4)
    for px, py in fp_pts:
        draw.rectangle((px - 4, py - 4, px + 4, py + 4), fill=(220, 38, 38))
    if len(q_pts) >= 2:
        draw.line(q_pts, fill=(124, 58, 237), width=3)
    for px, py in q_pts:
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(124, 58, 237))
    draw.text((110, 1002), "Red (Left Axis): Active Replay FPs | Purple (Right Axis): Critic max|Q|", fill=(51, 65, 85), font=f_lbl)

    # Panel 4: Raw VLM vs CoVeR Bar Chart
    p4 = (894, 635, 1529, 978)
    draw.text((838, 590), "4. Raw VLM Predictions vs. Final Replay Labels", fill=(15, 23, 42), font=f_sub)
    for ytick in (0, 25, 50, 75, 100):
        _, py = _map_pt(p4, 0, ytick, 0, 3, 0, 115)
        draw.line((p4[0], py, p4[2], py), fill=(226, 232, 240), width=1)
        draw.text((p4[0] - 46, py - 8), f"{ytick}%", fill=(100, 116, 139), font=f_sm)
    draw.rectangle(p4, outline=(148, 163, 184), width=1)

    bar_names = ["Accuracy", "Precision", "Recall"]
    for i, (name, key) in enumerate(zip(bar_names, ("accuracy", "precision", "recall"), strict=True)):
        cx, _ = _map_pt(p4, i + 0.5, 0, 0, 3, 0, 115)
        for x, stats, color in (
            (cx - 60, raw_stats, (148, 163, 184)),
            (cx + 4, cover_stats, (37, 99, 235)),
        ):
            value = stats[key]
            if value is None:
                draw.text((x + 4, p4[3] - 18), "N/A", fill=color, font=f_sm)
            else:
                _, y = _map_pt(p4, i + 0.5, value * 100.0, 0, 3, 0, 115)
                draw.rectangle((x, y, x + 56, p4[3]), fill=color)
                draw.text((x + 4, y - 18), f"{value:.1%}", fill=color, font=f_sm)
        draw.text((cx - 28, p4[3] + 10), name, fill=(15, 23, 42), font=f_lbl)
    draw.text(
        (894, 1002),
        f"Gray: Raw VLM (FP={raw_stats['fp']}, FN={raw_stats['fn']}) | Blue: Final replay (FP={cover_stats['fp']}, FN={cover_stats['fn']}, positives={cover_stats['predicted_positive']})",
        fill=(51, 65, 85),
        font=f_lbl,
    )

    img.save(out_path)


def make_gallery_figure(out_path: Path, tiles: list[dict[str, Any]]) -> None:
    cols = 3
    rows = max(1, (len(tiles) + cols - 1) // cols)
    tile_w, tile_h = 520, 340
    margin_x, margin_y = 28, 70
    W = margin_x * (cols + 1) + tile_w * cols
    H = margin_y + rows * (tile_h + 24)
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    f_title = _load_pil_bold(22)
    f_card = _load_pil_bold(16)
    f_cap = _load_pil_font(13)

    draw.text(
        (28, 20),
        "Dual-View (Front | Side) MuJoCo USB Frames: VLM Score vs CoVeR Decision vs Physical GT",
        fill=(15, 23, 42),
        font=f_title,
    )

    color_map = {
        "#059669": (5, 150, 105),
        "#2563eb": (37, 99, 235),
        "#475569": (71, 85, 105),
        "#10b981": (16, 185, 129),
        "#dc2626": (220, 38, 38),
    }
    for idx, item in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = margin_x + c * (tile_w + margin_x)
        y0 = margin_y + r * (tile_h + 24)
        col = color_map.get(item["color"], (51, 65, 85))
        draw.rounded_rectangle((x0, y0, x0 + tile_w, y0 + tile_h), radius=8, fill=(255, 255, 255), outline=col, width=3)
        draw.text((x0 + 12, y0 + 10), item["title"], fill=col, font=f_card)
        frame_resized = Image.fromarray(item["frame"]).resize((tile_w - 24, (tile_w - 24) // 2), Image.Resampling.BILINEAR)
        img.paste(frame_resized, (x0 + 12, y0 + 38))
        draw.text((x0 + 12, y0 + tile_h - 34), item["caption"], fill=(30, 41, 59), font=f_cap)

    img.save(out_path)


def record_eval_gif(out_path: Path, eval_w, policy, horizon: int, seeds: tuple[int, ...]) -> None:
    was_train = policy.training
    policy.eval()
    gif_frames: list[Image.Image] = []
    try:
        for sock_seed in seeds:
            obs, info = eval_w.reset(seed=int(sock_seed))
            pa = np.zeros(3, dtype=np.float32)
            st = {OBS_KEY: torch.as_tensor(obs_vec_from_step("usb_insertion", obs, info, pa, 0, horizon)).reshape(1, -1)}
            for t in range(0, horizon + 1):
                frame = two_view_frame("usb_insertion", eval_w)
                canvas = np.zeros((164, 256, 3), dtype=np.uint8)
                canvas[36:, :, :] = frame
                canvas[:36, :, :] = (20, 26, 38)
                succ = bool(info["is_success"])
                dep = float(info["depth_mm"])
                off = float(np.linalg.norm(info["offset_mm"]))
                col = (52, 211, 153) if succ else (248, 113, 113)
                cv2.putText(
                    canvas,
                    f"Eval Socket {sock_seed} | step {t}/{horizon}",
                    (6, 13),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (238, 242, 248),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    f"depth={dep:.1f}mm off={off:.2f}mm [{'OK' if succ else '...'}]",
                    (6, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.37,
                    col,
                    1,
                    cv2.LINE_AA,
                )
                gif_frames.append(Image.fromarray(canvas))
                if t == horizon:
                    # Pause briefly on final frame of each rollout
                    for _ in range(5):
                        gif_frames.append(Image.fromarray(canvas))
                    break
                with torch.no_grad():
                    _, _, mean = policy.actor(st)
                    act_t = mean.tanh()
                act_np = act_t.squeeze(0).numpy()
                nobs, _, _, _, info = eval_w.step(act_np)
                st = {
                    OBS_KEY: torch.as_tensor(
                        obs_vec_from_step("usb_insertion", nobs, info, act_np, t + 1, horizon)
                    ).reshape(1, -1)
                }
                pa = act_np
    finally:
        policy.train(was_train)

    if gif_frames:
        gif_frames[0].save(
            out_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=110,
            loop=0,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="End-to-end MuJoCo USB Insertion CoVeR + RLPD demo")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--phase1-episodes", type=int, default=20)
    parser.add_argument("--phase2-episodes", type=int, default=35)
    parser.add_argument("--confirm-k", type=int, default=8)
    parser.add_argument("--updates-per-ep", type=int, default=35)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR / "usb_full_pipeline_demo"))
    parser.add_argument("--gui", action="store_true", help="Open live Tkinter desktop window showing MuJoCo frames & telemetry")
    parser.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Prompt the operator [Y/N] for Stage-3 confirmations instead of ground-truth oracle",
    )
    parser.add_argument("--step-delay-ms", type=int, default=20, help="Per-step playback delay (ms) in GUI training mode")
    parser.add_argument("--eval-delay-ms", type=int, default=55, help="Per-step playback delay (ms) in GUI eval mode")
    parser.add_argument("--render-size", type=int, default=None, help="MuJoCo view size (default 192 with --gui else 128)")
    parser.add_argument(
        "--bootstrap-on-trunc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bootstrap Critic target on time-limit truncation (default False for bounded Q)",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    render_size = int(args.render_size) if args.render_size is not None else (192 if args.gui else 128)
    window = LivePipelineWindow(enabled=args.gui)

    spec = TASK_SPECS["usb_insertion"]
    horizon = int(spec["horizon"])

    hud_state: dict[str, Any] = {
        "stage": "Stage 1: Expert Demos & Qwen3-VL Anchor Calibration",
        "horizon": horizon,
        "step": 0,
        "depth_mm": 0.0,
        "offset_mm": 0.0,
        "true_success": None,
        "vlm_score": None,
        "vlm_threshold": None,
        "vlm_reward": "-",
        "issued_reward": "-",
        "gate_active": False,
        "gate_ess": 0.0,
        "reason": "initializing",
        "sac_updates": 0,
        "max_abs_q": 0.0,
        "replay_fp": 0,
        "eval_str": "0 / 9 (0.0%)",
        "raw_acc": 0.0,
        "raw_fp": 0,
        "cov_acc": 0.0,
        "cov_fp": 0,
        "history": [],
        "prompt_line": None,
    }

    print("[Stage 1] Building MuJoCo PandaUSBInsertion envs & 15 expert demos...", flush=True)
    ew = make_task_env("usb_insertion", render_size=render_size)
    evw = make_task_env("usb_insertion", render_size=render_size)

    def _on_demo_step(frame_rgb: np.ndarray, step_t: int, inf: dict[str, Any], d_idx: int) -> None:
        if not window.enabled or window.closed:
            return
        hud_state.update(
            {
                "stage": f"Stage 1: Generating Expert Demo {d_idx}/15 (Positive Anchors)",
                "step": step_t,
                "depth_mm": float(inf["depth_mm"]),
                "offset_mm": float(np.linalg.norm(inf["offset_mm"])),
                "true_success": int(inf["is_success"]),
                "reason": "expert_demo",
            }
        )
        window.show(frame_rgb, hud_state, delay_ms=min(args.step_delay_ms, 15))

    demos, pos_clips = generate_expert_demos(
        ew, args.seed, horizon, on_step=_on_demo_step if args.gui else None
    )

    print(f"[Stage 1] Loading Qwen3-VL-2B ({args.model_path}) on {args.device}...", flush=True)
    scorer = QwenVisualVideoScorer(
        args.model_path,
        device=args.device,
        instruction=spec["instruction"],
        two_view=True,
    )
    with torch.random.fork_rng(devices=["cuda"] if torch.cuda.is_available() else []):
        pairs = [scorer(clip) for clip in pos_clips]
    anchor_scores = [p[0] for p in pairs]
    anchor_feats = np.stack([p[1] for p in pairs])
    vlm_threshold = float(np.nextafter(min(anchor_scores), -np.inf))
    hud_state["vlm_threshold"] = vlm_threshold
    dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
    np.fill_diagonal(dmat, np.inf)
    radius = float(np.median(dmat.min(axis=1)) / 2.0)
    print(f"[Stage 1] Calibrated vlm_threshold={vlm_threshold:.4f}, radius={radius:.4f}", flush=True)

    engine = CoVeRRealRobotEngine(
        scorer,
        log_dir=log_dir,
        vlm_threshold=vlm_threshold,
        radius=radius,
        audit_probability=0.10,
        alpha=0.05,
        gate_min_audited=4,
        conformal_mode="insample",
        seed=args.seed,
    )
    server = CoVeRHTTPServer(("127.0.0.1", 0), engine)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        client = CoVeRHTTPClient(f"http://127.0.0.1:{server.server_address[1]}", timeout_s=30.0)
        assert client.health()["ok"]
        for idx, clip in enumerate(pos_clips, start=1):
            client.add_anchor(clip, label=1, episode_id=f"demo_anchor_{idx}", source="expert_demo")

        demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
        replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
        for tr in demos:
            demo_buf.add(*tr)
            replay.add(*tr)

        policy, learner = new_sac_learner(
            int(spec["state_dim"]),
            int(spec["action_dim"]),
            args.seed,
            discount=float(spec["discount"]),
            temperature_init=float(spec["temp_init"]),
            target_entropy=spec["target_entropy"],
            bootstrap_on_trunc=bool(args.bootstrap_on_trunc),
        )
        batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(args.seed), batch_size=64)

        total_eps = args.phase1_episodes + args.phase2_episodes
        sched = make_schedule(args.seed, total_eps)
        records: list[EpisodeRecord] = []
        ep_by_id: dict[str, EpisodeRecord] = {}
        eval_points: list[dict[str, Any]] = []

        def _refresh_cum_hud() -> None:
            if not records:
                return
            rs = confusion_stats(records, use_current=False)
            cs = confusion_stats(records, use_current=True)
            hud_state["raw_acc"] = rs["accuracy"]
            hud_state["raw_fp"] = rs["fp"]
            hud_state["cov_acc"] = cs["accuracy"]
            hud_state["cov_fp"] = cs["fp"]
            hud_state["replay_fp"] = sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0)

        def _append_history(rec: EpisodeRecord) -> None:
            if rec.true_success == 1 and rec.current_reward >= 0.5:
                col, tag = (52, 211, 153), "TP"
            elif rec.true_success == 0 and rec.vlm_reward == 1 and rec.current_reward < 0.5:
                col, tag = (96, 165, 250), "FP->REVOKED"
            elif rec.true_success == 0 and rec.current_reward >= 0.5:
                col, tag = (248, 113, 113), "FP"
            elif rec.true_success == 1 and rec.current_reward < 0.5:
                col, tag = (251, 146, 60), "FN"
            else:
                col, tag = (148, 163, 184), "TN"
            line = (
                f"[{tag:<11s}] P{rec.phase} Ep {rec.episode_index:02d} | gt={rec.true_success} "
                f"depth={rec.depth_mm:+5.1f}mm | vlm={rec.vlm_score:+6.3f} (r={rec.vlm_reward}) "
                f"-> CoVeR={rec.current_reward:.0f} ({rec.reason})"
            )
            hud_state["history"].append((line, col))

        ev0 = evaluate_held_out(evw, policy, horizon)
        eval_points.append(
            {
                "episode": 0,
                "solved": ev0["solved"],
                "total": ev0["total"],
                "rate": ev0["rate"],
                "mean_depth_mm": ev0["mean_depth_mm"],
                "replay_fp": 0,
                "max_abs_q": 0.0,
            }
        )
        hud_state["eval_str"] = f"{ev0['solved']} / {ev0['total']} ({ev0['rate']*100:.1f}%)"
        print(f"[Eval ep=00] held-out={ev0['solved']}/{ev0['total']} ({ev0['rate']*100:.1f}%)", flush=True)

        def run_online_episode(ep_idx: int, phase: int) -> EpisodeRecord | None:
            if window.closed:
                return None
            ep_id = f"ep_{ep_idx:05d}"

            def _on_train_step(frame_rgb: np.ndarray, step_t: int, inf: dict[str, Any]) -> None:
                if not window.enabled or window.closed:
                    return
                stage_lbl = (
                    f"Stage 2: Phase 1 Exploration ({ep_idx}/{args.phase1_episodes}) | Raw VLM"
                    if phase == 1
                    else f"Stage 4: Phase 2 CoVeR Active ({ep_idx - args.phase1_episodes}/{args.phase2_episodes})"
                )
                hud_state.update(
                    {
                        "stage": stage_lbl,
                        "step": step_t,
                        "depth_mm": float(inf["depth_mm"]),
                        "offset_mm": float(np.linalg.norm(inf["offset_mm"])),
                        "true_success": int(inf["is_success"]),
                        "vlm_reward": "scoring...",
                        "issued_reward": "pending",
                        "reason": "rolling out...",
                    }
                )
                window.show(frame_rgb, hud_state, delay_ms=args.step_delay_ms)

            raw_steps, info, video = rollout_episode(
                ew,
                sched[ep_idx - 1],
                policy,
                mode="stochastic",
                horizon=horizon,
                capture=True,
                on_step=_on_train_step if args.gui else None,
            )
            assert video is not None
            truth = int(info["is_success"])
            depth_mm = float(info["depth_mm"])
            offset_mm = float(np.linalg.norm(info["offset_mm"]))
            with torch.random.fork_rng(devices=["cuda"] if torch.cuda.is_available() else []):
                resp = client.score_episode(
                    ep_id,
                    ep_idx,
                    video,
                    episode_length=len(raw_steps),
                )
            issued_r = float(resp["issued_reward"])
            ep_trs = record_decoupled_episode(
                raw_steps,
                episode_reward=issued_r,
                horizon=horizon,
                terminate_on_success=False,
            )
            start_slot = replay.position
            for tr in ep_trs:
                replay.add(*tr)
            end_slot = replay.position - 1

            rec = EpisodeRecord(
                episode_index=ep_idx,
                episode_id=ep_id,
                phase=phase,
                seed=int(sched[ep_idx - 1]),
                start_slot=start_slot,
                end_slot=end_slot,
                n_steps=len(raw_steps),
                true_success=truth,
                ever_success=int(info["ever_success"]),
                depth_mm=depth_mm,
                offset_mm=offset_mm,
                vlm_score=float(resp["vlm_score"]),
                vlm_reward=int(resp["vlm_reward"]),
                verifier_reward=int(resp["verifier_reward"]),
                initial_reward=issued_r,
                current_reward=issued_r,
                audit_prob=float(resp["audit_prob"]),
                suggest_audit=bool(resp["suggest_audit"]),
                gate_active=bool(resp["gate_active"]),
                reason=str(resp["reason"]),
                final_frame=video[-1].copy(),
            )
            records.append(rec)
            ep_by_id[ep_id] = rec
            for _ in range(args.updates_per_ep):
                learner.update(batches)
            hud_state["sac_updates"] += int(args.updates_per_ep)
            hud_state["vlm_score"] = rec.vlm_score
            hud_state["vlm_reward"] = rec.vlm_reward
            hud_state["issued_reward"] = f"{rec.current_reward:.0f}"
            hud_state["gate_active"] = rec.gate_active
            hud_state["gate_ess"] = float(resp.get("gate_ess", hud_state["gate_ess"]))
            hud_state["reason"] = rec.reason
            _refresh_cum_hud()
            _append_history(rec)
            if args.gui and not window.closed:
                window.show(rec.final_frame, hud_state, delay_ms=220)
            return rec

        print(f"\n[Stage 2] Phase 1: running {args.phase1_episodes} online exploration episodes...", flush=True)
        for ep in range(1, args.phase1_episodes + 1):
            rec = run_online_episode(ep, phase=1)
            if rec is None or window.closed:
                break
            print(
                f"  P1 ep={ep:02d} | gt={rec.true_success} depth={rec.depth_mm:4.1f}mm "
                f"| vlm={rec.vlm_score:+6.3f} (r={rec.vlm_reward}) | issued={rec.current_reward:.0f} "
                f"| {rec.reason}",
                flush=True,
            )
            if ep % 5 == 0 or ep == args.phase1_episodes:
                def _on_eval_step(frame_rgb: np.ndarray, step_t: int, inf: dict[str, Any], s_id: int) -> None:
                    if not window.enabled or window.closed:
                        return
                    hud_state.update(
                        {
                            "stage": f"Periodic Eval @ Ep {ep} | Unseen Socket {s_id}",
                            "step": step_t,
                            "depth_mm": float(inf["depth_mm"]),
                            "offset_mm": float(np.linalg.norm(inf["offset_mm"])),
                            "true_success": int(inf["is_success"]),
                        }
                    )
                    window.show(frame_rgb, hud_state, delay_ms=min(args.step_delay_ms, 20))

                ev = evaluate_held_out(evw, policy, horizon, on_step=_on_eval_step if args.gui else None)
                rfp = sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0)
                maxq = measure_critic_max_abs_q(learner, replay, [r.end_slot for r in records])
                eval_points.append(
                    {
                        "episode": ep,
                        "solved": ev["solved"],
                        "total": ev["total"],
                        "rate": ev["rate"],
                        "mean_depth_mm": ev["mean_depth_mm"],
                        "replay_fp": rfp,
                        "max_abs_q": maxq,
                    }
                )
                hud_state["eval_str"] = f"{ev['solved']} / {ev['total']} ({ev['rate']*100:.1f}%)"
                hud_state["max_abs_q"] = maxq
                hud_state["replay_fp"] = rfp
                print(
                    f"[Eval ep={ep:02d}] held-out={ev['solved']}/{ev['total']} ({ev['rate']*100:.1f}%) "
                    f"| replay_fp={rfp} | max|Q|={maxq:.3f}",
                    flush=True,
                )

        if not records or window.closed:
            print("[Stopped early by user]", flush=True)
            return

        # Stage 3: Delayed Operator Confirmations & Retroactive Replay Relabeling
        mode_tag = "Interactive Y/N" if args.interactive else "Simulated"
        print(f"\n[Stage 3] {mode_tag} {args.confirm_k} delayed operator confirmations + retroactive relabel...", flush=True)
        rng_sel = np.random.default_rng(args.seed + 777)
        k_sel = min(args.confirm_k, len(records))
        sel_idx = sorted(int(i) for i in rng_sel.choice(len(records), size=k_sel, replace=False))
        rfp_before = sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0)

        for k_no, idx in enumerate(sel_idx, start=1):
            if window.closed:
                break
            rec = records[idx]
            if args.interactive:
                hud_state.update(
                    {
                        "stage": f"Stage 3: Human Confirm ({k_no}/{len(sel_idx)}) | {rec.episode_id}",
                        "step": rec.n_steps,
                        "depth_mm": rec.depth_mm,
                        "offset_mm": rec.offset_mm,
                        "true_success": rec.true_success,
                        "vlm_score": rec.vlm_score,
                        "vlm_reward": rec.vlm_reward,
                        "issued_reward": f"{rec.current_reward:.0f}",
                    }
                )
                ans = window.ask_human(
                    rec.final_frame,
                    hud_state,
                    f"HUMAN AUDIT ({k_no}/{len(sel_idx)}): {rec.episode_id} depth={rec.depth_mm:.1f}mm - Plug FULLY seated?",
                )
                outcome = "success" if ans == 1 else "failure"
            else:
                outcome = "success" if rec.true_success == 1 else "failure"
            client.confirm_episode(
                rec.episode_id,
                outcome,
                event_type="operator_cli",
                observed_episode_index=args.phase1_episodes,
            )

        rel = client.get_relabel_updates(since_version=0)
        n_pre = replay.position
        saved_dones = replay.dones[:n_pre].clone()
        saved_truncs = replay.truncateds[:n_pre].clone()

        revoked_fps = restored_fns = 0
        for ep_id, new_rew in (rel.get("updates") or {}).items():
            rec = ep_by_id[ep_id]
            old_r = float(replay.rewards[rec.end_slot].item())
            new_r = float(new_rew)
            replay.rewards[rec.end_slot] = new_r
            rec.current_reward = new_r
            if old_r >= 0.5 > new_r and rec.true_success == 0:
                revoked_fps += 1
            elif old_r < 0.5 <= new_r and rec.true_success == 1:
                restored_fns += 1

        assert_done_trunc_unchanged(replay, saved_dones, saved_truncs, n_pre)
        rfp_after = sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0)
        st_mid = client.status()
        _refresh_cum_hud()
        hud_state["gate_active"] = bool(st_mid["gate_active"])
        hud_state["gate_ess"] = float(st_mid["gate"].get("ess", 0.0))
        hud_state["history"].append(
            (
                f"[RETRO-RELABEL] Confirmed {k_sel} eps -> revoked {revoked_fps} FPs, replay_fp: {rfp_before} -> {rfp_after}",
                (96, 165, 250),
            )
        )
        print(
            f"[Stage 3] Confirmed {[records[i].episode_id for i in sel_idx]} | "
            f"rel_v={rel['relabel_version']} updated={len(rel['updates'])} | "
            f"revoked_fps={revoked_fps}, restored_fns={restored_fns} | "
            f"replay_fp: {rfp_before} -> {rfp_after} | "
            f"gate_active={st_mid['gate_active']} ess={st_mid['gate'].get('ess', 0.0):.2f} "
            f"q_conf={st_mid['q_conf']:.3f}",
            flush=True,
        )
        if args.gui and not window.closed:
            hud_state["stage"] = f"Stage 3 Complete: Replay FPs Purified {rfp_before} -> {rfp_after} (IPW Gate ACTIVE)"
            window.show(records[-1].final_frame, hud_state, delay_ms=1200)

        # Update Phase-1 endpoint eval summary after purification
        eval_points.append(
            {
                "episode": args.phase1_episodes + 0.1,
                "solved": eval_points[-1]["solved"],
                "total": eval_points[-1]["total"],
                "rate": eval_points[-1]["rate"],
                "mean_depth_mm": eval_points[-1]["mean_depth_mm"],
                "replay_fp": rfp_after,
                "max_abs_q": measure_critic_max_abs_q(learner, replay, [r.end_slot for r in records]),
            }
        )

        # Stage 4: Phase 2 Continued RL Training
        print(f"\n[Stage 4] Phase 2: continuing {args.phase2_episodes} online episodes with CoVeR active...", flush=True)
        for offset in range(1, args.phase2_episodes + 1):
            ep = args.phase1_episodes + offset
            rec = run_online_episode(ep, phase=2)
            if rec is None or window.closed:
                break
            print(
                f"  P2 ep={ep:02d} | gt={rec.true_success} depth={rec.depth_mm:4.1f}mm "
                f"| vlm={rec.vlm_score:+6.3f} (r={rec.vlm_reward}) | issued={rec.current_reward:.0f} "
                f"| {rec.reason}",
                flush=True,
            )
            if ep % 5 == 0 or ep == total_eps:
                def _on_p2_eval_step(frame_rgb: np.ndarray, step_t: int, inf: dict[str, Any], s_id: int) -> None:
                    if not window.enabled or window.closed:
                        return
                    hud_state.update(
                        {
                            "stage": f"Eval @ Ep {ep}/{total_eps} | Unseen Socket {s_id}",
                            "step": step_t,
                            "depth_mm": float(inf["depth_mm"]),
                            "offset_mm": float(np.linalg.norm(inf["offset_mm"])),
                            "true_success": int(inf["is_success"]),
                        }
                    )
                    window.show(frame_rgb, hud_state, delay_ms=min(args.step_delay_ms, 20))

                ev = evaluate_held_out(evw, policy, horizon, on_step=_on_p2_eval_step if args.gui else None)
                rfp = sum(1 for r in records if r.current_reward >= 0.5 and r.true_success == 0)
                maxq = measure_critic_max_abs_q(learner, replay, [r.end_slot for r in records])
                eval_points.append(
                    {
                        "episode": ep,
                        "solved": ev["solved"],
                        "total": ev["total"],
                        "rate": ev["rate"],
                        "mean_depth_mm": ev["mean_depth_mm"],
                        "replay_fp": rfp,
                        "max_abs_q": maxq,
                    }
                )
                hud_state["eval_str"] = f"{ev['solved']} / {ev['total']} ({ev['rate']*100:.1f}%)"
                hud_state["max_abs_q"] = maxq
                hud_state["replay_fp"] = rfp
                print(
                    f"[Eval ep={ep:02d}] held-out={ev['solved']}/{ev['total']} ({ev['rate']*100:.1f}%) "
                    f"| replay_fp={rfp} | max|Q|={maxq:.3f}",
                    flush=True,
                )

        if window.closed:
            print("[Stopped early by user]", flush=True)
            return

        def _on_final_eval_step(frame_rgb: np.ndarray, step_t: int, inf: dict[str, Any], s_id: int) -> None:
            if not window.enabled or window.closed:
                return
            hud_state.update(
                {
                    "stage": f"Stage 5: Final Unseen Socket Playback (Socket {s_id})",
                    "step": step_t,
                    "depth_mm": float(inf["depth_mm"]),
                    "offset_mm": float(np.linalg.norm(inf["offset_mm"])),
                    "true_success": int(inf["is_success"]),
                    "reason": "deterministic final policy",
                }
            )
            window.show(frame_rgb, hud_state, delay_ms=args.eval_delay_ms)

        final_ev = evaluate_held_out(evw, policy, horizon, on_step=_on_final_eval_step if args.gui else None)
        decoupling_audit = summarize_replay_decoupling(
            replay, [r.end_slot for r in records], [r.true_success for r in records]
        )
        ep_rows = load_records(log_dir / "episodes.jsonl")
        ev_rows = load_records(log_dir / "events.jsonl")
        log_audit_res = audit_operator_logs(ep_rows, ev_rows, horizon_episodes=10)

        raw_stats = confusion_stats(records, use_current=False)
        cover_stats = confusion_stats(records, use_current=True)
        final_status = client.status()

        # Render plots, gallery & GIF
        curves_path = out_dir / "pipeline_curves.png"
        make_curves_figure(
            curves_path,
            eval_points,
            records,
            vlm_threshold,
            args.phase1_episodes,
            raw_stats,
            cover_stats,
        )

        # Build 6 representative gallery tiles
        p1_fps = [r for r in records if r.phase == 1 and r.true_success == 0 and r.vlm_reward == 1 and r.current_reward < 0.5]
        p1_tns = [r for r in records if r.phase == 1 and r.true_success == 0 and r.vlm_reward == 0]
        p2_tps = [r for r in records if r.phase == 2 and r.true_success == 1 and r.current_reward >= 0.5]
        p2_revs = [r for r in records if r.phase == 2 and r.true_success == 0 and r.vlm_reward == 1 and r.current_reward < 0.5]

        tiles: list[dict[str, Any]] = [
            {
                "frame": pos_clips[0][-1],
                "title": "Demo Positive Anchor",
                "caption": f"Expert Demo | vlm={anchor_scores[0]:+.2f} | Label=1",
                "color": "#059669",
            }
        ]
        if p1_fps:
            r = p1_fps[0]
            tiles.append(
                {
                    "frame": r.final_frame,
                    "title": f"P1 Ep {r.episode_index}: VLM FP -> Revoked",
                    "caption": f"GT=0 (depth={r.depth_mm:.1f}mm off={r.offset_mm:.2f}mm) | vlm={r.vlm_score:+.2f} -> CoVeR=0",
                    "color": "#2563eb",
                }
            )
        if p1_tns:
            r = p1_tns[0]
            tiles.append(
                {
                    "frame": r.final_frame,
                    "title": f"P1 Ep {r.episode_index}: True Negative",
                    "caption": f"GT=0 (depth={r.depth_mm:.1f}mm off={r.offset_mm:.2f}mm) | vlm={r.vlm_score:+.2f} | CoVeR=0",
                    "color": "#475569",
                }
            )
        if p2_revs:
            r = p2_revs[0]
            tiles.append(
                {
                    "frame": r.final_frame,
                    "title": f"P2 Ep {r.episode_index}: Live FP Blocked",
                    "caption": f"GT=0 (depth={r.depth_mm:.1f}mm) | vlm={r.vlm_score:+.2f} -> CoVeR=0 ({r.reason.split('|')[-1]})",
                    "color": "#2563eb",
                }
            )
        if p2_tps:
            r = p2_tps[-1]
            tiles.append(
                {
                    "frame": r.final_frame,
                    "title": f"P2 Ep {r.episode_index}: CoVeR True Success",
                    "caption": f"GT=1 (depth={r.depth_mm:.1f}mm) | vlm={r.vlm_score:+.2f} -> CoVeR=1",
                    "color": "#10b981",
                }
            )
        for ev_item in final_ev["details"]:
            if len(tiles) >= 6:
                break
            tiles.append(
                {
                    "frame": ev_item["final_frame"],
                    "title": f"Final Eval Socket {ev_item['seed']}",
                    "caption": f"GT={ev_item['success']} depth={ev_item['depth_mm']:.1f}mm off={ev_item['offset_mm']:.2f}mm",
                    "color": "#10b981" if ev_item["success"] else "#dc2626",
                }
            )
        while len(tiles) < 6:
            tiles.append(tiles[-1])
        gallery_path = out_dir / "episode_visual_cases.png"
        make_gallery_figure(gallery_path, tiles[:6])

        gif_path = out_dir / "final_eval_rollout.gif"
        record_eval_gif(gif_path, evw, policy, horizon, EVAL_SEEDS[:3])

        summary = {
            "config": {
                "task": "usb_insertion",
                "seed": args.seed,
                "phase1_episodes": args.phase1_episodes,
                "phase2_episodes": args.phase2_episodes,
                "confirm_k": args.confirm_k,
                "updates_per_ep": args.updates_per_ep,
                "vlm_threshold": vlm_threshold,
                "radius": radius,
            },
            "elapsed_s": float(time.perf_counter() - t0),
            "anchor_scores": [float(s) for s in anchor_scores],
            "relabel_stage3": {
                "confirmed_episodes": [records[i].episode_id for i in sel_idx],
                "relabel_version": int(rel["relabel_version"]),
                "n_updated": len(rel["updates"]),
                "revoked_fps": revoked_fps,
                "restored_fns": restored_fns,
                "replay_fp_before": rfp_before,
                "replay_fp_after": rfp_after,
                "gate_active": bool(st_mid["gate_active"]),
                "gate_ess": float(st_mid["gate"].get("ess", 0.0)),
                "q_conf": float(st_mid["q_conf"]),
            },
            "raw_vlm_confusion": raw_stats,
            "cover_confusion": cover_stats,
            "eval_trajectory": eval_points,
            "final_held_out_eval": {
                "solved": final_ev["solved"],
                "total": final_ev["total"],
                "rate": final_ev["rate"],
                "mean_depth_mm": final_ev["mean_depth_mm"],
                "per_socket": [
                    {k: v for k, v in d.items() if k != "final_frame"} for d in final_ev["details"]
                ],
            },
            "decoupling_audit": decoupling_audit,
            "log_audit": log_audit_res,
            "final_server_status": {k: v for k, v in final_status.items() if k != "recent_episodes"},
            "episodes": [
                {
                    "episode_index": r.episode_index,
                    "episode_id": r.episode_id,
                    "phase": r.phase,
                    "seed": r.seed,
                    "true_success": r.true_success,
                    "depth_mm": r.depth_mm,
                    "offset_mm": r.offset_mm,
                    "vlm_score": r.vlm_score,
                    "vlm_reward": r.vlm_reward,
                    "verifier_reward": r.verifier_reward,
                    "initial_reward": r.initial_reward,
                    "current_reward": r.current_reward,
                    "reason": r.reason,
                }
                for r in records
            ],
        }
        summary_path = out_dir / "full_pipeline_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== Full Pipeline Complete ===", flush=True)
        print(
            f"Final Held-Out: {final_ev['solved']}/{final_ev['total']} ({final_ev['rate']*100:.1f}%) "
            f"| mean_depth={final_ev['mean_depth_mm']:.2f} mm",
            flush=True,
        )
        print(f"Raw VLM   : {raw_stats}", flush=True)
        print(f"CoVeR     : {cover_stats}", flush=True)
        print(f"Artifacts : {out_dir}", flush=True)
    finally:
        window.close()
        ew.close()
        evw.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
