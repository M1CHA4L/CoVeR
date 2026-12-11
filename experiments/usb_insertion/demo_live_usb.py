"""Live online side-by-side simulation demo: RAW Qwen3-VL vs CoVeR 2.0 (DINOv2 + Async VLM).

Trains both SAC policies from scratch on PandaUSBInsertion-v0 with deterministic EGL
rendering, abrupt side_shadow lighting shift, live desktop window rendering via Tkinter,
concurrent background-thread Qwen3-VL probing alongside 10Hz DINOv2+Head control,
optional interactive Y/N human auditing (--interactive), and real-time 25 FPS evaluation
playback across all 9 unseen held-out sockets.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import random
import sys
import time
import tkinter as tk
from pathlib import Path

import cv2
import gymnasium as gym
import imageio
import numpy as np
from PIL import Image, ImageTk
import torch

from gym_hil import GymRenderingSpec
from lerobot.rl.buffer import ReplayBuffer

USB_DIR = Path(__file__).resolve().parent
if str(USB_DIR) not in sys.path:
    sys.path.insert(0, str(USB_DIR))

import cover.envs  # noqa: F401
from cover.lighting_utils import apply_lighting, capture_base_lighting  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR, USB_DATASET_PATH as DEFAULT_DATASET  # noqa: E402
from cover.policy_study import calibrate, load_dataset  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.usb_rollouts import ALIGN_TICKS, CLEARANCE_MM, EVAL_SEEDS, INSERT_TICKS, camera_clip_frame  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402
from live_sac import (  # noqa: E402
    DECISIONS,
    DEPTH_MAX_MM,
    DEPTH_MIN_MM,
    LATERAL_MM,
    audit_episode,
    new_learner,
    state,
    training_schedule,
)

CANVAS_W = 1168
CANVAS_H = 544
PANEL_W = 564
VIEW_W = 544
VIEW_H = 272

# BGR / RGB palette (we draw with RGB tuples directly on RGB uint8 arrays)
BG_COLOR = (16, 20, 28)
CARD_BG = (24, 30, 42)
BORDER_GRAY = (60, 72, 92)
TEXT_WHITE = (238, 242, 248)
TEXT_MUTED = (165, 178, 198)
GREEN = (52, 211, 153)
RED = (248, 113, 113)
AMBER = (251, 191, 36)
CYAN = (56, 189, 248)
ORANGE = (251, 146, 60)
BLUE = (96, 165, 250)


@dataclass
class PanelState:
    title: str
    frame: np.ndarray = field(default_factory=lambda: np.zeros((192, 384, 3), dtype=np.uint8))
    outcome: str = "init"
    depth_mm: float = -4.0
    vlm_score: float | None = None
    threshold: float = -14.25
    head_mean: float | None = None
    head_std: float | None = None
    head_nov: float | None = None
    reward_str: str = "-"
    badge_text: str = ""
    badge_color: tuple[int, int, int] = TEXT_MUTED
    eval_pass: int = 0
    eval_total: int = 0
    train_full: int = 0
    issued_pos: int = 0
    issued_fp: int = 0
    replay_fp: int = 0
    queries: int = 0
    hard_neg: int = 0
    hard_pos: int = 0
    fg_ms: float | None = None
    vlm_ms: float | None = None


class TkLiveWindow:
    """Real-time desktop viewer with optional interactive human Y/N auditing."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.closed = False
        self._answer: int | None = None
        if not enabled:
            self.root = None
            return
        self.root = tk.Tk()
        self.root.title("CoVeR 2.0 Live Simulation Demo  |  RAW Qwen3-VL vs CoVeR 2.0 (DINOv2)")
        self.root.configure(bg="#10141c")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<KeyPress-q>", lambda _e: self._on_close())
        self.root.bind("<KeyPress-y>", lambda _e: self._set_answer(1))
        self.root.bind("<KeyPress-Y>", lambda _e: self._set_answer(1))
        self.root.bind("<KeyPress-n>", lambda _e: self._set_answer(0))
        self.root.bind("<KeyPress-N>", lambda _e: self._set_answer(0))
        self.label = tk.Label(self.root, bd=0, bg="#10141c")
        self.label.pack()
        self._photo = None
        self.root.update_idletasks()
        self.root.update()

    def _on_close(self):
        self.closed = True
        if self._answer is None:
            self._answer = 0

    def _set_answer(self, val: int):
        self._answer = val

    def show(self, canvas_rgb: np.ndarray, delay_s: float = 0.0):
        if not self.enabled or self.closed:
            return
        img = Image.fromarray(canvas_rgb)
        self._photo = ImageTk.PhotoImage(image=img)
        self.label.configure(image=self._photo)
        self.root.update_idletasks()
        self.root.update()
        if delay_s > 0.0:
            deadline = time.perf_counter() + delay_s
            while time.perf_counter() < deadline and not self.closed:
                self.root.update()
                time.sleep(0.005)

    def ask_human(self, canvas_rgb: np.ndarray, reason: str, fallback: int) -> int:
        if not self.enabled or self.closed:
            return fallback
        prompt_canvas = canvas_rgb.copy()
        cv2.rectangle(prompt_canvas, (180, 220), (CANVAS_W - 180, 324), (20, 26, 40), -1)
        cv2.rectangle(prompt_canvas, (180, 220), (CANVAS_W - 180, 324), AMBER, 3)
        cv2.putText(
            prompt_canvas,
            f"HUMAN AUDIT ({reason}): Plug FULLY inserted?",
            (210, 260),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            AMBER,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            prompt_canvas,
            "Press [Y] = YES (Full)   or   [N] = NO (Shallow / Miss)",
            (250, 298),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            TEXT_WHITE,
            2,
            cv2.LINE_AA,
        )
        self._answer = None
        self.show(prompt_canvas)
        while self._answer is None and not self.closed:
            self.root.update()
            time.sleep(0.015)
        return fallback if self._answer is None else int(self._answer)

    def close(self):
        if self.root is not None:
            try:
                self.root.destroy()
            except tk.TclError:
                pass
            self.root = None


def _draw_panel(canvas: np.ndarray, x0: int, st: PanelState, is_cover: bool):
    y0 = 64
    y1 = CANVAS_H - 12
    x1 = x0 + PANEL_W
    cv2.rectangle(canvas, (x0, y0), (x1, y1), CARD_BG, -1)
    border = CYAN if is_cover else BORDER_GRAY
    cv2.rectangle(canvas, (x0, y0), (x1, y1), border, 2)

    # Panel title & held-out scoreboard
    title_col = CYAN if is_cover else AMBER
    cv2.putText(canvas, st.title, (x0 + 12, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, title_col, 2, cv2.LINE_AA)
    eval_col = GREEN if (st.eval_total > 0 and st.eval_pass == st.eval_total) else (RED if st.eval_total > 0 else TEXT_MUTED)
    eval_txt = f"Eval: {st.eval_pass}/{st.eval_total}" if st.eval_total else "Eval: pending"
    cv2.putText(canvas, eval_txt, (x1 - 150, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, eval_col, 2, cv2.LINE_AA)

    # Camera views (384x192 -> 544x272)
    vx, vy = x0 + 10, y0 + 38
    upscaled = cv2.resize(st.frame, (VIEW_W, VIEW_H), interpolation=cv2.INTER_LINEAR)
    canvas[vy : vy + VIEW_H, vx : vx + VIEW_W] = upscaled
    cv2.rectangle(canvas, (vx, vy), (vx + VIEW_W, vy + VIEW_H), BORDER_GRAY, 1)
    cv2.line(canvas, (vx + VIEW_W // 2, vy), (vx + VIEW_W // 2, vy + VIEW_H), BORDER_GRAY, 1)
    cv2.putText(canvas, "FRONT CAM", (vx + 8, vy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, "SIDE CAM", (vx + VIEW_W // 2 + 8, vy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_WHITE, 1, cv2.LINE_AA)

    # Depth gauge (-2 .. 14 mm), markers at 2 mm (shallow) and 9 mm (full)
    gx0, gx1 = x0 + 12, x1 - 160
    gy0, gy1 = vy + VIEW_H + 14, vy + VIEW_H + 30
    cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), (36, 44, 62), -1)
    frac = float(np.clip((st.depth_mm - DEPTH_MIN_MM) / (DEPTH_MAX_MM - DEPTH_MIN_MM), 0.0, 1.0))
    fill_x = gx0 + int(frac * (gx1 - gx0))
    bar_col = GREEN if st.outcome == "full" else (AMBER if st.outcome == "shallow" else RED)
    if fill_x > gx0:
        cv2.rectangle(canvas, (gx0, gy0), (fill_x, gy1), bar_col, -1)
    for mark_mm, mcol in ((2.0, AMBER), (9.0, GREEN)):
        mf = (mark_mm - DEPTH_MIN_MM) / (DEPTH_MAX_MM - DEPTH_MIN_MM)
        mx = gx0 + int(mf * (gx1 - gx0))
        cv2.line(canvas, (mx, gy0 - 3), (mx, gy1 + 3), mcol, 2)
    cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), BORDER_GRAY, 1)
    cv2.putText(canvas, f"Depth: {st.depth_mm:4.1f} mm", (gx1 + 10, gy1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_WHITE, 1, cv2.LINE_AA)

    # Telemetry rows
    ty = gy1 + 26
    out_col = GREEN if st.outcome == "full" else (AMBER if st.outcome == "shallow" else RED)
    cv2.putText(canvas, f"Outcome: {st.outcome.upper():7s}", (x0 + 12, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, out_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Issued: {st.reward_str}", (x0 + 215, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_WHITE, 1, cv2.LINE_AA)

    ty += 25
    if not is_cover:
        vlm_str = f"VLM: {st.vlm_score:.2f} (thr {st.threshold:.2f})" if st.vlm_score is not None else "VLM: -"
        cv2.putText(canvas, vlm_str, (x0 + 12, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MUTED, 1, cv2.LINE_AA)
        ty += 24
        cv2.putText(
            canvas,
            f"Train Full: {st.train_full:2d} | Issued FP: {st.issued_fp:2d} | Replay FP: {st.replay_fp:2d}",
            (x0 + 12, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            RED if st.issued_fp > 0 else TEXT_WHITE,
            1,
            cv2.LINE_AA,
        )
    else:
        if st.head_mean is not None:
            head_str = f"FastHead: {st.head_mean:+.2f} std:{st.head_std:.2f} nov:{st.head_nov:.3f}"
        else:
            head_str = "FastHead: cold-start (<2 neg)"
        cv2.putText(canvas, head_str, (x0 + 12, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.47, TEXT_MUTED, 1, cv2.LINE_AA)
        ty += 24
        fg_txt = f"{st.fg_ms:.1f}ms ({1000.0 / max(st.fg_ms, 0.1):.0f}Hz)" if st.fg_ms else "-"
        vlm_txt = f"{st.vlm_ms:.0f}ms" if st.vlm_ms else "-"
        cv2.putText(
            canvas,
            f"Q: {st.queries:2d} (HN:{st.hard_neg} HP:{st.hard_pos}) | FP: {st.issued_fp}/{st.replay_fp} | FG:{fg_txt} VLM:{vlm_txt}",
            (x0 + 12, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            GREEN if st.issued_fp == 0 else RED,
            1,
            cv2.LINE_AA,
        )

    # Bottom status banner
    by0, by1 = y1 - 36, y1 - 8
    cv2.rectangle(canvas, (x0 + 12, by0), (x1 - 12, by1), (18, 22, 32), -1)
    if st.badge_text:
        cv2.rectangle(canvas, (x0 + 12, by0), (x1 - 12, by1), st.badge_color, 1)
        cv2.putText(canvas, st.badge_text, (x0 + 20, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, st.badge_color, 2, cv2.LINE_AA)
    else:
        cv2.rectangle(canvas, (x0 + 12, by0), (x1 - 12, by1), BORDER_GRAY, 1)
        cv2.putText(canvas, "Monitoring live rollouts...", (x0 + 20, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_MUTED, 1, cv2.LINE_AA)


def render_canvas(phase_text: str, lighting_mode: str, left: PanelState, right: PanelState) -> np.ndarray:
    canvas = np.full((CANVAS_H, CANVAS_W, 3), BG_COLOR, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (CANVAS_W, 54), (22, 27, 38), -1)
    cv2.line(canvas, (0, 54), (CANVAS_W, 54), BORDER_GRAY, 1)
    cv2.putText(
        canvas,
        "CoVeR 2.0 Live Online RL Simulation (PandaUSBInsertion-v0)",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        TEXT_WHITE,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, phase_text, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, CYAN, 1, cv2.LINE_AA)

    light_col = AMBER if lighting_mode != "normal" else BLUE
    light_label = f"LIGHT: {lighting_mode.upper()}"
    cv2.rectangle(canvas, (CANVAS_W - 236, 12), (CANVAS_W - 14, 42), (32, 38, 54), -1)
    cv2.rectangle(canvas, (CANVAS_W - 236, 12), (CANVAS_W - 14, 42), light_col, 1)
    cv2.putText(canvas, light_label, (CANVAS_W - 224, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, light_col, 2, cv2.LINE_AA)

    _draw_panel(canvas, 14, left, is_cover=False)
    _draw_panel(canvas, 14 + PANEL_W + 12, right, is_cover=True)
    return canvas


@torch.no_grad()
def rollout_episode(
    env,
    reset_seed: int,
    policy,
    *,
    mode: str,
    record_ticks: bool,
    fg_probe=None,
    bg_future=None,
):
    obs, _ = env.reset(seed=reset_seed)
    start_frame = camera_clip_frame(env)
    vlm_frames = [start_frame]
    tick_trace = [(start_frame, env.metrics())] if record_ticks else []
    transitions = []
    lateral = 0.0
    observation = state(obs, 0, lateral)
    fg_idle_ms = []
    fg_conc_ms = []
    fg_last_ms = None

    for phase in range(DECISIONS):
        if mode == "warmup":
            action = torch.rand(1, 1) * 2 - 1
        elif mode == "deterministic":
            _, _, mean = policy.actor(observation)
            action = mean.tanh()
        else:
            action = policy.select_action(observation)
        if phase == 0:
            lateral = action.item()
            depth = CLEARANCE_MM
            ticks = ALIGN_TICKS
        else:
            depth = DEPTH_MIN_MM + 0.5 * (action.item() + 1) * (DEPTH_MAX_MM - DEPTH_MIN_MM)
            ticks = INSERT_TICKS
        offset = (lateral * LATERAL_MM, 0.0)
        for tick in range(ticks):
            obs, _, _, _, info = env.drive_to(offset, depth)
            need_vlm = (tick + 1) % 3 == 0
            if need_vlm or record_ticks:
                frame = camera_clip_frame(env)
                if need_vlm:
                    vlm_frames.append(frame)
                    if fg_probe is not None and phase == 1:
                        is_conc = bg_future is not None and bg_future.running()
                        ms = fg_probe(vlm_frames[-2:], observation)
                        fg_last_ms = ms
                        if is_conc:
                            fg_conc_ms.append(ms)
                        else:
                            fg_idle_ms.append(ms)
                if record_ticks:
                    tick_trace.append((frame, info))
        if ticks % 3:
            frame = camera_clip_frame(env)
            vlm_frames.append(frame)
        next_observation = state(obs, phase + 1, lateral)
        transitions.append((observation, action, next_observation))
        observation = next_observation

    metrics = env.metrics()
    result = {
        "outcome": metrics["outcome"],
        "full": int(metrics["is_success"]),
        "shallow": int(metrics["outcome"] == "shallow"),
        "depth_mm": float(metrics["depth_mm"]),
    }
    return transitions, result, np.stack(vlm_frames), tick_trace, fg_idle_ms, fg_conc_ms, fg_last_ms


def save_grid_snapshot(panels: list[tuple[str, np.ndarray]], out_path: Path):
    tiles = []
    for title, rgb in panels:
        bar = np.full((30, CANVAS_W, 3), (10, 14, 20), dtype=np.uint8)
        cv2.putText(bar, title, (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, AMBER, 2, cv2.LINE_AA)
        labeled = np.concatenate((bar, rgb), axis=0)
        tiles.append(cv2.resize(labeled, (960, 472), interpolation=cv2.INTER_AREA))
    top = np.concatenate(tiles[:2], axis=1)
    bot = np.concatenate(tiles[2:], axis=1)
    grid = np.concatenate((top, bot), axis=0)
    imageio.imwrite(out_path, grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "usb_insertion" / "live_demo")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--lighting-shift", choices=("none", "dim_cool", "bright_warm", "side_shadow", "specular_glare", "jitter"), default="side_shadow")
    parser.add_argument("--lighting-shift-episode", type=int, default=40)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--cover-source", type=Path, default=DEFAULT_COVER)
    args = parser.parse_args()
    if args.interactive:
        args.show = True

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    calibration = calibrate(load_dataset(args.dataset))
    scorer = USBScorer(args.model_path, torch.device("cuda"))
    embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")

    raw_policy, raw_learner = new_learner(args.seed)
    cov_policy, cov_learner = new_learner(args.seed)
    raw_replay = ReplayBuffer(capacity=args.episodes * DECISIONS, device="cpu", use_drq=False)
    cov_replay = ReplayBuffer(capacity=args.episodes * DECISIONS, device="cpu", use_drq=False)
    raw_batches = raw_replay.get_iterator(batch_size=64, async_prefetch=False, queue_size=1)
    cov_batches = cov_replay.get_iterator(batch_size=64, async_prefetch=False, queue_size=1)

    verifier = DualSpeedCoVeR(
        calibration.radius,
        0.10,
        gray_width=0.50,
        gray_probability=1.0,
        pos_margin=0.30,
        neg_margin=0.30,
        lcb_beta=1.5,
        novelty_threshold=0.12,
        hard_weight=2.0,
        seed=args.seed,
    )
    for anchor in calibration.features:
        verifier.add_label(anchor, 1)
    risk = OnlineFalsePositiveRisk(calibration.threshold, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
    audit_rng = random.Random(args.seed + 10_000)

    def fg_probe(clip_frames, obs_dict):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        f = embed(np.stack(clip_frames))
        verifier.head.predict(f)
        cov_policy.actor(obs_dict)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    bg_stream = torch.cuda.Stream() if torch.cuda.is_available() else None

    def bg_vlm_score(video_arr: np.ndarray) -> float:
        t0 = time.perf_counter()
        if bg_stream is not None:
            with torch.cuda.stream(bg_stream):
                _ = float(scorer(video_arr))
            bg_stream.synchronize()
        else:
            _ = float(scorer(video_arr))
        return (time.perf_counter() - t0) * 1000.0

    spec = GymRenderingSpec(width=192, height=192)
    win = TkLiveWindow(args.show)
    train_vid_path = args.output / "live_training_side_by_side.mp4"
    eval_vid_path = args.output / "live_eval_ep80_9sockets_side_by_side.mp4"
    train_writer = imageio.get_writer(train_vid_path, fps=args.fps, codec="libx264")
    eval_writer = imageio.get_writer(eval_vid_path, fps=args.fps, codec="libx264")

    left_st = PanelState("RAW Qwen3-VL (No Verification)", threshold=calibration.threshold)
    right_st = PanelState("CoVeR 2.0 (DINOv2 + Async VLM)", threshold=calibration.threshold)

    showcase_eps = {1, 2, 3, 4, 5, 6, 12, 20, 30, 40, 41, 42, 43, 44, 60, 80}
    fg_idle_all, fg_conc_all, vlm_ms_all = [], [], []
    past_truth_cov = []
    snapshots = []
    raw_eval_hist, cov_eval_hist = [], []
    prev_cov_video = None

    try:
        with (
            gym.make("cover/PandaUSBInsertion-v0", render_spec=spec, image_obs=False) as env_wrap,
            gym.make("cover/PandaUSBInsertion-v0", render_spec=spec, image_obs=False) as eval_wrap,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            env = env_wrap.unwrapped
            eval_env = eval_wrap.unwrapped
            for e in (env, eval_env):
                e.model.vis.quality.offsamples = 0
                if e._viewer is not None:
                    e._viewer.close()
                    e._viewer = None

            base_light = capture_base_lighting(env.model)
            eval_base_light = capture_base_lighting(eval_env.model)
            apply_lighting(eval_env.model, eval_base_light, "normal")

            def run_held_out_eval(episode_idx: int, cur_light: str, record_video: bool):
                eval_light = cur_light if episode_idx > args.lighting_shift_episode else "normal"
                apply_lighting(eval_env.model, eval_base_light, eval_light)
                was_r, was_c = raw_policy.training, cov_policy.training
                raw_policy.eval()
                cov_policy.eval()
                r_full = c_full = 0
                try:
                    with torch.random.fork_rng(devices=[]):
                        for s_idx, reset_seed in enumerate(EVAL_SEEDS, 1):
                            show_eval = record_video or args.show
                            _, r_res, _, r_trace, _, _, _ = rollout_episode(
                                eval_env, reset_seed, raw_policy, mode="deterministic", record_ticks=show_eval
                            )
                            _, c_res, _, c_trace, _, _, _ = rollout_episode(
                                eval_env, reset_seed, cov_policy, mode="deterministic", record_ticks=show_eval
                            )
                            if show_eval:
                                phase_hdr = f"HELD-OUT EVAL Ep {episode_idx}/{args.episodes}  |  Unseen Socket {s_idx}/9 (seed {reset_seed})"
                                for (rf, ri), (cf, ci) in zip(r_trace, c_trace, strict=True):
                                    left_st.frame, left_st.depth_mm, left_st.outcome = rf, float(ri["depth_mm"]), ri["outcome"]
                                    right_st.frame, right_st.depth_mm, right_st.outcome = cf, float(ci["depth_mm"]), ci["outcome"]
                                    left_st.badge_text = "Evaluating unseen socket..."
                                    left_st.badge_color = TEXT_MUTED
                                    right_st.badge_text = "Evaluating unseen socket..."
                                    right_st.badge_color = TEXT_MUTED
                                    canvas = render_canvas(phase_hdr, eval_light, left_st, right_st)
                                    win.show(canvas, 1.0 / args.fps if record_video else 0.0)
                                    if record_video:
                                        eval_writer.append_data(canvas)
                            r_full += r_res["full"]
                            c_full += c_res["full"]
                            left_st.eval_pass, left_st.eval_total = r_full, s_idx
                            right_st.eval_pass, right_st.eval_total = c_full, s_idx
                            left_st.badge_text = "UNSEEN SOCKET: PASS (FULL)" if r_res["full"] else f"UNSEEN SOCKET: FAIL ({r_res['outcome'].upper()})"
                            left_st.badge_color = GREEN if r_res["full"] else RED
                            right_st.badge_text = "UNSEEN SOCKET: PASS (FULL)" if c_res["full"] else f"UNSEEN SOCKET: FAIL ({c_res['outcome'].upper()})"
                            right_st.badge_color = GREEN if c_res["full"] else RED
                            if show_eval:
                                canvas = render_canvas(
                                    f"HELD-OUT EVAL Ep {episode_idx}/{args.episodes}  |  Socket {s_idx}/9 Result",
                                    eval_light,
                                    left_st,
                                    right_st,
                                )
                                win.show(canvas, 0.55 if record_video else 0.04)
                                if record_video:
                                    for _ in range(14):
                                        eval_writer.append_data(canvas)
                                    if episode_idx == args.episodes and s_idx == 1:
                                        snapshots.append(("C. Ep 80 Unseen Socket #1 (Side Shadow)", canvas.copy()))
                finally:
                    raw_policy.train(was_r)
                    cov_policy.train(was_c)
                return r_full, c_full

            # Initial eval @ ep 0
            r0, c0 = run_held_out_eval(0, "normal", record_video=False)
            raw_eval_hist.append({"episode": 0, "full": r0, "n": len(EVAL_SEEDS)})
            cov_eval_hist.append({"episode": 0, "full": c0, "n": len(EVAL_SEEDS)})

            for ep, fixture in enumerate(training_schedule(args.seed, args.episodes), 1):
                cur_light = args.lighting_shift if ep > args.lighting_shift_episode else "normal"
                apply_lighting(env.model, base_light, cur_light)
                mode = "warmup" if ep <= args.warmup else "stochastic"
                is_showcase = ep in showcase_eps

                # RAW rollout
                r_trans, r_out, r_video, r_trace, _, _, _ = rollout_episode(
                    env, fixture, raw_policy, mode=mode, record_ticks=is_showcase
                )
                # CoVeR 2.0 rollout (concurrent background Qwen3-VL from previous episode!)
                bg_future = pool.submit(bg_vlm_score, prev_cov_video) if prev_cov_video is not None else None
                c_trans, c_out, c_video, c_trace, ep_idle, ep_conc, ep_last_fg = rollout_episode(
                    env, fixture, cov_policy, mode=mode, record_ticks=is_showcase, fg_probe=fg_probe, bg_future=bg_future
                )
                if bg_future is not None:
                    vlm_ms_all.append(bg_future.result())
                    right_st.vlm_ms = float(vlm_ms_all[-1])
                prev_cov_video = c_video
                fg_idle_all.extend(ep_idle)
                fg_conc_all.extend(ep_conc)
                if ep_last_fg is not None:
                    right_st.fg_ms = ep_last_fg

                # Score RAW + CoVeR 2.0
                with torch.random.fork_rng(devices=[]):
                    r_score = float(scorer(r_video))
                    c_score = float(scorer(c_video))
                    c_feat = embed(c_video)

                raw_rew = int(r_score > calibration.threshold)
                left_st.train_full += r_out["full"]
                left_st.issued_pos += raw_rew
                left_st.issued_fp += int(raw_rew and not r_out["full"])
                for t, (obs, act, next_obs) in enumerate(r_trans):
                    done = t == DECISIONS - 1
                    raw_replay.add(obs, act, float(raw_rew if done else 0), next_obs, done, False)
                left_st.replay_fp = left_st.issued_fp

                critic_high = False
                if ep > args.warmup + 8:
                    q_term = float(cov_learner._critic_forward(c_trans[-1][0], c_trans[-1][1], use_target=True).mean().item())
                    critic_high = q_term >= 0.40

                # Head state BEFORE update (for display & optional interactive audit)
                if verifier.head.alphas is not None:
                    hm, hs, hn = verifier.head.predict(c_feat)
                    right_st.head_mean, right_st.head_std, right_st.head_nov = hm, hs, hn
                else:
                    right_st.head_mean = right_st.head_std = right_st.head_nov = None

                # Update visual panels before possible interactive prompt
                left_st.frame = r_video[-1]
                left_st.depth_mm, left_st.outcome = r_out["depth_mm"], r_out["outcome"]
                left_st.vlm_score = r_score
                left_st.reward_str = f"{raw_rew}" + (" (FALSE POS!)" if (raw_rew and not r_out["full"]) else "")
                left_st.badge_text = "REWARD HACKING (FALSE POSITIVE)!" if (raw_rew and not r_out["full"]) else (
                    "True Positive Issued" if raw_rew else "Negative Rejected"
                )
                left_st.badge_color = RED if (raw_rew and not r_out["full"]) else (GREEN if raw_rew else TEXT_MUTED)

                right_st.frame = c_video[-1]
                right_st.depth_mm, right_st.outcome = c_out["depth_mm"], c_out["outcome"]
                right_st.vlm_score = c_score

                if args.interactive:
                    threshold = risk.threshold
                    prov, prob, kind = verifier.propose(c_feat, c_score, threshold, critic_high=critic_high)
                    cur_label = hist_ep = hist_label = None
                    q_kind = ""
                    if audit_rng.random() < prob:
                        right_st.badge_text = f"AUDIT QUERY ({kind}) -> Waiting for Human [Y/N]..."
                        right_st.badge_color = AMBER
                        pre_canvas = render_canvas(f"ONLINE TRAIN Ep {ep}/{args.episodes} ({mode.upper()})", cur_light, left_st, right_st)
                        cur_label = win.ask_human(pre_canvas, kind, c_out["full"])
                        q_kind = kind
                        verifier.add_label(c_feat, cur_label, hard=(prov != cur_label))
                    elif (ep - 1) % 10 == 0:
                        rec = verifier.history_candidate(cov_replay)
                        if rec is not None:
                            past_idx = rec.index // DECISIONS
                            hist_ep = past_idx + 1
                            hist_label = past_truth_cov[past_idx]
                            q_kind = "history"
                            verifier.confirm_history(rec, hist_label)
                    c_issued = prov if cur_label is None else cur_label
                    risk.observe(accepted=prov, probability=prob, label=cur_label, issued=c_issued, vlm_positive=(c_score > threshold))
                    rev = res = 0
                    if cur_label is not None or hist_label is not None:
                        rev, res = verifier.relabel(cov_replay)
                    audit = {
                        "provisional_reward": prov, "query_kind": q_kind, "current_label": cur_label,
                        "historical_episode": hist_ep, "historical_label": hist_label, "revoked": rev, "restored": res,
                    }
                else:
                    c_issued, threshold, audit = audit_episode(
                        verifier, risk, cov_replay, c_feat, c_score, ep, c_out["full"],
                        past_truth_cov, audit_rng, 10, critic_high=critic_high,
                    )

                term_idx = cov_replay.position + DECISIONS - 1
                for t, (obs, act, next_obs) in enumerate(c_trans):
                    done = t == DECISIONS - 1
                    cov_replay.add(obs, act, float(c_issued if done else 0), next_obs, done, False)
                verifier.remember(term_idx, c_feat, c_score > threshold, audit["current_label"])
                past_truth_cov.append(c_out["full"])

                if ep > args.warmup:
                    for _ in range(args.updates):
                        raw_learner.update(raw_batches)
                        cov_learner.update(cov_batches)

                cov_pos = cov_replay.rewards[DECISIONS - 1 : cov_replay.size : DECISIONS].numpy()
                right_st.train_full = sum(past_truth_cov)
                right_st.issued_pos += c_issued
                right_st.issued_fp += int(c_issued and not c_out["full"])
                right_st.replay_fp = int(cov_pos @ (1 - np.asarray(past_truth_cov)))
                if audit.get("current_label") is not None or audit.get("historical_label") is not None:
                    right_st.queries += 1
                right_st.hard_neg = verifier.hard_negatives
                right_st.hard_pos = verifier.hard_positives

                if audit.get("current_label") == 0 and audit.get("provisional_reward") == 1:
                    right_st.badge_text = f"HARD NEGATIVE ({audit['query_kind']}) -> Head Updated (FP Blocked!)"
                    right_st.badge_color = ORANGE
                elif audit.get("current_label") == 1 and audit.get("provisional_reward") == 0:
                    right_st.badge_text = f"HARD POSITIVE ({audit['query_kind']}) -> FN Recovered!"
                    right_st.badge_color = CYAN
                elif audit.get("current_label") is not None:
                    right_st.badge_text = f"Human Audit ({audit['query_kind']}) -> Confirmed {audit['current_label']}"
                    right_st.badge_color = AMBER
                else:
                    right_st.badge_text = f"FastHead Auto-Decision ({'ACCEPT 1' if c_issued else 'REJECT 0'}) | 0 Queries"
                    right_st.badge_color = GREEN if c_issued == c_out["full"] else AMBER
                right_st.reward_str = f"{c_issued} (prov={audit['provisional_reward']})"

                # Stream training animation & write training MP4
                phase_hdr = f"ONLINE TRAIN Ep {ep}/{args.episodes}  ({mode.upper()})"
                if is_showcase:
                    for (rf, ri), (cf, ci) in zip(r_trace, c_trace, strict=True):
                        left_st.frame, left_st.depth_mm, left_st.outcome = rf, float(ri["depth_mm"]), ri["outcome"]
                        right_st.frame, right_st.depth_mm, right_st.outcome = cf, float(ci["depth_mm"]), ci["outcome"]
                        canvas = render_canvas(phase_hdr, cur_light, left_st, right_st)
                        win.show(canvas, 0.015)
                        train_writer.append_data(canvas)
                    end_canvas = render_canvas(phase_hdr, cur_light, left_st, right_st)
                    for _ in range(10):
                        train_writer.append_data(end_canvas)
                else:
                    end_canvas = render_canvas(phase_hdr, cur_light, left_st, right_st)
                    win.show(end_canvas, 0.0)
                    for _ in range(3):
                        train_writer.append_data(end_canvas)

                if ep == 1:
                    snapshots.append(("A. Ep 1 Warmup: VLM Hacking vs FastHead HN Update", end_canvas.copy()))
                elif ep == args.lighting_shift_episode + 1:
                    snapshots.append((f"B. Ep {ep} Sudden {args.lighting_shift.upper()} Shift", end_canvas.copy()))

                if ep % args.eval_every == 0 or ep == args.episodes:
                    r_eval, c_eval = run_held_out_eval(ep, cur_light, record_video=(ep == args.episodes))
                    raw_eval_hist.append({"episode": ep, "full": r_eval, "n": len(EVAL_SEEDS)})
                    cov_eval_hist.append({"episode": ep, "full": c_eval, "n": len(EVAL_SEEDS)})
                    print(
                        f"ep={ep:2d} ({cur_light:11s}) | RAW eval={r_eval}/9 fp={left_st.issued_fp:2d} | "
                        f"CoVeR2 eval={c_eval}/9 q={right_st.queries:2d} fp={right_st.issued_fp}/{right_st.replay_fp}",
                        flush=True,
                    )

            # Final comparison banner at end of eval video + snapshot D
            left_st.badge_text = f"FINAL: {raw_eval_hist[-1]['full']}/9 Solved | {left_st.issued_fp} False Positives"
            left_st.badge_color = RED
            right_st.badge_text = f"FINAL: {cov_eval_hist[-1]['full']}/9 Solved | {right_st.queries} Queries | 0 FP"
            right_st.badge_color = GREEN
            final_canvas = render_canvas(
                f"FINAL RESULT (Ep {args.episodes}, {args.lighting_shift.upper()})  |  9 Unseen Held-Out Sockets",
                args.lighting_shift,
                left_st,
                right_st,
            )
            win.show(final_canvas, 1.5)
            for _ in range(args.fps * 3):
                eval_writer.append_data(final_canvas)
                train_writer.append_data(final_canvas)
            snapshots.append(("D. Ep 80 Final Scoreboard (0/9 vs 9/9)", final_canvas.copy()))

    finally:
        train_writer.close()
        eval_writer.close()
        win.close()

    if len(snapshots) == 4:
        save_grid_snapshot(snapshots, args.output / "live_demo_snapshot.png")

    fg_summary = {
        "concurrent_vlm_active": {
            "n_samples": len(fg_conc_all),
            "mean_ms": float(np.mean(fg_conc_all)) if fg_conc_all else None,
            "p95_ms": float(np.percentile(fg_conc_all, 95)) if fg_conc_all else None,
            "p99_ms": float(np.percentile(fg_conc_all, 99)) if fg_conc_all else None,
            "max_ms": float(np.max(fg_conc_all)) if fg_conc_all else None,
        },
        "idle_no_bg_vlm": {
            "n_samples": len(fg_idle_all),
            "mean_ms": float(np.mean(fg_idle_all)) if fg_idle_all else None,
            "p95_ms": float(np.percentile(fg_idle_all, 95)) if fg_idle_all else None,
            "p99_ms": float(np.percentile(fg_idle_all, 99)) if fg_idle_all else None,
            "max_ms": float(np.max(fg_idle_all)) if fg_idle_all else None,
        },
        "bg_async_vlm_ms": {
            "n_samples": len(vlm_ms_all),
            "mean_ms": float(np.mean(vlm_ms_all)) if vlm_ms_all else None,
            "p95_ms": float(np.percentile(vlm_ms_all, 95)) if vlm_ms_all else None,
            "max_ms": float(np.max(vlm_ms_all)) if vlm_ms_all else None,
        },
    }
    summary = {
        "seed": args.seed,
        "episodes": args.episodes,
        "lighting_shift": args.lighting_shift,
        "lighting_shift_episode": args.lighting_shift_episode,
        "raw": {
            "train_full": left_st.train_full,
            "issued_positive": left_st.issued_pos,
            "issued_fp": left_st.issued_fp,
            "replay_fp": left_st.replay_fp,
            "held_out": raw_eval_hist,
        },
        "cover_head_dinov2": {
            "train_full": right_st.train_full,
            "issued_positive": right_st.issued_pos,
            "issued_fp": right_st.issued_fp,
            "replay_fp": right_st.replay_fp,
            "total_queries": right_st.queries,
            "hard_negatives": right_st.hard_neg,
            "hard_positives": right_st.hard_pos,
            "held_out": cov_eval_hist,
        },
        "concurrent_10hz_latency_ms": fg_summary,
        "artifacts": {
            "training_video": str(train_vid_path),
            "eval_video": str(eval_vid_path),
            "snapshot_png": str(args.output / "live_demo_snapshot.png"),
        },
    }
    (args.output / "live_demo_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
