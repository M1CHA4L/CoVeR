"""Controlled 6-group (A-F) dual-camera visual SAC history-correction & credibility ablation.

All 6 arms share identical dual-camera ResNet10 RLPD SAC architecture, zero BC
(bc_steps=0, critic_steps=0, ONLINE_PROFILES['rlpd']), demo_count=10 (demo_pct=50),
scripted intervention schedule v.assisted(ep), and TASK_SPECS[task]['updates']:
  - A_oracle          : Oracle ground-truth terminal rewards on ep 1..100 (RL upper bound)
  - B_sara_future     : SARA Risk (localized head + error_risk_gated), future-only (0 replay edits)
  - C_sara_oracle_hist: SARA Risk online rewards + Oracle historical replay correction
  - D_sara_relabel    : SARA Risk + localized-head automatic historical relabeling
  - E_sara_priority   : D + backward-Bellman prioritized replay of relabeled trajectories
  - F_sara_td_weight  : D + SARA Risk reward-credibility TD weighting
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import numpy as np
import torch

from cover import bidirectional_audit as ba
from cover import pixel_sac as px
from cover.bidirectional_audit import BidirectionalAuditController, OnlineEpisodeRecord
from cover.envs import TASK_SPECS, make_task_env
from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from cover.paths import MODEL_PATH
from cover.usb_rollouts import EVAL_SEEDS
from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core
from experiments.visual_audit import run_bidirectional_online as rb
from experiments.visual_audit import run_visual_cover_benchmark as bench
from experiments.visual_audit import validate_hil_visual as v

ARMS: tuple[str, ...] = (
    "A_oracle",
    "B_sara_future",
    "C_sara_oracle_hist",
    "D_sara_relabel",
    "E_sara_priority",
    "F_sara_td_weight",
)
OUT_DEFAULT = Path("results/sara_history_sac_ablation")
UNLEARN_PASSES = 3
MAX_PRIORITY_PER_BATCH = 8
TD_WEIGHT_MIN = 0.25


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _runner_source_sha() -> str:
    h = hashlib.sha256()
    h.update(rb._source_id().encode("utf-8"))
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


@dataclass
class ComputeTimer:
    """Wall-clock timing breakdown separated cleanly from evaluation overhead."""

    env_rollout_s: float = 0.0
    vlm_score_s: float = 0.0
    head_audit_relabel_s: float = 0.0
    priority_queue_s: float = 0.0
    td_weight_s: float = 0.0
    sac_update_s: float = 0.0
    eval_s: float = 0.0

    def clone(self, *, extra_vlm_s: float = 0.0, extra_head_s: float = 0.0) -> "ComputeTimer":
        return ComputeTimer(
            env_rollout_s=float(self.env_rollout_s),
            vlm_score_s=float(self.vlm_score_s + extra_vlm_s),
            head_audit_relabel_s=float(self.head_audit_relabel_s + extra_head_s),
            priority_queue_s=float(self.priority_queue_s),
            td_weight_s=float(self.td_weight_s),
            sac_update_s=float(self.sac_update_s),
            eval_s=float(self.eval_s),
        )

    def to_dict(self, episodes: int) -> dict[str, float]:
        ep_n = max(1, int(episodes))
        train_total = (
            self.env_rollout_s
            + self.vlm_score_s
            + self.head_audit_relabel_s
            + self.priority_queue_s
            + self.td_weight_s
            + self.sac_update_s
        )
        method_overhead = (
            self.vlm_score_s
            + self.head_audit_relabel_s
            + self.priority_queue_s
            + self.td_weight_s
        )
        return {
            "env_rollout_s": float(self.env_rollout_s),
            "vlm_score_s": float(self.vlm_score_s),
            "head_audit_relabel_s": float(self.head_audit_relabel_s),
            "priority_queue_s": float(self.priority_queue_s),
            "td_weight_s": float(self.td_weight_s),
            "sac_update_s": float(self.sac_update_s),
            "eval_s": float(self.eval_s),
            "train_total_s": float(train_total),
            "method_overhead_s": float(method_overhead),
            "vlm_score_ms_per_ep": float(1000.0 * self.vlm_score_s / ep_n),
            "head_audit_relabel_ms_per_ep": float(1000.0 * self.head_audit_relabel_s / ep_n),
            "priority_queue_ms_per_ep": float(1000.0 * self.priority_queue_s / ep_n),
            "td_weight_ms_per_ep": float(1000.0 * self.td_weight_s / ep_n),
            "train_total_ms_per_ep": float(1000.0 * train_total / ep_n),
        }


class ReplayErrorExposure:
    """Read-only transition-level exposure tracker covering both demo/assisted and online pools."""

    def __init__(self, n_demo: int, horizon: int, capacity: int) -> None:
        self.n_demo = int(n_demo)
        self.horizon = int(horizon)
        self.capacity = int(capacity)
        self.truth_arr = np.full(self.capacity, -1, dtype=np.int64)
        self.total_draws = 0
        self.online_ep_draws = 0
        self.hist_fp_terminal_samples = 0
        self.hist_fp_traj_samples = 0
        self.hist_fn_terminal_samples = 0
        self.hist_fn_traj_samples = 0
        self.all_fp_terminal_samples = 0
        self.all_fp_traj_samples = 0
        self.all_fn_terminal_samples = 0
        self.all_fn_traj_samples = 0
        self.priority_injected_samples = 0
        self.td_weight_sum = 0.0
        self.td_weight_count = 0
        self.td_weight_fp_sum = 0.0
        self.td_weight_fp_count = 0
        self.td_weight_tp_sum = 0.0
        self.td_weight_tp_count = 0
        self.td_weight_fn_sum = 0.0
        self.td_weight_fn_count = 0
        self.td_weight_tn_sum = 0.0
        self.td_weight_tn_count = 0

    def set_truth(self, buf_ep: int, truth: int) -> None:
        idx = int(buf_ep)
        if not 0 <= idx < self.capacity:
            raise IndexError(f"buf_ep out of range: {idx}")
        self.truth_arr[idx] = int(truth)

    def clone(self) -> "ReplayErrorExposure":
        out = ReplayErrorExposure(self.n_demo, self.horizon, self.capacity)
        out.truth_arr = self.truth_arr.copy()
        for attr in (
            "total_draws",
            "online_ep_draws",
            "hist_fp_terminal_samples",
            "hist_fp_traj_samples",
            "hist_fn_terminal_samples",
            "hist_fn_traj_samples",
            "all_fp_terminal_samples",
            "all_fp_traj_samples",
            "all_fn_terminal_samples",
            "all_fn_traj_samples",
            "priority_injected_samples",
            "td_weight_sum",
            "td_weight_count",
            "td_weight_fp_sum",
            "td_weight_fp_count",
            "td_weight_tp_sum",
            "td_weight_tp_count",
            "td_weight_fn_sum",
            "td_weight_fn_count",
            "td_weight_tn_sum",
            "td_weight_tn_count",
        ):
            setattr(out, attr, getattr(self, attr))
        return out

    def observe_batch(
        self,
        raw_ids: np.ndarray,
        buf: px.PixelReplayBuffer,
        current_ep: int,
        td_weights_np: np.ndarray,
        n_prio: int = 0,
    ) -> None:
        ids = np.asarray(raw_ids, dtype=np.int64)
        w = np.asarray(td_weights_np, dtype=np.float64)
        self.total_draws += int(ids.size)
        self.priority_injected_samples += int(n_prio)
        ep_ids = ids // self.horizon
        is_term = (ids % self.horizon) == (self.horizon - 1)
        mask_on = ep_ids >= self.n_demo
        if not np.any(mask_on):
            return

        on_eps = ep_ids[mask_on]
        on_term = is_term[mask_on]
        on_w = w[mask_on]
        y_true = self.truth_arr[on_eps]
        if np.any(y_true < 0):
            raise RuntimeError("Missing ground truth registration for sampled online episode")

        term_idx = on_eps * self.horizon + (self.horizon - 1)
        r_now = buf.rewards[term_idx].numpy() >= 0.5
        ep_collect = (on_eps - self.n_demo) + 1
        is_hist = ep_collect < int(current_ep)

        is_fp = r_now & (y_true == 0)
        is_fn = (~r_now) & (y_true == 1)
        is_tp = r_now & (y_true == 1)
        is_tn = (~r_now) & (y_true == 0)

        self.online_ep_draws += int(on_eps.size)
        self.all_fp_traj_samples += int(np.sum(is_fp))
        self.all_fp_terminal_samples += int(np.sum(is_fp & on_term))
        self.all_fn_traj_samples += int(np.sum(is_fn))
        self.all_fn_terminal_samples += int(np.sum(is_fn & on_term))
        self.hist_fp_traj_samples += int(np.sum(is_fp & is_hist))
        self.hist_fp_terminal_samples += int(np.sum(is_fp & is_hist & on_term))
        self.hist_fn_traj_samples += int(np.sum(is_fn & is_hist))
        self.hist_fn_terminal_samples += int(np.sum(is_fn & is_hist & on_term))

        self.td_weight_sum += float(np.sum(on_w))
        self.td_weight_count += int(on_w.size)
        if np.any(is_fp):
            self.td_weight_fp_sum += float(np.sum(on_w[is_fp]))
            self.td_weight_fp_count += int(np.sum(is_fp))
        if np.any(is_tp):
            self.td_weight_tp_sum += float(np.sum(on_w[is_tp]))
            self.td_weight_tp_count += int(np.sum(is_tp))
        if np.any(is_fn):
            self.td_weight_fn_sum += float(np.sum(on_w[is_fn]))
            self.td_weight_fn_count += int(np.sum(is_fn))
        if np.any(is_tn):
            self.td_weight_tn_sum += float(np.sum(on_w[is_tn]))
            self.td_weight_tn_count += int(np.sum(is_tn))

    @staticmethod
    def _mean(s: float, c: int) -> float | None:
        return None if c <= 0 else float(s / c)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_draws": int(self.total_draws),
            "online_ep_draws": int(self.online_ep_draws),
            "hist_fp_terminal_samples": int(self.hist_fp_terminal_samples),
            "hist_fp_traj_samples": int(self.hist_fp_traj_samples),
            "hist_fn_terminal_samples": int(self.hist_fn_terminal_samples),
            "hist_fn_traj_samples": int(self.hist_fn_traj_samples),
            "hist_wrong_terminal_samples": int(self.hist_fp_terminal_samples + self.hist_fn_terminal_samples),
            "hist_wrong_traj_samples": int(self.hist_fp_traj_samples + self.hist_fn_traj_samples),
            "all_fp_terminal_samples": int(self.all_fp_terminal_samples),
            "all_fp_traj_samples": int(self.all_fp_traj_samples),
            "all_fn_terminal_samples": int(self.all_fn_terminal_samples),
            "all_fn_traj_samples": int(self.all_fn_traj_samples),
            "all_wrong_terminal_samples": int(self.all_fp_terminal_samples + self.all_fn_terminal_samples),
            "all_wrong_traj_samples": int(self.all_fp_traj_samples + self.all_fn_traj_samples),
            "priority_injected_samples": int(self.priority_injected_samples),
            "td_weight_online_mean": self._mean(self.td_weight_sum, self.td_weight_count),
            "td_weight_fp_mean": self._mean(self.td_weight_fp_sum, self.td_weight_fp_count),
            "td_weight_tp_mean": self._mean(self.td_weight_tp_sum, self.td_weight_tp_count),
            "td_weight_fn_mean": self._mean(self.td_weight_fn_sum, self.td_weight_fn_count),
            "td_weight_tn_mean": self._mean(self.td_weight_tn_sum, self.td_weight_tn_count),
        }

    def diff_from(self, base: "ReplayErrorExposure") -> dict[str, Any]:
        d_total = self.total_draws - base.total_draws
        d_on = self.online_ep_draws - base.online_ep_draws
        d_h_fp_t = self.hist_fp_terminal_samples - base.hist_fp_terminal_samples
        d_h_fp = self.hist_fp_traj_samples - base.hist_fp_traj_samples
        d_h_fn_t = self.hist_fn_terminal_samples - base.hist_fn_terminal_samples
        d_h_fn = self.hist_fn_traj_samples - base.hist_fn_traj_samples
        d_a_fp_t = self.all_fp_terminal_samples - base.all_fp_terminal_samples
        d_a_fp = self.all_fp_traj_samples - base.all_fp_traj_samples
        d_a_fn_t = self.all_fn_terminal_samples - base.all_fn_terminal_samples
        d_a_fn = self.all_fn_traj_samples - base.all_fn_traj_samples
        d_prio = self.priority_injected_samples - base.priority_injected_samples
        return {
            "total_draws": int(d_total),
            "online_ep_draws": int(d_on),
            "hist_fp_terminal_samples": int(d_h_fp_t),
            "hist_fp_traj_samples": int(d_h_fp),
            "hist_fn_terminal_samples": int(d_h_fn_t),
            "hist_fn_traj_samples": int(d_h_fn),
            "hist_wrong_terminal_samples": int(d_h_fp_t + d_h_fn_t),
            "hist_wrong_traj_samples": int(d_h_fp + d_h_fn),
            "all_fp_terminal_samples": int(d_a_fp_t),
            "all_fp_traj_samples": int(d_a_fp),
            "all_fn_terminal_samples": int(d_a_fn_t),
            "all_fn_traj_samples": int(d_a_fn),
            "all_wrong_terminal_samples": int(d_a_fp_t + d_a_fn_t),
            "all_wrong_traj_samples": int(d_a_fp + d_a_fn),
            "priority_injected_samples": int(d_prio),
            "td_weight_online_mean": self._mean(
                self.td_weight_sum - base.td_weight_sum, self.td_weight_count - base.td_weight_count
            ),
            "td_weight_fp_mean": self._mean(
                self.td_weight_fp_sum - base.td_weight_fp_sum, self.td_weight_fp_count - base.td_weight_fp_count
            ),
            "td_weight_tp_mean": self._mean(
                self.td_weight_tp_sum - base.td_weight_tp_sum, self.td_weight_tp_count - base.td_weight_tp_count
            ),
            "td_weight_fn_mean": self._mean(
                self.td_weight_fn_sum - base.td_weight_fn_sum, self.td_weight_fn_count - base.td_weight_fn_count
            ),
            "td_weight_tn_mean": self._mean(
                self.td_weight_tn_sum - base.td_weight_tn_sum, self.td_weight_tn_count - base.td_weight_tn_count
            ),
        }


class PrioritizedRelabelQueue:
    """Backward-Bellman prioritized replay queue for newly relabeled online episodes."""

    def __init__(self) -> None:
        self.queue: deque[np.ndarray] = deque()
        self.total_enqueued: int = 0
        self.events_enqueued: int = 0

    def __len__(self) -> int:
        return len(self.queue)

    def enqueue_changed_episodes(
        self,
        changed_buf_eps: Sequence[int],
        *,
        n_demo: int,
        horizon: int,
        unlearn_passes: int = UNLEARN_PASSES,
        max_per_batch: int = MAX_PRIORITY_PER_BATCH,
    ) -> int:
        valid = sorted({int(b) for b in changed_buf_eps if int(b) >= int(n_demo)})
        if not valid or unlearn_passes <= 0 or max_per_batch <= 0:
            return 0
        queued = 0
        for _ in range(int(unlearn_passes)):
            ordered: list[int] = []
            for depth in range(int(horizon)):
                t = int(horizon) - 1 - depth
                for b in valid:
                    ordered.append((b - int(n_demo)) * int(horizon) + t)
            arr = np.asarray(ordered, dtype=np.int64)
            for j in range(0, arr.size, int(max_per_batch)):
                chunk = arr[j : j + int(max_per_batch)]
                self.queue.append(chunk)
                queued += int(chunk.size)
        self.total_enqueued += queued
        self.events_enqueued += 1
        return queued

    def pop_chunk(self, max_valid_idx: int) -> np.ndarray | None:
        while self.queue:
            chunk = self.queue.popleft()
            valid = chunk[(chunk >= 0) & (chunk < int(max_valid_idx))]
            if valid.size > 0:
                return valid
        return None


def compute_episode_credibility_weights(
    buf_size: int,
    n_demo: int,
    buf: px.PixelReplayBuffer,
    records: Sequence[OnlineEpisodeRecord],
    ver: DualSpeedCoVeR,
    cutoff: float,
    *,
    w_min: float = TD_WEIGHT_MIN,
) -> np.ndarray:
    """Compute per-episode reward credibility TD weights in [w_min, 1.0]."""
    weights = np.ones(int(buf_size), dtype=np.float32)
    weights[: int(n_demo)] = 1.0
    if ver.head.alphas is None:
        return weights
    for rec in records:
        if rec.confirmed is not None:
            weights[rec.buf_idx] = 1.0
            continue
        r_curr = int(round(float(buf.rewards[buf.terminal_index(rec.buf_idx)].item())))
        prior = vlm_prior_from_score(rec.score, cutoff, scale=ver.prior_scale)
        p1 = ba.calibrated_pos_prob(ver, rec.feat, prior=prior)
        if r_curr == 1:
            err_risk = 1.0 - p1
        elif rec.raw == 1 and r_curr == 0:
            err_risk = p1
        else:
            err_risk = 0.25 * max(0.0, p1 - 0.5)
        weights[rec.buf_idx] = float(np.clip(1.0 - err_risk, float(w_min), 1.0))
    return weights


def make_sara_pixel_batches(
    de: v.Pool,
    on: v.Pool,
    buf: px.PixelReplayBuffer,
    rng: np.random.Generator,
    device: torch.device,
    *,
    current_ep: int,
    batch_size: int = 64,
    demo_pct: int = 50,
    use_drq: bool = True,
    aug_pad: int = 4,
    priority_queue: PrioritizedRelabelQueue | None = None,
    ep_td_weights: np.ndarray | None = None,
    exposure: ReplayErrorExposure | None = None,
    timer: ComputeTimer | None = None,
) -> Iterator[dict[str, Any]]:
    """50/50 RLPD pixel batch generator with optional prioritized relabel injection & TD weights."""
    residual = 50
    pad = int(aug_pad) if use_drq else 0
    horizon = int(buf.horizon)

    while True:
        use_demos = de.size > 0 and demo_pct > 0
        if use_demos and demo_pct >= 100:
            n_demo, n_online = batch_size, 0
        elif use_demos:
            n_demo, residual = divmod(residual + batch_size * demo_pct, 100)
            n_online = batch_size - n_demo
        else:
            n_demo, n_online = 0, batch_size

        parts: list[dict[str, Any]] = []
        raw_id_parts: list[np.ndarray] = []
        n_prio = 0

        if n_demo > 0:
            di = rng.integers(0, de.num_transitions, size=n_demo)
            parts.append(de.fetch(di))
            raw_id_parts.append(de.ids[di])
        if n_online > 0:
            oi = rng.integers(0, on.num_transitions, size=n_online)
            if priority_queue is not None and len(priority_queue) > 0:
                tp0 = time.perf_counter()
                chunk = priority_queue.pop_chunk(on.num_transitions)
                if chunk is not None:
                    k = min(int(chunk.size), int(n_online))
                    oi[:k] = chunk[:k]
                    n_prio = k
                if timer is not None:
                    timer.priority_queue_s += time.perf_counter() - tp0
            parts.append(on.fetch(oi))
            raw_id_parts.append(on.ids[oi])

        raw_ids = raw_id_parts[0] if len(raw_id_parts) == 1 else np.concatenate(raw_id_parts, axis=0)
        if ep_td_weights is not None:
            tw0 = time.perf_counter()
            td_w_np = ep_td_weights[raw_ids // horizon]
            if timer is not None:
                timer.td_weight_s += time.perf_counter() - tw0
        else:
            td_w_np = np.ones(batch_size, dtype=np.float32)

        if exposure is not None:
            exposure.observe_batch(raw_ids, buf, current_ep, td_w_np, n_prio=n_prio)

        if len(parts) == 1:
            merged = parts[0]
        else:
            merged = {
                "state": {k: torch.cat([p["state"][k] for p in parts], dim=0) for k in parts[0]["state"]},
                "next_state": {k: torch.cat([p["next_state"][k] for p in parts], dim=0) for k in parts[0]["next_state"]},
                "action": torch.cat([p["action"] for p in parts], dim=0),
                "reward": torch.cat([p["reward"] for p in parts], dim=0),
                "done": torch.cat([p["done"] for p in parts], dim=0),
                "truncated": torch.cat([p["truncated"] for p in parts], dim=0),
            }

        demo_mask = torch.arange(batch_size, device=device) < n_demo
        yield {
            "state": px.normalize_pixel_obs(merged["state"], device, aug_pad=pad),
            "next_state": px.normalize_pixel_obs(merged["next_state"], device, aug_pad=pad),
            "action": merged["action"].to(device),
            "reward": merged["reward"].to(device),
            "done": merged["done"].to(device),
            "truncated": merged["truncated"].to(device),
            "demo_mask": demo_mask,
            "td_weight": torch.as_tensor(td_w_np, device=device, dtype=torch.float32),
            "fresh_target_mask": torch.zeros(batch_size, device=device, dtype=torch.float32),
        }


def compute_curve_auc(curve: Sequence[dict[str, Any]], total_episodes: int) -> float:
    """Normalized trapezoidal AUC in [0, 1] over ep = 0..total_episodes."""
    if not curve or total_episodes <= 0:
        return 0.0
    pts = sorted(((int(c["ep"]), float(c["rate"])) for c in curve), key=lambda x: x[0])
    if len(pts) == 1:
        return float(pts[0][1])
    area = 0.0
    for (e0, r0), (e1, r1) in zip(pts[:-1], pts[1:], strict=True):
        if e1 > e0:
            area += 0.5 * (r0 + r1) * float(e1 - e0)
    span = float(pts[-1][0] - pts[0][0])
    if span <= 0.0:
        return float(pts[-1][1])
    return float(area / span)


def compute_steps_to_threshold(
    curve: Sequence[dict[str, Any]],
    horizon: int,
    total_episodes: int,
    threshold: float,
    *,
    consecutive: int = 1,
) -> dict[str, Any]:
    """Compute interaction steps to first hit (or sustained hit) of target success threshold."""
    pts = sorted(((int(c["ep"]), float(c["rate"])) for c in curve), key=lambda x: x[0])
    budget_steps = int(total_episodes) * int(horizon)
    streak = 0
    first_ep: int | None = None
    for ep, rate in pts:
        if ep <= 0:
            continue
        if rate + 1e-12 >= float(threshold):
            streak += 1
            if streak >= int(consecutive):
                first_ep = int(ep)
                break
        else:
            streak = 0
    reached = first_ep is not None
    steps_raw = None if first_ep is None else int(first_ep) * int(horizon)
    steps_censored = int(budget_steps if steps_raw is None else steps_raw)
    return {
        "threshold": float(threshold),
        "consecutive": int(consecutive),
        "reached": bool(reached),
        "first_hit_ep": first_ep,
        "steps_raw": steps_raw,
        "steps_censored": steps_censored,
        "budget_steps": budget_steps,
    }


def _fit_localized_head(
    radius: float,
    seed: int,
    anchor_feats: np.ndarray,
    anchor_scores: Sequence[float],
    cutoff: float,
    prefix_history: Sequence[dict[str, Any]],
    positions: Sequence[int],
) -> DualSpeedCoVeR:
    ver = DualSpeedCoVeR.make_localized(radius, 0.10, seed=seed, hard_weight=2.0)
    ap = float(len(positions) / max(1, len(prefix_history)))
    for fv, sc in zip(anchor_feats, anchor_scores, strict=True):
        pr = vlm_prior_from_score(float(sc), cutoff, scale=ver.prior_scale)
        ver.add_label(fv, 1, vlm_prior=pr, vlm_positive=(float(sc) > cutoff), is_anchor=True, audit_prob=1.0)
    for pos in positions:
        pm = prefix_history[pos]
        pr = vlm_prior_from_score(float(pm["score"]), cutoff, scale=ver.prior_scale)
        ver.add_label(
            pm["feat"],
            int(pm["truth"]),
            hard=(int(pm["raw_rew"]) != int(pm["truth"])),
            vlm_prior=pr,
            vlm_positive=(int(pm["raw_rew"]) > 0),
            is_anchor=False,
            audit_prob=ap,
        )
    return ver


def _train_and_eval_step(
    trial: rb.OnlineTrial,
    ev,
    arm_name: str,
    ep: int,
    *,
    episodes: int,
    exposure: ReplayErrorExposure,
    timer: ComputeTimer,
    priority_queue: PrioritizedRelabelQueue | None = None,
    ep_td_weights: np.ndarray | None = None,
    scorer_fn=None,
    ver: DualSpeedCoVeR | None = None,
    cutoff: float | None = None,
    batch_size: int = 64,
    demo_pct: int = 50,
) -> dict[str, Any] | None:
    """Run one episode's SAC updates (with instrumentation) + periodic/final evaluations."""
    de, on = v.pools(trial.buf, trial.n_demo, trial.interventions)
    batches = make_sara_pixel_batches(
        de,
        on,
        trial.buf,
        trial.rng,
        trial.device,
        current_ep=ep,
        batch_size=batch_size,
        demo_pct=demo_pct,
        priority_queue=priority_queue,
        ep_td_weights=ep_td_weights,
        exposure=exposure,
        timer=timer,
    )
    _sync_device(trial.device)
    t_sac0 = time.perf_counter()
    t_pq0 = timer.priority_queue_s
    t_td0 = timer.td_weight_s
    px.train_pixel_updates(
        trial.agent,
        batches,
        trial.updates,
        critic_only=(ep <= 2),
        tuning=v.TUNING,
    )
    _sync_device(trial.device)
    elapsed_sac = time.perf_counter() - t_sac0
    # Subtract pure CPU priority/td bookkeeping time already timed inside generator
    inner_extra = (timer.priority_queue_s - t_pq0) + (timer.td_weight_s - t_td0)
    timer.sac_update_s += max(0.0, elapsed_sac - inner_extra)

    probe_res: dict[str, Any] | None = None
    with torch.random.fork_rng(devices=trial.devices):
        if ep % 5 == 0 or ep == episodes:
            te0 = time.perf_counter()
            result, _ = rb._eval_and_score(trial.task, ev, trial.agent, trial.device, trial.eval_seeds)
            timer.eval_s += time.perf_counter() - te0
            trial.curve.append(dict(ep=ep, **result))
            print(
                f"[{trial.task} s={trial.seed}] {arm_name:18s} ep={ep:3d} eval={result['terminal']}/{result['n']} "
                f"train(assist/auto)="
                f"{[sum(r['truth'] for r in trial.log if bool(r['interventions']) == a) for a in (True, False)]}",
                flush=True,
            )
        if ep in (25, 50, episodes):
            te0 = time.perf_counter()
            result, _ = rb._eval_and_score(trial.task, ev, trial.agent, trial.device, trial.final_seeds)
            timer.eval_s += time.perf_counter() - te0
            trial.held[str(ep)] = result
            print(
                f"[{trial.task} s={trial.seed}] {arm_name:18s} ep={ep:3d} held={result['terminal']}/{result['n']} "
                f"(held3={result['held3']})",
                flush=True,
            )
        if ep == episodes:
            te0 = time.perf_counter()
            p_res, p_probe = rb._eval_and_score(
                trial.task,
                ev,
                trial.agent,
                trial.device,
                trial.probe_seeds,
                scorer_fn=scorer_fn,
                ver=ver,
                cutoff=cutoff,
            )
            timer.eval_s += time.perf_counter() - te0
            probe_res = {
                "terminal": int(p_res["terminal"]),
                "held3": int(p_res["held3"]),
                "ever": int(p_res["ever"]),
                "n": int(p_res["n"]),
                "rate": float(p_res["rate"]),
                "ver_metrics": None if p_probe is None else p_probe["ver_metrics"],
                "raw_metrics": None if p_probe is None else p_probe["raw_metrics"],
            }
            print(
                f"[{trial.task} s={trial.seed}] {arm_name:18s} ep={ep:3d} probe={p_res['terminal']}/{p_res['n']}",
                flush=True,
            )
    return probe_res


def _pack_arm_result(
    arm: str,
    trial: rb.OnlineTrial,
    *,
    episodes: int,
    prefix: int,
    probe_final: dict[str, Any],
    exposure: ReplayErrorExposure,
    exposure_prefix_base: ReplayErrorExposure | None,
    timer: ComputeTimer,
    query_events: list[dict[str, Any]],
    retro_totals: Counter,
    prefix_changed_count: int,
    ver: DualSpeedCoVeR | None,
    priority_queue: PrioritizedRelabelQueue | None,
) -> dict[str, Any]:
    h = int(trial.h)
    final_replay_rewards = [
        int(round(float(trial.buf.rewards[trial.buf.terminal_index(r["buf_idx"])].item())))
        for r in trial.log
    ]
    truths_all = [int(r["truth"]) for r in trial.log]
    final_replay_all = rb._cls_counts(truths_all, final_replay_rewards)
    final_replay_online = rb._cls_counts(truths_all[prefix:], final_replay_rewards[prefix:])
    final_replay_prefix = rb._cls_counts(truths_all[:prefix], final_replay_rewards[:prefix])

    online_curve = [c for c in trial.curve if int(c["ep"]) > 0]
    last5_pts = online_curve[-5:]
    last5_sum = sum(int(c["terminal"]) for c in last5_pts)
    last5_n = sum(int(c["n"]) for c in last5_pts)
    held_final = trial.held[str(episodes)]
    final36_sum = int(held_final["terminal"]) + int(probe_final["terminal"])
    final36_n = int(held_final["n"]) + int(probe_final["n"])
    late_tail = trial.log[episodes // 2 :]
    late_auto = [r for r in late_tail if int(r["interventions"]) == 0]

    log_out = []
    for r, rf in zip(trial.log, final_replay_rewards, strict=True):
        row = dict(r)
        row["replay_final"] = int(rf)
        log_out.append(row)

    exp_total = exposure.to_dict()
    exp_post_fork = exp_total if exposure_prefix_base is None else exposure.diff_from(exposure_prefix_base)

    return {
        "arm": arm,
        "actor_steps": int(getattr(trial.agent, "pixel_actor_steps", 0)),
        "train_auc": compute_curve_auc(trial.curve, episodes),
        "curve_mean_online": float(np.mean([float(c["rate"]) for c in online_curve])) if online_curve else 0.0,
        "eval_last5_sum": int(last5_sum),
        "eval_last5_n": int(last5_n),
        "eval_last5_rate": float(last5_sum / max(1, last5_n)),
        "held": trial.held,
        "held_final": held_final,
        "probe_final": probe_final,
        "final_36_sum": int(final36_sum),
        "final_36_n": int(final36_n),
        "final_36_rate": float(final36_sum / max(1, final36_n)),
        "steps_to_50pct": compute_steps_to_threshold(trial.curve, h, episodes, 5.0 / 9.0, consecutive=1),
        "steps_to_50pct_sustained2": compute_steps_to_threshold(trial.curve, h, episodes, 5.0 / 9.0, consecutive=2),
        "steps_to_33pct": compute_steps_to_threshold(trial.curve, h, episodes, 3.0 / 9.0, consecutive=1),
        "late_auto_sum": int(sum(int(r["truth"]) for r in late_auto)),
        "late_auto_n": int(len(late_auto)),
        "late_auto_rate": float(sum(int(r["truth"]) for r in late_auto) / max(1, len(late_auto))),
        "curve": trial.curve,
        "online_queries": int(len(query_events)),
        "query_errors_fixed": int(sum(int(e["was_error_fixed"]) for e in query_events)),
        "query_events": query_events,
        "prefix_relabel_changed": int(prefix_changed_count),
        "retro_totals": {
            "revoked_fp": int(retro_totals["revoked_fp"]),
            "revoked_tp": int(retro_totals["revoked_tp"]),
            "restored_tp": int(retro_totals["restored_tp"]),
            "restored_fp": int(retro_totals["restored_fp"]),
        },
        "final_replay_all": final_replay_all,
        "final_replay_prefix": final_replay_prefix,
        "final_replay_online": final_replay_online,
        "exposure_total": exp_total,
        "exposure_post_fork": exp_post_fork,
        "priority_enqueued_total": 0 if priority_queue is None else int(priority_queue.total_enqueued),
        "priority_events_enqueued": 0 if priority_queue is None else int(priority_queue.events_enqueued),
        "ver_labels_final": 0 if ver is None else int(len(ver.head.labels)),
        "q_conf_final": None if ver is None else float(ver.conformal_threshold(alpha=0.05)),
        "nov_thr_final": None if ver is None else float(ver.effective_novelty_threshold()),
        "timings": timer.to_dict(episodes),
        "log": log_out,
    }


def _verify_seed_invariants(doc: dict[str, Any], *, episodes: int, prefix: int, anchor_count: int, prefix_k: int) -> None:
    arms_out = doc["arms"]
    if list(arms_out.keys()) != list(ARMS):
        raise ValueError(f"Arm list mismatch: {list(arms_out.keys())} != {list(ARMS)}")
    actor_steps = {a: int(r["actor_steps"]) for a, r in arms_out.items()}
    if len(set(actor_steps.values())) != 1 or next(iter(actor_steps.values())) <= 0:
        raise ValueError(f"Actor step parity failed across arms: {actor_steps}")
    expected_curve_len = 1 + sum(1 for ep in range(1, episodes + 1) if ep % 5 == 0 or ep == episodes)
    for a, r in arms_out.items():
        if len(r["curve"]) != expected_curve_len:
            raise ValueError(f"Arm {a} curve length {len(r['curve'])} != {expected_curve_len}")
        if len(r["log"]) != episodes:
            raise ValueError(f"Arm {a} log length {len(r['log'])} != {episodes}")

    # A_oracle invariants: zero FP/FN sampling and zero VLM compute
    arm_a = arms_out["A_oracle"]
    if arm_a["exposure_total"]["all_fp_traj_samples"] != 0 or arm_a["exposure_total"]["all_fn_traj_samples"] != 0:
        raise ValueError(f"A_oracle recorded non-zero wrong-reward samples: {arm_a['exposure_total']}")
    if arm_a["timings"]["vlm_score_s"] != 0.0:
        raise ValueError("A_oracle should have 0.0 VLM score time")

    # B_sara_future invariants: 0 replay edits (final replay == issued initial rewards)
    arm_b = arms_out["B_sara_future"]
    if any(int(row["replay_final"]) != int(row["reward"]) for row in arm_b["log"]):
        raise ValueError("B_sara_future mutated historical replay rewards")

    # C_sara_oracle_hist invariants: 0 post-fork historical FP/FN samples, 0 final replay FP/FN, blinded ver
    arm_c = arms_out["C_sara_oracle_hist"]
    if (
        arm_c["exposure_post_fork"]["hist_fp_traj_samples"] != 0
        or arm_c["exposure_post_fork"]["hist_fn_traj_samples"] != 0
    ):
        raise ValueError(f"C_sara_oracle_hist had post-fork historical wrong samples: {arm_c['exposure_post_fork']}")
    if arm_c["final_replay_all"]["fp"] != 0 or arm_c["final_replay_all"]["fn"] != 0:
        raise ValueError(f"C_sara_oracle_hist final replay not clean: {arm_c['final_replay_all']}")
    expected_c_labels = int(anchor_count) + int(prefix_k) + int(arm_c["online_queries"])
    if int(arm_c["ver_labels_final"]) != expected_c_labels:
        raise ValueError(
            f"C_sara_oracle_hist verifier label leak: {arm_c['ver_labels_final']} != {expected_c_labels}"
        )


def build_protocol(
    *,
    task: str,
    seed: int,
    episodes: int,
    prefix: int,
    prefix_k: int,
    online_budget: int,
    window_size: int,
    min_gap: int,
    risk_threshold: float,
    demo_count: int,
    anchor_count: int,
    updates: int,
    batch_size: int,
    demo_pct: int,
    eval_seeds: Sequence[int],
    final_seeds: Sequence[int],
    probe_seeds: Sequence[int],
) -> dict[str, Any]:
    return {
        "source_sha256": _runner_source_sha(),
        "task": str(task),
        "seed": int(seed),
        "arms": list(ARMS),
        "episodes": int(episodes),
        "prefix": int(prefix),
        "prefix_k": int(prefix_k),
        "online_budget": int(online_budget),
        "window_size": int(window_size),
        "include_intervened": True,
        "min_gap": int(min_gap),
        "risk_threshold": float(risk_threshold),
        "cutoff_source": "demo_anchors",
        "head_mode": "localized",
        "demo_count": int(demo_count),
        "anchor_count": int(anchor_count),
        "updates": int(updates),
        "batch_size": int(batch_size),
        "demo_pct": int(demo_pct),
        "unlearn_passes": int(UNLEARN_PASSES),
        "max_priority_per_batch": int(MAX_PRIORITY_PER_BATCH),
        "td_weight_min": float(TD_WEIGHT_MIN),
        "tuning": asdict(v.TUNING),
        "eval_seeds": [int(s) for s in eval_seeds],
        "final_seeds": [int(s) for s in final_seeds],
        "probe_seeds": [int(s) for s in probe_seeds],
    }


def run_seed(
    task: str,
    seed: int,
    device: torch.device,
    scorer,
    out_dir: Path,
    *,
    episodes: int = 100,
    prefix: int = 12,
    prefix_k: int = 6,
    online_budget: int = 8,
    window_size: int = 10,
    min_gap: int = 5,
    risk_threshold: float = 0.35,
    demo_count: int = 10,
    anchor_count: int = 5,
    updates: int | None = None,
    batch_size: int = 64,
    demo_pct: int = 50,
    eval_seeds: Sequence[int] = EVAL_SEEDS,
    final_seeds: Sequence[int] = core.FINAL_SEEDS,
    probe_starts: int = 24,
    resume: bool = False,
    scorer_fn_override=None,
) -> dict[str, Any]:
    if episodes <= prefix:
        raise ValueError("episodes must exceed prefix")
    if not 0 < prefix_k <= prefix or anchor_count < 1:
        raise ValueError("Invalid prefix_k or anchor_count")
    if v.TUNING.bc_weight != 0.0 or v.TUNING.ood_weight != 0.0:
        raise ValueError(f"Expected pure no-BC RLPD tuning, got {v.TUNING}")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{task}_seed{seed}.json"
    eff_updates = int(TASK_SPECS[task]["updates"] if updates is None else updates)
    probe_seeds = rb.make_probe_seeds(probe_starts)
    protocol = build_protocol(
        task=task,
        seed=seed,
        episodes=episodes,
        prefix=prefix,
        prefix_k=prefix_k,
        online_budget=online_budget,
        window_size=window_size,
        min_gap=min_gap,
        risk_threshold=risk_threshold,
        demo_count=demo_count,
        anchor_count=anchor_count,
        updates=eff_updates,
        batch_size=batch_size,
        demo_pct=demo_pct,
        eval_seeds=eval_seeds,
        final_seeds=final_seeds,
        probe_seeds=probe_seeds,
    )

    if resume and path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("protocol") != protocol:
            raise ValueError(
                f"Cached run protocol mismatch at {path}. Use a fresh --out directory."
            )
        _verify_seed_invariants(cached, episodes=episodes, prefix=prefix, anchor_count=anchor_count, prefix_k=prefix_k)
        print(f"[resume] Verified & loaded {path}", flush=True)
        return cached

    t_wall0 = time.monotonic()
    with make_task_env(task, render_size=px.IMAGE_SIZE) as env, make_task_env(task, render_size=px.IMAGE_SIZE) as ev:
        base = rb.OnlineTrial(
            task,
            seed,
            device,
            env,
            ev,
            episodes,
            demo_count=demo_count,
            anchor_count=anchor_count,
            updates=eff_updates,
            eval_seeds=eval_seeds,
            final_seeds=final_seeds,
            probe_seeds=probe_seeds,
        )
        base.curve.append(dict(ep=0, **base.initial))
        trial_ep0 = base.clone_for_fork()

        score_fn = (
            scorer_fn_override
            if scorer_fn_override is not None
            else rb._make_scorer_fn(scorer, task, base.devices)
        )

        # 1) Arm A_oracle: exact ground-truth rewards from ep=1..episodes
        doc: dict[str, Any] = {
            "protocol": protocol,
            "task": task,
            "seed": int(seed),
            "horizon": int(base.h),
            "demo_ids": list(base.ids),
            "arms": {},
        }
        with torch.random.fork_rng(devices=base.devices):
            trial_a = trial_ep0.clone_for_fork()
            exp_a = ReplayErrorExposure(trial_a.n_demo, trial_a.h, trial_a.buf.capacity)
            timer_a = ComputeTimer()
            probe_a: dict[str, Any] | None = None
            for ep in range(1, episodes + 1):
                tr0 = time.perf_counter()
                roll = trial_a.rollout(env)
                timer_a.env_rollout_s += time.perf_counter() - tr0
                truth = int(roll[-1])
                ep_num, buf_idx = trial_a.append_rollout(roll, float(truth), raw=truth, score=float(truth))
                exp_a.set_truth(buf_idx, truth)
                probe_a = _train_and_eval_step(
                    trial_a,
                    ev,
                    "A_oracle",
                    ep_num,
                    episodes=episodes,
                    exposure=exp_a,
                    timer=timer_a,
                    batch_size=batch_size,
                    demo_pct=demo_pct,
                )
            assert probe_a is not None
            doc["arms"]["A_oracle"] = _pack_arm_result(
                "A_oracle",
                trial_a,
                episodes=episodes,
                prefix=prefix,
                probe_final=probe_a,
                exposure=exp_a,
                exposure_prefix_base=None,
                timer=timer_a,
                query_events=[],
                retro_totals=Counter(),
                prefix_changed_count=0,
                ver=None,
                priority_queue=None,
            )
            path.with_suffix(".partial").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

        # 2) Score 5 demo anchors with VLM (zero extra calibration rollouts)
        _sync_device(device)
        tv0 = time.perf_counter()
        anchor_pairs = [score_fn(c) for c in base.anchors]
        _sync_device(device)
        anchor_vlm_s = time.perf_counter() - tv0

        anchor_scores = [float(s) for s, _ in anchor_pairs]
        cutoff = rb.anchor_cutoff(anchor_scores)
        anchor_feats = np.stack([f for _, f in anchor_pairs])
        dist_mat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
        np.fill_diagonal(dist_mat, np.inf)
        radius = float(max(1e-6, float(np.median(dist_mat.min(axis=1)) / 2.0)))

        # 3) Shared Phase-1 prefix (ep 1..prefix) under raw VLM threshold rewards
        prefix_exposure = ReplayErrorExposure(base.n_demo, base.h, base.buf.capacity)
        prefix_timer = ComputeTimer()
        prefix_history: list[dict[str, Any]] = []
        base_records: list[OnlineEpisodeRecord] = []
        base_truth_by_ep: dict[int, int] = {}

        for _ in range(prefix):
            tr0 = time.perf_counter()
            roll = base.rollout(env)
            prefix_timer.env_rollout_s += time.perf_counter() - tr0

            _sync_device(device)
            tv0 = time.perf_counter()
            sc, feat = score_fn(px.clip_from_pixel_obs(roll[0], base.h))
            _sync_device(device)
            prefix_timer.vlm_score_s += time.perf_counter() - tv0

            raw = int(float(sc) > cutoff)
            truth = int(roll[-1])
            ep_num, buf_idx = base.append_rollout(roll, float(raw), score=float(sc), raw=raw)
            base_truth_by_ep[ep_num] = truth
            prefix_exposure.set_truth(buf_idx, truth)
            prefix_history.append(
                dict(ep=ep_num, ep_idx=buf_idx, score=float(sc), feat=feat, truth=truth, raw_rew=raw)
            )
            base_records.append(
                OnlineEpisodeRecord(
                    ep=ep_num,
                    buf_idx=buf_idx,
                    feat=feat,
                    score=float(sc),
                    raw=raw,
                    issued_initial=raw,
                    auto_initial=raw,
                    reason_initial="prefix_raw",
                    intervened=bool(len(base.interventions[-1]) > 0),
                )
            )
            _train_and_eval_step(
                base,
                ev,
                "prefix_raw",
                ep_num,
                episodes=episodes,
                exposure=prefix_exposure,
                timer=prefix_timer,
                batch_size=batch_size,
                demo_pct=demo_pct,
            )

        # 4) Unbiased prefix audit (prefix_k of prefix) + fit Localized SARA Head
        th0 = time.perf_counter()
        audit_rng = np.random.default_rng(seed + 909)
        positions = sorted(int(i) for i in audit_rng.choice(prefix, size=min(prefix_k, prefix), replace=False))
        confirmed_prefix = {prefix_history[i]["ep_idx"]: int(prefix_history[i]["truth"]) for i in positions}
        base_ver = _fit_localized_head(radius, seed, anchor_feats, anchor_scores, cutoff, prefix_history, positions)
        prefix_fit_s = time.perf_counter() - th0

        audited_ep_set = {prefix_history[i]["ep"] for i in positions}
        for rec in base_records:
            if rec.ep in audited_ep_set:
                rec.confirmed = int(base_truth_by_ep[rec.ep])
                rec.queried_at_ep = int(prefix)
                rec.trigger_mode = "prefix_audit"

        blinded_prefix = [{k: val for k, val in row.items() if k != "truth"} for row in prefix_history]
        prefix_before_metrics = rb._cls_counts(
            [row["truth"] for row in prefix_history], [row["raw_rew"] for row in prefix_history]
        )
        doc.update(
            cutoff=float(cutoff),
            radius=float(radius),
            anchor_vlm_s=float(anchor_vlm_s),
            prefix_audited_eps=sorted(int(e) for e in audited_ep_set),
            prefix_before_metrics=prefix_before_metrics,
        )

        # 5) Exact paired forks from ep = prefix for Arms B, C, D, E, F
        for arm in ARMS[1:]:
            with torch.random.fork_rng(devices=base.devices):
                trial = base.clone_for_fork()
                ver = deepcopy(base_ver)
                records = deepcopy(base_records)
                truth_by_ep = dict(base_truth_by_ep)
                exp = prefix_exposure.clone()
                timer = prefix_timer.clone(extra_vlm_s=anchor_vlm_s, extra_head_s=prefix_fit_s)
                prio_queue = PrioritizedRelabelQueue() if arm == "E_sara_priority" else None
                use_td_weight = arm == "F_sara_td_weight"

                prefix_changed_buf_eps: list[int] = []
                if arm == "B_sara_future":
                    relabel_mode = "future_only"
                elif arm == "C_sara_oracle_hist":
                    relabel_mode = "confirmed_only"
                    for row in prefix_history:
                        if int(row["raw_rew"]) != int(row["truth"]):
                            trial.buf.relabel_terminal(row["ep_idx"], float(row["truth"]))
                            prefix_changed_buf_eps.append(int(row["ep_idx"]))
                else:
                    relabel_mode = "directional"
                    th_p0 = time.perf_counter()
                    arm_prefix_rewards = bench._history_rewards(
                        "relabel", blinded_prefix, confirmed_prefix, ver, cutoff
                    )
                    for row, rew in zip(prefix_history, arm_prefix_rewards, strict=True):
                        if int(rew) != int(row["raw_rew"]):
                            trial.buf.relabel_terminal(row["ep_idx"], float(rew))
                            prefix_changed_buf_eps.append(int(row["ep_idx"]))
                    timer.head_audit_relabel_s += time.perf_counter() - th_p0
                    if prio_queue is not None and prefix_changed_buf_eps:
                        tp0 = time.perf_counter()
                        prio_queue.enqueue_changed_episodes(
                            prefix_changed_buf_eps,
                            n_demo=trial.n_demo,
                            horizon=trial.h,
                            unlearn_passes=UNLEARN_PASSES,
                            max_per_batch=MAX_PRIORITY_PER_BATCH,
                        )
                        timer.priority_queue_s += time.perf_counter() - tp0

                bidir_ctrl = BidirectionalAuditController(
                    strategy="error_risk_gated",
                    relabel_mode=relabel_mode,
                    include_intervened=protocol["include_intervened"],
                    max_queries=online_budget,
                    window_size=window_size,
                    audit_interval=10,
                    min_gap=min_gap,
                    risk_threshold=risk_threshold,
                    seed=seed + 4201,
                )

                query_events: list[dict[str, Any]] = []
                retro_totals: Counter = Counter()
                probe_final: dict[str, Any] | None = None

                for _ in range(episodes - prefix):
                    tr0 = time.perf_counter()
                    roll = trial.rollout(env)
                    timer.env_rollout_s += time.perf_counter() - tr0

                    _sync_device(device)
                    tv0 = time.perf_counter()
                    sc, feat = score_fn(px.clip_from_pixel_obs(roll[0], trial.h))
                    _sync_device(device)
                    timer.vlm_score_s += time.perf_counter() - tv0

                    raw = int(float(sc) > cutoff)
                    truth = int(roll[-1])
                    is_intervened = bool(len(trial.interventions[-1]) > 0)

                    th0 = time.perf_counter()
                    auto, pinfo = ver.predict_online(feat, float(sc), cutoff)
                    reason = str(pinfo["reason"])
                    timer.head_audit_relabel_s += time.perf_counter() - th0

                    ep_num, buf_idx = trial.append_rollout(
                        roll,
                        float(auto),
                        score=float(sc),
                        raw=raw,
                        automatic=int(auto),
                        reason=reason,
                        queried=False,
                    )
                    truth_by_ep[ep_num] = truth
                    exp.set_truth(buf_idx, truth)
                    records.append(
                        OnlineEpisodeRecord(
                            ep=ep_num,
                            buf_idx=buf_idx,
                            feat=feat,
                            score=float(sc),
                            raw=raw,
                            issued_initial=int(auto),
                            auto_initial=int(auto),
                            reason_initial=reason,
                            intervened=is_intervened,
                        )
                    )

                    th0 = time.perf_counter()
                    bidir_ctrl.on_episode(ep_num, prefix)
                    sel = bidir_ctrl.select(ver, cutoff, records, current_ep=ep_num)
                    timer.head_audit_relabel_s += time.perf_counter() - th0

                    if sel is not None:
                        chosen_rec, trigger_mode, channel, diag = sel
                        chosen_truth = int(truth_by_ep[chosen_rec.ep])
                        pre_rewards = {
                            r.buf_idx: int(round(float(trial.buf.rewards[trial.buf.terminal_index(r.buf_idx)].item())))
                            for r in records
                        }
                        th0 = time.perf_counter()
                        ev_rec = bidir_ctrl.confirm_and_relabel(
                            ep_num,
                            ver,
                            cutoff,
                            records,
                            chosen_rec,
                            trigger_mode,
                            channel,
                            diag,
                            chosen_truth,
                            trial.buf,
                            min_buf_idx=trial.n_demo,
                        )
                        timer.head_audit_relabel_s += time.perf_counter() - th0

                        # Classify retroactive flips using ground truth (diagnostic only)
                        changed_now: list[int] = []
                        rev_fp = rev_tp = res_tp = res_fp = 0
                        for r in records:
                            old_r = pre_rewards[r.buf_idx]
                            new_r = int(round(float(trial.buf.rewards[trial.buf.terminal_index(r.buf_idx)].item())))
                            if new_r != old_r:
                                changed_now.append(int(r.buf_idx))
                                yt = int(truth_by_ep[r.ep])
                                if old_r == 1 and new_r == 0:
                                    if yt == 0:
                                        rev_fp += 1
                                    else:
                                        rev_tp += 1
                                elif old_r == 0 and new_r == 1:
                                    if yt == 1:
                                        res_tp += 1
                                    else:
                                        res_fp += 1
                        retro_totals["revoked_fp"] += rev_fp
                        retro_totals["revoked_tp"] += rev_tp
                        retro_totals["restored_tp"] += res_tp
                        retro_totals["restored_fp"] += res_fp
                        ev_rec.update(
                            retro_revoked_fp=rev_fp,
                            retro_revoked_tp=rev_tp,
                            retro_restored_tp=res_tp,
                            retro_restored_fp=res_fp,
                        )
                        query_events.append(ev_rec)
                        if chosen_rec.ep == ep_num:
                            trial.log[-1]["queried"] = True

                        if prio_queue is not None and changed_now:
                            tp0 = time.perf_counter()
                            prio_queue.enqueue_changed_episodes(
                                changed_now,
                                n_demo=trial.n_demo,
                                horizon=trial.h,
                                unlearn_passes=UNLEARN_PASSES,
                                max_per_batch=MAX_PRIORITY_PER_BATCH,
                            )
                            timer.priority_queue_s += time.perf_counter() - tp0

                    ep_td_weights = None
                    if use_td_weight:
                        tw0 = time.perf_counter()
                        ep_td_weights = compute_episode_credibility_weights(
                            trial.buf.size,
                            trial.n_demo,
                            trial.buf,
                            records,
                            ver,
                            cutoff,
                            w_min=TD_WEIGHT_MIN,
                        )
                        timer.td_weight_s += time.perf_counter() - tw0

                    probe_final = _train_and_eval_step(
                        trial,
                        ev,
                        arm,
                        ep_num,
                        episodes=episodes,
                        exposure=exp,
                        timer=timer,
                        priority_queue=prio_queue,
                        ep_td_weights=ep_td_weights,
                        scorer_fn=score_fn,
                        ver=ver,
                        cutoff=cutoff,
                        batch_size=batch_size,
                        demo_pct=demo_pct,
                    )

                    # For C_sara_oracle_hist: after current episode finishes its own updates
                    # (under SARA Risk's issued reward), Oracle cleans it before it becomes history.
                    if arm == "C_sara_oracle_hist":
                        trial.buf.relabel_terminal(buf_idx, float(truth))

                assert probe_final is not None
                arm_res = _pack_arm_result(
                    arm,
                    trial,
                    episodes=episodes,
                    prefix=prefix,
                    probe_final=probe_final,
                    exposure=exp,
                    exposure_prefix_base=prefix_exposure,
                    timer=timer,
                    query_events=query_events,
                    retro_totals=retro_totals,
                    prefix_changed_count=len(prefix_changed_buf_eps),
                    ver=ver,
                    priority_queue=prio_queue,
                )
                doc["arms"][arm] = arm_res
                doc["wall_seconds"] = float(time.monotonic() - t_wall0)
                print(
                    f"DONE {task} s={seed} {arm:18s} | auc={arm_res['train_auc']*100:5.1f}% "
                    f"last5={arm_res['eval_last5_rate']*100:5.1f}% final36={arm_res['final_36_sum']}/{arm_res['final_36_n']} "
                    f"histFP={arm_res['exposure_total']['hist_fp_traj_samples']} "
                    f"train_s={arm_res['timings']['train_total_s']:.1f}s",
                    flush=True,
                )
                path.with_suffix(".partial").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

        doc["wall_seconds"] = float(time.monotonic() - t_wall0)
        _verify_seed_invariants(doc, episodes=episodes, prefix=prefix, anchor_count=anchor_count, prefix_k=prefix_k)
        path.with_suffix(".partial").replace(path)
        print(f"SAVED {path} ({doc['wall_seconds']:.1f}s total)", flush=True)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="place_in_bin", choices=sorted(TASK_SPECS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=[251, 257, 263, 269, 271])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--prefix", type=int, default=12)
    parser.add_argument("--prefix-k", type=int, default=6)
    parser.add_argument("--online-budget", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested --device {args.device} but CUDA is unavailable.")
    device = torch.device(args.device)
    out_dir = args.out / args.task
    scorer = None

    for s in args.seeds:
        path = out_dir / f"{args.task}_seed{s}.json"
        if args.resume and path.exists():
            run_seed(
                args.task,
                s,
                device,
                scorer,
                out_dir,
                episodes=args.episodes,
                prefix=args.prefix,
                prefix_k=args.prefix_k,
                online_budget=args.online_budget,
                resume=True,
            )
            continue
        if scorer is None:
            from cover.usb_perception import USBScorer

            scorer = USBScorer(MODEL_PATH, device)
        run_seed(
            args.task,
            s,
            device,
            scorer,
            out_dir,
            episodes=args.episodes,
            prefix=args.prefix,
            prefix_k=args.prefix_k,
            online_budget=args.online_budget,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
