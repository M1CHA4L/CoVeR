"""CoVeR 3.0 Conformalized Epistemic Replay Purification and Reverse-Order Unlearning."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch

from cover.online_head_verify import DualSpeedCoVeR, _unit_float32


@dataclass
class TrajectoryRecord:
    ep_id: int
    start_idx: int
    end_idx: int
    terminal_feature: np.ndarray
    vlm_positive: bool
    confirmed_label: int | None
    last_reward: float
    vlm_prior: float = 0.0
    audit_prob: float = 1.0


def _gather_indices(
    replay,
    indices: np.ndarray,
    weights: np.ndarray,
    obs_key: str,
    fresh_mask: np.ndarray | None = None,
) -> dict:
    idx_t = torch.as_tensor(indices, dtype=torch.long)
    w_t = torch.as_tensor(weights, dtype=torch.float32)
    if fresh_mask is None:
        f_t = torch.zeros(len(indices), dtype=torch.float32)
    else:
        f_t = torch.as_tensor(fresh_mask, dtype=torch.float32)
    return {
        "state": {obs_key: replay.states[obs_key][idx_t].to(replay.device)},
        "action": replay.actions[idx_t].to(replay.device),
        "reward": replay.rewards[idx_t].to(replay.device),
        "next_state": {obs_key: replay.next_states[obs_key][idx_t].to(replay.device)},
        "done": replay.dones[idx_t].to(replay.device).float(),
        "truncated": replay.truncateds[idx_t].to(replay.device).float(),
        "td_weight": w_t.to(replay.device),
        "fresh_target_mask": f_t.to(replay.device),
    }


class ConformalPurifier:
    """Upgraded retroactive purification: conformal calibration + epistemic Bellman weights + reverse propagation."""

    def __init__(
        self,
        verifier: DualSpeedCoVeR,
        replay_capacity: int,
        *,
        alpha: float = 0.05,
        epistemic_kappa: float = 2.0,
        unlearn_passes: int = 2,
        unlearn_weight: float = 1.0,
        seed: int = 0,
    ):
        self.verifier = verifier
        self.alpha = alpha
        self.epistemic_kappa = epistemic_kappa
        self.unlearn_passes = unlearn_passes
        self.unlearn_weight = unlearn_weight
        self.rng = np.random.default_rng(seed)
        self.queue_rng = np.random.default_rng(seed + 7919)
        self.trajectories: dict[int, TrajectoryRecord] = {}
        self.td_weights = np.ones(replay_capacity, dtype=np.float32)
        self.reverse_stage_queue: deque[tuple[np.ndarray, bool]] = deque()
        self.last_revoked_end_indices: list[int] = []

    def remember_trajectory(
        self,
        ep_id: int,
        start_idx: int,
        end_idx: int,
        feature: np.ndarray,
        vlm_positive: bool,
        confirmed_label: int | None,
        issued_reward: float,
        *,
        vlm_prior: float = 0.0,
        audit_prob: float = 1.0,
    ) -> None:
        p = float(audit_prob)
        if not math.isfinite(p) or p <= 0.0:
            raise ValueError(f"audit_prob must be finite and > 0.0, got {audit_prob}")
        p_clamped = min(1.0, p)
        feat = _unit_float32(feature)
        self.trajectories[end_idx] = TrajectoryRecord(
            ep_id=ep_id,
            start_idx=start_idx,
            end_idx=end_idx,
            terminal_feature=feat,
            vlm_positive=vlm_positive,
            confirmed_label=confirmed_label,
            last_reward=float(issued_reward),
            vlm_prior=float(vlm_prior),
            audit_prob=p_clamped,
        )
        if confirmed_label is not None:
            w = 1.0
        elif self.verifier.head.alphas is not None:
            _, std, nov = self.verifier.head.predict(feat, prior=float(vlm_prior))
            w = float(np.clip(math.exp(-self.epistemic_kappa * (std + nov)), 0.15, 1.0))
        else:
            w = 0.35
        self.td_weights[start_idx : end_idx + 1] = w
        self.verifier.remember(
            end_idx, feat, vlm_positive, confirmed_label, vlm_prior=float(vlm_prior), audit_prob=p_clamped
        )

    def conformal_threshold(self) -> float:
        return self.verifier.conformal_threshold(alpha=self.alpha)

    def enqueue_revoked_trajectories(
        self,
        revoked_recs: list[TrajectoryRecord],
        *,
        mode: str = "reverse",
        max_per_batch: int = 32,
        fresh_target: bool | None = None,
    ) -> int:
        """Schedule revoked trajectories either depth-by-depth backward ('reverse') or budget-matched shuffled ('priority')."""
        if not revoked_recs or mode == "uniform":
            return 0
        if mode not in ("reverse", "priority"):
            raise ValueError(f"Unsupported queue mode: {mode}")

        max_len = max(rec.end_idx - rec.start_idx + 1 for rec in revoked_recs)
        queued_steps = 0
        if mode == "reverse":
            use_fresh = True if fresh_target is None else bool(fresh_target)
            for _ in range(self.unlearn_passes):
                for depth in range(max_len):
                    layer = [rec.end_idx - depth for rec in revoked_recs if rec.end_idx - depth >= rec.start_idx]
                    for j in range(0, len(layer), max_per_batch):
                        chunk = np.asarray(layer[j : j + max_per_batch], dtype=np.int64)
                        self.reverse_stage_queue.append((chunk, use_fresh))
                        queued_steps += int(chunk.size)
            return queued_steps

        use_fresh = False if fresh_target is None else bool(fresh_target)
        layer_sizes: list[int] = []
        for depth in range(max_len):
            count = sum(1 for rec in revoked_recs if rec.end_idx - depth >= rec.start_idx)
            for j in range(0, count, max_per_batch):
                layer_sizes.append(min(max_per_batch, count - j))
        all_idx = np.asarray(
            [i for rec in revoked_recs for i in range(rec.start_idx, rec.end_idx + 1)],
            dtype=np.int64,
        )
        for _ in range(self.unlearn_passes):
            perm = self.queue_rng.permutation(all_idx)
            pos = 0
            for sz in layer_sizes:
                chunk = perm[pos : pos + sz]
                pos += sz
                self.reverse_stage_queue.append((chunk, use_fresh))
                queued_steps += int(chunk.size)
        return queued_steps

    def purify_replay(
        self,
        replay,
        *,
        allow_soft_restore: bool = True,
        queue_mode: str = "reverse",
        max_per_batch: int = 32,
        fresh_target: bool | None = None,
        preserve_positive_consensus: bool = False,
    ) -> tuple[int, int, int]:
        revoked = restored = 0
        q_conf = self.conformal_threshold()
        nov_thr = self.verifier.effective_novelty_threshold()
        headReady = self.verifier.head.alphas is not None
        revoked_recs: list[TrajectoryRecord] = []

        for rec in self.trajectories.values():
            term = self.verifier.terminals.get(rec.end_idx)
            if term is not None and term.confirmed_label is not None:
                rec.confirmed_label = term.confirmed_label
            if not replay.dones[rec.end_idx] and not replay.truncateds[rec.end_idx]:
                raise RuntimeError("trajectory end index must be terminal or truncated")

            old_r = float(replay.rewards[rec.end_idx].item())
            if rec.confirmed_label is not None:
                new_r = float(rec.confirmed_label)
                w = 1.0
            elif not headReady:
                new_r = old_r
                w = 0.35
            elif self.verifier.uses_guarded_mode():
                pred, w_pred, _ = self.verifier.predict_verified(
                    rec.terminal_feature,
                    vlm_prior=rec.vlm_prior,
                    vlm_positive=rec.vlm_positive,
                    q_conf=q_conf,
                    allow_restore=allow_soft_restore,
                )
                new_r = float(pred)
                w = float(w_pred)
            else:
                mean, std, nov = self.verifier.head.predict(rec.terminal_feature)
                pess = mean - self.verifier.lcb_beta * std
                w = float(np.clip(math.exp(-self.epistemic_kappa * (std + nov)), 0.15, 1.0))
                if preserve_positive_consensus:
                    consensus_keep = (
                        rec.vlm_positive
                        and (mean > max(q_conf, 0.15))
                        and ((mean - 0.5 * std) > 0.0)
                        and (nov <= 1.35 * nov_thr)
                    )
                    if not ((nov <= nov_thr and pess > q_conf) or consensus_keep):
                        new_r = 0.0
                    elif consensus_keep and old_r >= 0.5:
                        new_r = old_r
                    else:
                        soft = float(np.clip(1.0 / (1.0 + math.exp(-6.0 * (pess - q_conf))), 0.0, 1.0))
                        new_r = soft if (allow_soft_restore or soft <= old_r) else old_r
                else:
                    if nov > nov_thr or pess <= q_conf:
                        new_r = 0.0
                    else:
                        soft = float(np.clip(1.0 / (1.0 + math.exp(-6.0 * (pess - q_conf))), 0.0, 1.0))
                        new_r = soft if (allow_soft_restore or soft <= old_r) else old_r

            self.td_weights[rec.start_idx : rec.end_idx + 1] = w
            if abs(old_r - new_r) > 1e-6:
                replay.rewards[rec.end_idx] = new_r
                rec.last_reward = new_r
            if old_r >= 0.5 and new_r < 0.5:
                revoked += 1
                revoked_recs.append(rec)
            elif old_r < 0.5 and new_r >= 0.5:
                restored += 1
        self.last_revoked_end_indices = [rec.end_idx for rec in revoked_recs]
        queued_steps = self.enqueue_revoked_trajectories(
            revoked_recs, mode=queue_mode, max_per_batch=max_per_batch, fresh_target=fresh_target
        )
        return revoked, restored, queued_steps

    @torch.no_grad()
    def select_value_aware_history(self, replay, learner, obs_key: str = "observation.state") -> TrajectoryRecord | None:
        best = None
        best_priority = -math.inf
        for rec in self.trajectories.values():
            if rec.confirmed_label is not None:
                continue
            if float(replay.rewards[rec.end_idx].item()) <= 0.1:
                continue
            if self.verifier.head.alphas is not None:
                mean, std, nov = self.verifier.head.predict(rec.terminal_feature)
                r_vis = max(0.0, 0.5 - mean) + std + 2.0 * nov
            elif self.verifier.head.E is not None:
                r_vis = 1.0 - float((self.verifier.head.E @ rec.terminal_feature).max())
            else:
                r_vis = 1.0

            s_t = {obs_key: replay.states[obs_key][rec.end_idx : rec.end_idx + 1]}
            a_t = replay.actions[rec.end_idx : rec.end_idx + 1]
            q_sa = float(learner._critic_forward(s_t, a_t, use_target=True).min(dim=0).values.item())
            _, _, pi_mean = learner.policy.actor(s_t)
            v_s = float(learner._critic_forward(s_t, pi_mean.tanh(), use_target=True).min(dim=0).values.item())
            rl_impact = max(0.05, q_sa - v_s) + 0.5 * max(0.0, q_sa)
            priority = r_vis * rl_impact
            if priority > best_priority:
                best = rec
                best_priority = priority
        return best

    def confirm_history_trajectory(
        self, rec: TrajectoryRecord, label: int, *, audit_prob: float | None = None
    ) -> None:
        if audit_prob is not None:
            p = float(audit_prob)
            if not math.isfinite(p) or p <= 0.0:
                raise ValueError(f"audit_prob must be finite and > 0.0, got {audit_prob}")
            rec.audit_prob = min(1.0, p)
        label = int(label)
        rec.confirmed_label = label
        if rec.end_idx in self.verifier.terminals:
            self.verifier.terminals[rec.end_idx].confirmed_label = label
            self.verifier.terminals[rec.end_idx].audit_prob = rec.audit_prob
        self.verifier.add_label(
            rec.terminal_feature,
            label,
            hard=(label == 0),
            vlm_prior=rec.vlm_prior,
            vlm_positive=rec.vlm_positive,
            is_anchor=False,
            audit_prob=rec.audit_prob,
        )

    def sample_batch(
        self,
        replay,
        demo_buf,
        batch_size: int = 64,
        obs_key: str = "observation.state",
        *,
        use_epistemic_weights: bool = True,
    ) -> dict:
        parts = []
        if self.reverse_stage_queue:
            unl_idx, use_fresh = self.reverse_stage_queue.popleft()
            max_unl = max(1, batch_size // 2)
            if len(unl_idx) > max_unl:
                self.reverse_stage_queue.appendleft((unl_idx[max_unl:], use_fresh))
                unl_idx = unl_idx[:max_unl]
            n_unl = int(len(unl_idx))
            fresh_arr = np.full(n_unl, 1.0 if use_fresh else 0.0, dtype=np.float32)
            parts.append(
                _gather_indices(
                    replay,
                    unl_idx,
                    np.full(n_unl, self.unlearn_weight, dtype=np.float32),
                    obs_key,
                    fresh_arr,
                )
            )
            n_demo = min(batch_size // 2, batch_size - n_unl)
        else:
            n_unl = 0
            n_demo = batch_size // 2

        n_online = batch_size - n_unl - n_demo
        if n_demo > 0:
            d_idx = self.rng.integers(0, demo_buf.size, size=n_demo)
            parts.append(_gather_indices(demo_buf, d_idx, np.ones(n_demo, dtype=np.float32), obs_key))
        if n_online > 0:
            o_idx = self.rng.integers(0, replay.size, size=n_online)
            o_w = self.td_weights[o_idx] if use_epistemic_weights else np.ones(n_online, dtype=np.float32)
            parts.append(_gather_indices(replay, o_idx, o_w, obs_key))

        return {
            "state": {obs_key: torch.cat([p["state"][obs_key] for p in parts], dim=0)},
            "action": torch.cat([p["action"] for p in parts], dim=0),
            "reward": torch.cat([p["reward"] for p in parts], dim=0),
            "next_state": {obs_key: torch.cat([p["next_state"][obs_key] for p in parts], dim=0)},
            "done": torch.cat([p["done"] for p in parts], dim=0),
            "truncated": torch.cat([p["truncated"] for p in parts], dim=0),
            "td_weight": torch.cat([p["td_weight"] for p in parts], dim=0),
            "fresh_target_mask": torch.cat([p["fresh_target_mask"] for p in parts], dim=0),
        }
