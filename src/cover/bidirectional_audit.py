"""Unified bidirectional active verification for CoVeR.

Every online episode has the same reward and audit rules by default. Action
provenance is metadata, never a terminal label or a reason to protect one.
Gated variants share budget, risk threshold, cooldown and replay logic.
The counterfactual variant uses only reward-head predictions on training data.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from cover.online_head_verify import DualSpeedCoVeR, _unit_float32, vlm_prior_from_score

STRATEGIES: tuple[str, ...] = (
    "bidir_random",
    "novelty_rank",
    "error_risk_rank",
    "error_risk_gated",
    "cf_gain_gated",
)
GATED = ("error_risk_gated", "cf_gain_gated")
RELABEL_MODES: tuple[str, ...] = ("directional", "confirmed_only", "future_only", "full")


@dataclass
class OnlineEpisodeRecord:
    """Observed metadata for one online episode. Intentionally contains NO truth field."""

    ep: int
    buf_idx: int
    feat: np.ndarray
    score: float
    raw: int
    issued_initial: int
    auto_initial: int
    reason_initial: str
    confirmed: int | None = None
    queried_at_ep: int | None = None
    trigger_mode: str | None = None
    intervened: bool = False

    def __post_init__(self) -> None:
        self.ep = int(self.ep)
        self.buf_idx = int(self.buf_idx)
        self.feat = _unit_float32(self.feat)
        self.score = float(self.score)
        self.raw = int(self.raw)
        self.issued_initial = int(self.issued_initial)
        self.auto_initial = int(self.auto_initial)
        self.reason_initial = str(self.reason_initial)
        self.intervened = bool(self.intervened)
        if self.confirmed is not None:
            if self.confirmed not in (0, 1):
                raise ValueError("A confirmation must be binary")
            self.confirmed = int(self.confirmed)


def calibrated_pos_prob(
    ver: DualSpeedCoVeR,
    feature: np.ndarray,
    *,
    prior: float = 0.0,
) -> float:
    """Heuristic score for ranking. Its scale is not an empirical probability guarantee."""
    feat = _unit_float32(feature)
    if ver.head.alphas is not None:
        mean, std, nov = ver.head.predict(feat, prior=prior)
        denom = math.sqrt(float(std) * float(std) + max(0.0, float(nov)) + 0.05)
        p = 0.5 * (1.0 + math.erf(float(mean) / denom))
    elif ver.head.E is not None and len(ver.head.labels) > 0:
        labels = np.asarray(ver.head.labels)
        pos_mask = labels == 1
        if pos_mask.any():
            max_sim = float((ver.head.E[pos_mask] @ feat).max())
            p = math.exp(-max(0.0, 1.0 - max_sim) / (2.0 * max(1e-6, float(ver.radius))))
        else:
            p = 0.5
    else:
        p = 0.5
    return float(min(1.0 - 1e-4, max(1e-4, p)))


def score_audit_candidates(
    ver: DualSpeedCoVeR,
    cutoff: float,
    records: Sequence[OnlineEpisodeRecord],
    *,
    window_size: int = 10,
    include_intervened: bool = True,
) -> list[dict[str, Any]]:
    """Rank the last W episodes. Autonomous-only eligibility is an explicit ablation."""
    pool = records if include_intervened else [r for r in records if not r.intervened]
    recent_window = pool[-int(window_size):]
    candidates: list[dict[str, Any]] = []
    for rec in recent_window:
        if rec.confirmed is not None:
            continue
        pred = int(ver.predict_online(rec.feat, rec.score, cutoff)[0])
        if pred == 1:
            channel = "fp"
        elif rec.raw == 1 and pred == 0:
            channel = "fn"
        else:
            continue

        prior = vlm_prior_from_score(rec.score, cutoff, scale=ver.prior_scale)
        p1 = calibrated_pos_prob(ver, rec.feat, prior=prior)
        p0 = 1.0 - p1
        nov = float(ver.head.predict(rec.feat)[2])
        err_risk = float(p0 if channel == "fp" else p1)
        candidates.append(
            {
                "rec": rec,
                "ep": rec.ep,
                "buf_idx": rec.buf_idx,
                "channel": channel,
                "pred": pred,
                "raw": rec.raw,
                "novelty": nov,
                "p1": float(p1),
                "p0": float(p0),
                "error_risk": err_risk,
            }
        )
    return candidates


# Compatibility for callers using the original name.
score_autonomous_candidates = score_audit_candidates


def _add_observation(ver: DualSpeedCoVeR, cutoff: float, rec: OnlineEpisodeRecord, label: int) -> None:
    prior = vlm_prior_from_score(rec.score, cutoff, scale=ver.prior_scale)
    ver.add_label(rec.feat, label, hard=(rec.raw != label), vlm_prior=prior,
                  vlm_positive=bool(rec.raw), is_anchor=False, audit_prob=1.0)


def counterfactual_gain(
    ver: DualSpeedCoVeR, cutoff: float, old: Sequence[OnlineEpisodeRecord],
    new: Sequence[OnlineEpisodeRecord], candidate: OnlineEpisodeRecord,
) -> dict[str, float]:
    """Estimate how much apparent binary progress could disappear after one Y/N.

    Windows are empirical training distributions, not matched policy evaluations.
    Each head scores both windows. Do not read past truth, change the live head
    or advance its bootstrap RNG. Clamp loss to the initially claimed gain.
    """
    if not old or not new:
        raise ValueError("Need two nonempty autonomous windows")

    def gain(head):
        def rate(rows):
            return sum(head.predict_online(r.feat, r.score, cutoff)[0] for r in rows) / len(rows)
        return rate(new) - rate(old)

    before = gain(ver)
    drops = []
    for label in (0, 1):
        virtual = deepcopy(ver)
        _add_observation(virtual, cutoff, candidate, label)
        drops.append(max(0.0, before - max(0.0, gain(virtual))))
    prior = vlm_prior_from_score(candidate.score, cutoff, scale=ver.prior_scale)
    weight = calibrated_pos_prob(ver, candidate.feat, prior=prior)
    return dict(gain_before=before, drop_if_no=drops[0], drop_if_yes=drops[1],
                expected_gain_loss=(1.0 - weight) * drops[0] + weight * drops[1])


def _validate_replay_records(
    records: Sequence[OnlineEpisodeRecord], replay_buf: Any, min_buf_idx: int,
) -> None:
    """Reject a malformed batch before updating the head or any replay rewards."""
    indices: set[int] = set()
    for rec in records:
        if not max(0, min_buf_idx) <= rec.buf_idx < replay_buf.size:
            raise ValueError(f"Protected or unavailable replay index: {rec.buf_idx}")
        if rec.buf_idx in indices:
            raise ValueError(f"Duplicate replay index: {rec.buf_idx}")
        indices.add(rec.buf_idx)
        if rec.confirmed not in (None, 0, 1):
            raise ValueError("A confirmation must be binary")


def relabel_online_replay(
    ver: DualSpeedCoVeR,
    cutoff: float,
    records: Sequence[OnlineEpisodeRecord],
    replay_buf: Any,
    *,
    min_buf_idx: int = 0,
    relabel_mode: str = "directional",
    confirm_label: int | None = None,
) -> dict[str, Any]:
    """Retroactively relabel online episodes under a unified, safe relabeling policy.

    Modes:
      - 'confirmed_only': write only confirmed human labels; no spillover to unaudited episodes.
      - 'future_only'   : update only the verifier head for future episodes; perform zero writes
                          to replay_buf (even for rec.confirmed).
      - 'directional'   : confirmed labels stay permanent; if confirm_label==0, only allow 1->0
                          revocations on unaudited episodes; if confirm_label==1,
                          only allow 0->1 restorations on unaudited episodes.
      - 'full'          : legacy global relabeling via ver.predict_online on all unaudited records.
    """
    if relabel_mode not in RELABEL_MODES:
        raise ValueError(f"Unsupported relabel_mode: {relabel_mode}")

    if confirm_label not in (None, 0, 1):
        raise ValueError("A confirmation must be binary")
    _validate_replay_records(records, replay_buf, min_buf_idx)

    if relabel_mode == "future_only":
        return {
            "revoked": 0,
            "restored": 0,
            "revoked_eps": [],
            "restored_eps": [],
        }

    revoked = 0
    restored = 0
    revoked_eps: list[int] = []
    restored_eps: list[int] = []

    for rec in records:
        term_idx = replay_buf.terminal_index(rec.buf_idx)
        old_r = int(round(float(replay_buf.rewards[term_idx].item())))

        if rec.confirmed is not None:
            new_r = int(rec.confirmed)
        elif relabel_mode == "confirmed_only":
            new_r = old_r
        else:
            new_r = int(ver.predict_online(rec.feat, rec.score, cutoff)[0])
            # A directional update may only flip toward the explicit Y/N.
            # The source of any action, including the final one, is irrelevant.
            if relabel_mode == "directional" and confirm_label is not None and new_r != confirm_label:
                new_r = old_r

        if new_r != old_r:
            replay_buf.relabel_terminal(rec.buf_idx, float(new_r))
            if old_r == 1 and new_r == 0:
                revoked += 1
                revoked_eps.append(rec.ep)
            elif old_r == 0 and new_r == 1:
                restored += 1
                restored_eps.append(rec.ep)

    return {
        "revoked": revoked,
        "restored": restored,
        "revoked_eps": revoked_eps,
        "restored_eps": restored_eps,
    }


def _pick_max_dict(
    items: Sequence[dict[str, Any]],
    key_fns: Sequence[Any],
    rng: np.random.Generator,
    tol: float = 1e-10,
) -> dict[str, Any]:
    pool = list(items)
    for fn in key_fns:
        vals = np.array([float(fn(c)) for c in pool], dtype=np.float64)
        mx = float(vals.max())
        pool = [c for c, v in zip(pool, vals, strict=True) if v >= mx - tol]
        if len(pool) == 1:
            return pool[0]
    return pool[int(rng.integers(len(pool)))]


class BidirectionalAuditController:
    """Unified bidirectional active verifier supporting periodic ranking and risk-gated auditing."""

    def __init__(
        self,
        *,
        strategy: str = "error_risk_gated",
        max_queries: int = 8,
        window_size: int = 10,
        audit_interval: int = 10,
        min_gap: int = 5,
        risk_threshold: float = 0.35,
        relabel_mode: str = "directional",
        include_intervened: bool = True,
        seed: int = 0,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unsupported strategy: {strategy}. Expected one of {STRATEGIES}")
        if relabel_mode not in RELABEL_MODES:
            raise ValueError(f"Unsupported relabel_mode: {relabel_mode}")
        if max_queries < 0 or window_size <= 0 or audit_interval <= 0 or min_gap <= 0:
            raise ValueError("Invalid budget, window_size, audit_interval, or min_gap")
        if not 0 <= risk_threshold <= 1:
            raise ValueError("risk_threshold must be in [0,1]")
        self.include_intervened = bool(include_intervened)
        self.strategy = str(strategy)
        self.max_queries = int(max_queries)
        self.window_size = int(window_size)
        self.audit_interval = int(audit_interval)
        self.min_gap = int(min_gap)
        self.risk_threshold = float(risk_threshold)
        self.relabel_mode = str(relabel_mode)
        self.rng = np.random.default_rng(int(seed))
        self.used = 0
        self.scheduled_slots = 0
        self.pending_slots = 0
        self.last_query_ep = -10**9
        self.events: list[dict[str, Any]] = []

    def on_episode(self, ep: int, prefix: int) -> None:
        """Unlock one budget slot at each periodic checkpoint (fixed-timing baselines only)."""
        if self.strategy in GATED:
            return
        if ep > prefix and (ep - prefix) % self.audit_interval == 0 and self.scheduled_slots < self.max_queries:
            self.scheduled_slots += 1
            self.pending_slots += 1

    def can_query(self, current_ep: int | None = None) -> bool:
        if self.used >= self.max_queries:
            return False
        if self.strategy in GATED:
            if current_ep is None:
                return True
            return (int(current_ep) - self.last_query_ep) >= self.min_gap
        return self.pending_slots > 0

    def select(
        self,
        ver: DualSpeedCoVeR,
        cutoff: float,
        records: Sequence[OnlineEpisodeRecord],
        *,
        current_ep: int | None = None,
    ) -> tuple[OnlineEpisodeRecord, str, str, dict[str, Any]] | None:
        """Select one unaudited candidate from the latest window without reading truth."""
        ep_now = int(records[-1].ep) if (current_ep is None and records) else current_ep
        if not self.can_query(ep_now):
            return None

        eligible_cands = score_audit_candidates(
            ver, cutoff, records, window_size=self.window_size, include_intervened=self.include_intervened
        )
        if not eligible_cands:
            return None

        n_fp = sum(1 for c in eligible_cands if c["channel"] == "fp")
        n_fn = sum(1 for c in eligible_cands if c["channel"] == "fn")

        if self.strategy == "bidir_random":
            chosen = eligible_cands[int(self.rng.integers(len(eligible_cands)))]
            channel = str(chosen["channel"])
            trigger_mode = f"random_{channel}"
        elif self.strategy == "novelty_rank":
            chosen = _pick_max_dict(eligible_cands, (lambda c: c["novelty"],), self.rng)
            channel = str(chosen["channel"])
            trigger_mode = f"novelty_{channel}"
        elif self.strategy == "error_risk_rank":
            chosen = _pick_max_dict(
                eligible_cands,
                (lambda c: c["error_risk"], lambda c: c["novelty"]),
                self.rng,
            )
            channel = str(chosen["channel"])
            trigger_mode = f"error_risk_{channel}"
        else:
            eligible = [c for c in eligible_cands if c["error_risk"] >= self.risk_threshold]
            if not eligible:
                return None
            if self.strategy == "cf_gain_gated":
                w = self.window_size
                # Only autonomous rollouts measure policy progress. Any episode can be audited.
                auto = [r for r in records if not r.intervened]
                if len(auto) >= 2 * w:
                    old, new = auto[-2*w:-w], auto[-w:]
                    for c in eligible:
                        c.update(counterfactual_gain(ver, cutoff, old, new, c["rec"]))
            chosen = _pick_max_dict(
                eligible, (lambda c: c.get("expected_gain_loss", 0.0),
                           lambda c: c["error_risk"], lambda c: c["novelty"]), self.rng
            )
            channel = str(chosen["channel"])
            trigger_mode = f"{self.strategy}_{channel}"

        diag = {
            "n_fp_cands": int(n_fp),
            "n_fn_cands": int(n_fn),
            "cand_error_risk": float(chosen["error_risk"]),
            "cand_p1": float(chosen["p1"]),
            "cand_p0": float(chosen["p0"]),
            "novelty": float(chosen["novelty"]),
            "risk_threshold": float(self.risk_threshold),
        }
        if self.strategy == "cf_gain_gated":
            diag["cf_ready"] = "gain_before" in chosen
            diag["cf_candidates"] = len(eligible)
            for k in ("gain_before", "drop_if_no", "drop_if_yes", "expected_gain_loss"):
                diag[k] = chosen.get(k)
        return chosen["rec"], trigger_mode, channel, diag

    def confirm_and_relabel(
        self,
        ep: int,
        ver: DualSpeedCoVeR,
        cutoff: float,
        records: Sequence[OnlineEpisodeRecord],
        chosen_rec: OnlineEpisodeRecord,
        trigger_mode: str,
        channel: str,
        diag: dict[str, Any],
        truth: int,
        replay_buf: Any,
        *,
        min_buf_idx: int = 0,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Record human/simulator confirmation, update verifier, and apply unified safe relabeling."""
        if truth not in (0, 1):
            raise ValueError("A confirmation must be binary")
        if chosen_rec.confirmed is not None or not any(rec is chosen_rec for rec in records):
            raise ValueError("Expected an unconfirmed record from the current replay")
        if not self.can_query(ep):
            raise ValueError("No query available at this episode")
        _validate_replay_records(records, replay_buf, min_buf_idx)

        if self.strategy not in GATED:
            self.pending_slots = max(0, self.pending_slots - 1)
        self.used += 1
        self.last_query_ep = int(ep)

        lbl = int(truth)
        chosen_rec.confirmed = lbl
        chosen_rec.queried_at_ep = int(ep)
        chosen_rec.trigger_mode = str(trigger_mode)

        _add_observation(ver, cutoff, chosen_rec, lbl)

        relabel_stats = relabel_online_replay(
            ver,
            cutoff,
            records,
            replay_buf,
            min_buf_idx=min_buf_idx,
            relabel_mode=self.relabel_mode,
            confirm_label=lbl,
        )
        was_error_fixed = bool((channel == "fp" and lbl == 0) or (channel == "fn" and lbl == 1))
        event = {
            "at_ep": int(ep),
            "queried_ep": int(chosen_rec.ep),
            "buf_idx": int(chosen_rec.buf_idx),
            "intervened": bool(chosen_rec.intervened),
            "channel": str(channel),
            "trigger_mode": str(trigger_mode),
            "label": lbl,
            "raw": int(chosen_rec.raw),
            "was_error_fixed": was_error_fixed,
            **diag,
            "relabel_mode": self.relabel_mode,
            "retro_revoked": int(relabel_stats["revoked"]),
            "retro_restored": int(relabel_stats["restored"]),
            "retro_revoked_eps": list(relabel_stats["revoked_eps"]),
            "retro_restored_eps": list(relabel_stats["restored_eps"]),
            "q_conf_after": float(ver.conformal_threshold(alpha=alpha)),
            "nov_thr_after": float(ver.effective_novelty_threshold(use_pos_min=not ver.neg_proximity_revoke)),
        }
        self.events.append(event)
        return event
