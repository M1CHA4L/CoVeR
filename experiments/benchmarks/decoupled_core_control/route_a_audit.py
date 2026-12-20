"""Route A protocol: conservative history purge + positive-only armed online audit."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

INITIAL8 = "purge_initial8"
ZERO_FUTURE = "purge_zero_future"
ONLINE_DIRECT = "purge_online_direct"
ONLINE_RELABEL = "purge_online_relabel"
HYBRID_RELABEL = "purge_hybrid_relabel"
ZERO_ALL_ONLINE = "purge_zero_all_online"
ZERO_FUTURE_RANDOM = "purge_zero_future_random"

ARMS = (INITIAL8, ZERO_FUTURE, ONLINE_DIRECT, ONLINE_RELABEL, HYBRID_RELABEL)
ZERO_CONTROL_ARMS = (ZERO_ALL_ONLINE, ZERO_FUTURE_RANDOM)
ALL_ARMS = (*ARMS, *ZERO_CONTROL_ARMS)
RELABEL_ARMS = (ONLINE_RELABEL, HYBRID_RELABEL)

# Armed earliest recovery episodes for 0..3 online confirmations (55-episode horizon).
_SLOTS: tuple[tuple[int, ...], ...] = ((), (12,), (6, 22), (4, 16, 32))
DEFAULT_MIN_GAP = 8


def armed_schedule(q: int, length: int) -> tuple[tuple[int, ...], int]:
    """Return earliest-allowed recovery episodes and minimum gap for ``q`` online slots."""
    if not 0 <= int(q) < len(_SLOTS):
        raise ValueError(f"Unsupported online budget q={q!r}; expected 0..{len(_SLOTS) - 1}")
    if int(length) < 1:
        raise ValueError(f"Invalid recovery horizon length={length!r}")
    q_i = int(q)
    n = int(length)
    if q_i == 0:
        return (), DEFAULT_MIN_GAP
    if n >= 40:
        return _SLOTS[q_i], DEFAULT_MIN_GAP
    # Scale proportionally for short unit-test horizons while remaining monotonic in [1, n].
    scaled: list[int] = []
    prev = 0
    for t in _SLOTS[q_i]:
        val = max(prev + 1, min(n, int(round(t * n / 55.0))))
        scaled.append(min(n, val))
        prev = scaled[-1]
    min_gap = min(DEFAULT_MIN_GAP, max(1, n // 6))
    return tuple(scaled), min_gap


def split_budget(arm: str, extra_history_order: list[int]) -> tuple[list[int], int]:
    """Split matched extra budget between upfront history confirmations and online recovery."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown Route A arm {arm!r}")
    extra = list(extra_history_order)
    if arm in (INITIAL8, ZERO_ALL_ONLINE):
        return [], 0
    if arm in (ZERO_FUTURE, ZERO_FUTURE_RANDOM, ONLINE_DIRECT, ONLINE_RELABEL):
        return [], len(extra)
    # HYBRID_RELABEL: sharpen initial head with 1 upfront history query when >=2 extra queries exist.
    if len(extra) >= 2:
        return extra[:1], len(extra) - 1
    return [], len(extra)


def purged_history_rewards(n_episodes: int, reviewed: dict[int, int]) -> list[int]:
    """Conservative history purge: keep confirmed answers, zero every unconfirmed old episode."""
    return [int(reviewed[ep]) if ep in reviewed else 0 for ep in range(1, int(n_episodes) + 1)]


@dataclass
class OnlineRow:
    episode: int
    index: int
    feature: Any
    score: float
    reward: int
    candidate_positive: bool


def should_query(
    rec_ep: int,
    slots: tuple[int, ...],
    used: int,
    last_rec_ep: int,
    min_gap: int,
    rows: list[OnlineRow],
    reviewed: set[int],
) -> bool:
    """Fire only when a slot is armed, cooldown elapsed, and an unreviewed positive exists."""
    if used >= len(slots):
        return False
    if int(rec_ep) < int(slots[used]):
        return False
    if int(rec_ep) - int(last_rec_ep) < int(min_gap):
        return False
    return any(r.episode not in reviewed and r.candidate_positive for r in rows)


def choose_positive(
    rows: list[OnlineRow],
    reviewed: set[int],
    novelty_fn,
) -> tuple[OnlineRow, list[dict[str, Any]]]:
    """Rank unreviewed positive candidates by descending kernel novelty (ties -> earliest episode)."""
    candidates = [r for r in rows if r.episode not in reviewed and r.candidate_positive]
    if not candidates:
        raise ValueError("No unreviewed positive candidate available")
    pool = [{"episode": r.episode, "novelty": float(novelty_fn(r.feature))} for r in candidates]
    if any(not math.isfinite(item["novelty"]) for item in pool):
        raise ValueError("Invalid non-finite novelty score")
    pool.sort(key=lambda item: (-item["novelty"], item["episode"]))
    winner_ep = pool[0]["episode"]
    winner = next(r for r in candidates if r.episode == winner_ep)
    return winner, pool


def choose_random_episode(
    rows: list[OnlineRow],
    reviewed: set[int],
    rng,
) -> tuple[OnlineRow, list[dict[str, Any]]]:
    """Select one unreviewed recovery episode uniformly at random (no VLM/CoVeR filter)."""
    candidates = [r for r in rows if r.episode not in reviewed]
    if not candidates:
        raise ValueError("No unreviewed recovery episode available")
    idx = int(rng.integers(len(candidates)))
    winner = candidates[idx]
    pool = [{"episode": r.episode, "novelty": 0.0} for r in candidates]
    return winner, pool


def apply_confirmation(
    verifier,
    raw_threshold: float,
    rows: list[OnlineRow],
    reviewed: set[int],
    selected: OnlineRow,
    label: int,
    *,
    propagate: bool,
    zero_future: bool,
) -> tuple[list[dict[str, int]], float, float]:
    """Add online confirmation to verifier and apply direct (+ optional retroactive) replay edits."""
    from cover.online_head_verify import vlm_prior_from_score

    if selected.episode in reviewed or label not in (0, 1):
        raise ValueError("Invalid or duplicate online confirmation")

    raw = selected.score > raw_threshold
    verifier.add_label(
        selected.feature,
        int(label),
        hard=(raw != bool(label)),
        vlm_prior=vlm_prior_from_score(selected.score, raw_threshold, scale=verifier.prior_scale),
        vlm_positive=raw,
        is_anchor=False,
    )
    cutoff = float(verifier.conformal_threshold(alpha=0.05))
    radius = float(verifier.effective_novelty_threshold())

    def keep(row: OnlineRow) -> bool:
        if verifier.head.alphas is None:
            return row.score > raw_threshold
        mu, sd, nov = verifier.head.predict(row.feature)
        return (mu - verifier.lcb_beta * sd) > cutoff and nov <= radius

    edits: list[dict[str, int]] = []
    for row in rows:
        if row.episode in reviewed:
            continue
        if row.episode == selected.episode:
            new = int(label)
        elif propagate and (not zero_future) and row.reward == 1:
            new = int(keep(row))
        else:
            continue
        if new != row.reward:
            edits.append({"episode": int(row.episode), "before": int(row.reward), "after": int(new)})
            row.reward = new
    reviewed.add(selected.episode)
    return edits, cutoff, radius
