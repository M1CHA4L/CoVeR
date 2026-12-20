"""Delayed confirmations for the fixed-horizon comparison. No simulator outcomes in the ranker."""
import math
from dataclasses import dataclass

DIRECT, RELABEL = ARMS = ("staged_direct", "staged_relabel")
VETO = "posthoc_skip_one_tp"  # Never included in matched training.
_TIMES = ((), (25,), (15, 35), (10, 25, 40))


def schedule(q, length):
    if not 0 <= q < len(_TIMES) or any(t > length for t in _TIMES[q]):
        raise ValueError("Invalid count or insufficient recovery horizon for delayed confirmations")
    return _TIMES[q]


@dataclass
class Row:
    episode: int
    index: int
    feature: object
    score: float
    reward: int  # Current replay label. The immutable issued reward lives in eval_records.


def choose(rows, reviewed, novelty):
    remaining = [r for r in rows if r.episode not in reviewed]
    if not remaining:
        raise ValueError("No unreviewed recovery episode")
    candidates = [r for r in remaining if r.reward] or remaining
    pool = [{"episode": r.episode, "novelty": float(novelty(r.feature))} for r in candidates]
    if any(not math.isfinite(x["novelty"]) for x in pool):
        raise ValueError("Invalid novelty")
    pool.sort(key=lambda x: (-x["novelty"], x["episode"]))
    return next(r for r in candidates if r.episode == pool[0]["episode"]), pool


def update(rows, reviewed, episode, label, propagate, keep):
    """Lock reviewed outcomes. Only direct confirmation can restore a zero."""
    if episode in reviewed or label not in (0, 1) or not any(r.episode == episode for r in rows):
        raise ValueError("Invalid or duplicate confirmation")
    changes = []
    for row in rows:
        if row.episode in reviewed:
            continue
        if row.episode == episode:
            new = label
        elif propagate and row.reward:
            new = int(keep(row))
        else:
            continue
        if new != row.reward:
            changes.append(dict(episode=row.episode, before=row.reward, after=new))
            row.reward = new
    return changes


def confirm(verifier, raw_threshold, rows, reviewed, selected, label, propagate):
    from cover.online_head_verify import vlm_prior_from_score

    raw = selected.score > raw_threshold
    verifier.add_label(selected.feature, label, hard=(raw != label),
                       vlm_prior=vlm_prior_from_score(selected.score, raw_threshold, scale=verifier.prior_scale),
                       vlm_positive=raw, is_anchor=False)
    cutoff = float(verifier.conformal_threshold(alpha=0.05))
    radius = float(verifier.effective_novelty_threshold())

    def keep(row):
        if verifier.head.alphas is None:
            return row.score > raw_threshold
        mu, sd, nov = verifier.head.predict(row.feature)
        return mu - verifier.lcb_beta * sd > cutoff and nov <= radius

    changes = update(rows, reviewed, selected.episode, label, propagate, keep)
    reviewed.add(selected.episode)
    return changes, cutoff, radius


def skip_once(rows, edits, winner, protected):
    """Sensitivity study only. Cancel one automatic deletion without adding a label to the head."""
    match = [e for e in edits if e["episode"] == protected]
    if winner == protected or match != [dict(episode=protected,before=1,after=0)]:
        raise ValueError("Expected one indirect deletion at this intervention")
    row = next(r for r in rows if r.episode == protected)
    row.reward = 1
    return [e for e in edits if e["episode"] != protected]
