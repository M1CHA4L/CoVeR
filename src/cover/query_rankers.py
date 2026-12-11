"""Controlled candidate-ranking strategies for fixed-budget confirmation ablations."""

from collections.abc import Sequence

import numpy as np

from cover.online_head_verify import DualSpeedCoVeR
from cover.ood_ppl import OODPerplexityGate

RANKERS = ("random", "raw_vlm_ppl", "visual_novelty", "ood_ppl", "ood_ppl_fused")


def rank_candidate_score(
    ranker: str,
    verifier: DualSpeedCoVeR,
    feat: np.ndarray,
    score: float,
    threshold: float,
    z_diff: float,
    *,
    ood_lambda: float = 4.0,
    rng: np.random.Generator | None = None,
) -> float:
    """Return scalar confirmation priority (higher = selected first) without perplexity saturation ties."""
    if ranker == "random":
        if rng is None:
            raise ValueError("rng must be provided for random ranker")
        return float(rng.random())
    if ranker == "raw_vlm_ppl":
        return -abs(float(z_diff))
    if ranker == "visual_novelty":
        return float(verifier.head.predict(feat)[2])
    if ranker == "ood_ppl":
        nov = float(verifier.head.predict(feat)[2])
        nov_thr = float(verifier.effective_novelty_threshold())
        d_norm = max(0.0, nov / max(nov_thr, 1e-6))
        temp = 1.0 + float(ood_lambda) * d_norm
        return -abs(float(z_diff)) / max(temp, 1e-6)
    if ranker == "ood_ppl_fused":
        gate = OODPerplexityGate(
            ood_lambda=float(ood_lambda),
            use_ood=True,
            use_relevance_gate=False,
            fuse_head=True,
            dynamic_tau=False,
        )
        eff_margin = gate.evaluate(verifier, feat, float(score), float(threshold), float(z_diff))["eff_margin"]
        return -float(eff_margin)
    raise ValueError(f"Unsupported ranker: {ranker}")


def select_next_candidate(
    ranker: str,
    verifier: DualSpeedCoVeR,
    candidates: Sequence[dict],
    *,
    threshold: float,
    ood_lambda: float = 4.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """Select the next unconfirmed candidate dict maximizing `rank_candidate_score`."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if ranker == "random":
        if rng is None:
            raise ValueError("rng must be provided for random ranker")
        idx = int(rng.integers(0, len(candidates)))
        return candidates[idx]
    best_item = None
    best_score = -float("inf")
    for item in candidates:
        sc = rank_candidate_score(
            ranker,
            verifier,
            item["feat"],
            float(item["score"]),
            float(threshold),
            float(item["z_diff"]),
            ood_lambda=ood_lambda,
            rng=rng,
        )
        if sc > best_score:
            best_score = sc
            best_item = item
    assert best_item is not None
    return best_item
