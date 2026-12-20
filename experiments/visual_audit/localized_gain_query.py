"""Generalized one-label audit ranking for localized & global CoVeR heads.

Supports:
  - random    : uniform random tie-break baseline
  - risk      : Error Risk (predicted label error probability p0/p1)
  - idrl      : Gaussian-process mutual information on the policy mean gap under the head's exact PSD kernel
  - cf        : original absolute expected positive-gain loss (clamped at 0)
  - fragility : anchor-preserving relative gain fragility + bidirectional virtual gain sensitivity

All scoring functions read features and VLM scores ONLY — never simulator truths —
and never mutate the live verifier head or its RNG.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Sequence

import numpy as np

from cover import bidirectional_audit as ba
from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score

METHODS: tuple[str, ...] = ("random", "risk", "idrl", "cf", "fragility")


def records(features: np.ndarray, scores: Sequence[float], cutoff: float) -> list[ba.OnlineEpisodeRecord]:
    feats = np.asarray(features, dtype=np.float32)
    sc = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(feats).all() or not np.isfinite(sc).all() or not np.isfinite(cutoff):
        raise ValueError("Nonfinite observation")
    out: list[ba.OnlineEpisodeRecord] = []
    for i, (feat, score) in enumerate(zip(feats, sc, strict=True)):
        raw = int(float(score) > float(cutoff))
        out.append(ba.OnlineEpisodeRecord(i + 1, i, feat, float(score), raw, raw, raw, "probe"))
    return out


def predict(ver: DualSpeedCoVeR, cutoff: float, rows: Sequence[ba.OnlineEpisodeRecord]) -> np.ndarray:
    return np.array([ver.predict_online(r.feat, r.score, cutoff)[0] for r in rows], dtype=int)


def gain(ver: DualSpeedCoVeR, cutoff: float, old: Sequence[ba.OnlineEpisodeRecord], new: Sequence[ba.OnlineEpisodeRecord]) -> float:
    if not old or len(old) != len(new):
        raise ValueError("Expected two equal nonempty windows")
    return float((predict(ver, cutoff, new).sum() - predict(ver, cutoff, old).sum()) / len(old))


def information(cov: np.ndarray, noise: float) -> np.ndarray:
    """Gaussian mutual information between the latent mean gap and each new label."""
    n = len(cov) // 2
    if not n or cov.shape != (2 * n, 2 * n) or not noise > 0.0:
        raise ValueError("Invalid posterior covariance or noise")
    weights = np.repeat([-1.0 / n, 1.0 / n], n)
    cov_gap = cov @ weights
    var_gap = float(weights @ cov_gap)
    if var_gap <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    denom = var_gap * (np.maximum(0.0, np.diag(cov)[n:]) + float(noise))
    rho_sq = (cov_gap[n:] ** 2) / np.maximum(1e-18, denom)
    return -0.5 * np.log1p(-np.clip(rho_sq, 0.0, 1.0 - 1e-12))


def boundary_information(
    cov: np.ndarray,
    noise: float,
    p_old: Sequence[float],
    p_new: Sequence[float],
) -> np.ndarray:
    """GP mutual information on the Bernoulli decision-boundary-weighted policy gap."""
    n = len(cov) // 2
    if not n or cov.shape != (2 * n, 2 * n) or not noise > 0.0:
        raise ValueError("Invalid posterior covariance or noise")
    po = np.clip(np.asarray(p_old, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    pn = np.clip(np.asarray(p_new, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    if po.shape != (n,) or pn.shape != (n,):
        raise ValueError("p_old and p_new must each have length n")
    b_old = np.sqrt(po * (1.0 - po))
    b_new = np.sqrt(pn * (1.0 - pn))
    w_bnd = np.concatenate([-b_old / float(n), b_new / float(n)])
    cov_gap = cov @ w_bnd
    var_gap = float(w_bnd @ cov_gap)
    if var_gap <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    denom = var_gap * (np.maximum(0.0, np.diag(cov)[n:]) + float(noise))
    rho_sq = (cov_gap[n:] ** 2) / np.maximum(1e-18, denom)
    return -0.5 * np.log1p(-np.clip(rho_sq, 0.0, 1.0 - 1e-12))


def kernel_posterior_cov(ver: DualSpeedCoVeR, rows: Sequence[ba.OnlineEpisodeRecord]) -> np.ndarray:
    """Posterior GP covariance over `rows` under `ver.head`'s exact PSD kernel conditioned on `ver.head.E`."""
    x = np.stack([r.feat for r in rows]).astype(np.float64)
    cov = ver.head.kernel_eval(x)
    if ver.head.E is not None and ver.head.novelty_inv is not None:
        cross = ver.head.kernel_eval(x, ver.head.E)
        cov = cov - cross @ ver.head.novelty_inv @ cross.T
        cov = 0.5 * (cov + cov.T)
    return cov


def fragility_analysis(
    ver: DualSpeedCoVeR,
    cutoff: float,
    old: Sequence[ba.OnlineEpisodeRecord],
    new: Sequence[ba.OnlineEpisodeRecord],
    candidate: ba.OnlineEpisodeRecord,
) -> dict[str, float]:
    """Compute anchor-preserving relative gain fragility and bidirectional sensitivity without mutating `ver`."""
    if not old or len(old) != len(new):
        raise ValueError("Need two equal nonempty windows")
    n = float(len(old))
    old_rate_0 = float(predict(ver, cutoff, old).sum() / n)
    new_rate_0 = float(predict(ver, cutoff, new).sum() / n)
    gain_before = new_rate_0 - old_rate_0

    old_rates: list[float] = []
    new_rates: list[float] = []
    gains: list[float] = []
    for label in (0, 1):
        virtual = deepcopy(ver)
        ba._add_observation(virtual, cutoff, candidate, label)
        ro = float(predict(virtual, cutoff, old).sum() / n)
        rn = float(predict(virtual, cutoff, new).sum() / n)
        old_rates.append(ro)
        new_rates.append(rn)
        gains.append(rn - ro)

    prior = vlm_prior_from_score(candidate.score, cutoff, scale=ver.prior_scale)
    p1 = ba.calibrated_pos_prob(ver, candidate.feat, prior=prior)
    p0 = 1.0 - p1

    collateral_old_loss = max(0.0, old_rate_0 - old_rates[0])

    # Original absolute clamped drop (for cf / cf_fraction)
    raw_elim_0 = max(0.0, gain_before - max(0.0, gains[0])) if gain_before > 1e-9 else 0.0
    raw_elim_1 = max(0.0, gain_before - max(0.0, gains[1])) if gain_before > 1e-9 else 0.0
    expected_gain_loss = p0 * raw_elim_0 + p1 * raw_elim_1

    # Signed downward correction (rewards genuine reversal gains[y] < 0 up to -|gain_before|)
    if gain_before > 1e-9:
        signed_drop_0 = max(0.0, gain_before - max(-abs(gain_before), gains[0]))
        signed_drop_1 = max(0.0, gain_before - max(-abs(gain_before), gains[1]))
        net_anchor_drop_0 = max(0.0, signed_drop_0 - 0.5 * collateral_old_loss)
        expected_elim_ratio = expected_gain_loss / gain_before
        worst_no_elim_ratio = raw_elim_0 / gain_before
        anchor_safe_fragility = (p0 * net_anchor_drop_0 + p1 * signed_drop_1) / gain_before
    else:
        signed_drop_0 = 0.0
        signed_drop_1 = 0.0
        expected_elim_ratio = 0.0
        worst_no_elim_ratio = 0.0
        anchor_safe_fragility = 0.0

    # Bidirectional expected gain shift (active even when gain_before <= 0)
    expected_gain_shift = p0 * abs(gains[0] - gain_before) + p1 * abs(gains[1] - gain_before)

    return {
        "old_rate_before": old_rate_0,
        "new_rate_before": new_rate_0,
        "gain_before": gain_before,
        "gain_if_no": gains[0],
        "gain_if_yes": gains[1],
        "collateral_old_loss": collateral_old_loss,
        "expected_gain_loss": expected_gain_loss,
        "expected_elim_ratio": expected_elim_ratio,
        "worst_no_elim_ratio": worst_no_elim_ratio,
        "anchor_safe_fragility": anchor_safe_fragility,
        "expected_gain_shift": expected_gain_shift,
    }


def rank(
    ver: DualSpeedCoVeR,
    cutoff: float,
    old: Sequence[ba.OnlineEpisodeRecord],
    new: Sequence[ba.OnlineEpisodeRecord],
) -> dict[str, Any]:
    """Score every candidate in `new` for all selector rules without reading truth or mutating `ver`."""
    if not old or len(old) != len(new):
        raise ValueError("Need two equal nonempty windows")
    if any(r.confirmed is not None or r.intervened for r in [*old, *new]):
        raise ValueError("Expected unaudited autonomous observations")

    n = len(new)
    old_preds = predict(ver, cutoff, old)
    new_preds = predict(ver, cutoff, new)
    gain_before = float((new_preds.sum() - old_preds.sum()) / n)

    p_old = np.array(
        [
            ba.calibrated_pos_prob(
                ver, r.feat, prior=vlm_prior_from_score(r.score, cutoff, scale=ver.prior_scale)
            )
            for r in old
        ],
        dtype=np.float64,
    )
    p = np.array(
        [
            ba.calibrated_pos_prob(
                ver, r.feat, prior=vlm_prior_from_score(r.score, cutoff, scale=ver.prior_scale)
            )
            for r in new
        ],
        dtype=np.float64,
    )
    risk = np.where(new_preds == 1, 1.0 - p, p)

    cov = kernel_posterior_cov(ver, [*old, *new])
    info = information(cov, float(ver.head.novelty_lam))
    bnd_info = boundary_information(cov, float(ver.head.novelty_lam), p_old, p)
    max_bnd = float(np.max(bnd_info)) if bnd_info.size else 0.0
    norm_bnd = bnd_info / max(1e-8, max_bnd) if max_bnd > 1e-12 else np.zeros_like(bnd_info)

    cf = np.zeros(n, dtype=np.float64)
    elim_ratio = np.zeros(n, dtype=np.float64)
    worst_no_ratio = np.zeros(n, dtype=np.float64)
    anchor_frag = np.zeros(n, dtype=np.float64)
    gain_shift = np.zeros(n, dtype=np.float64)
    collateral = np.zeros(n, dtype=np.float64)

    for i, rec in enumerate(new):
        fa = fragility_analysis(ver, cutoff, old, new, rec)
        cf[i] = fa["expected_gain_loss"]
        elim_ratio[i] = fa["expected_elim_ratio"]
        worst_no_ratio[i] = fa["worst_no_elim_ratio"]
        anchor_frag[i] = fa["anchor_safe_fragility"]
        gain_shift[i] = fa["expected_gain_shift"]
        collateral[i] = fa["collateral_old_loss"]

    if gain_before > 1e-9:
        fragility = norm_bnd * (0.5 + risk) + 0.35 * anchor_frag + 0.15 * gain_shift
    else:
        fragility = norm_bnd * (0.5 + risk) + 0.20 * gain_shift

    return {
        "vice": p,
        "risk": risk,
        "idrl": info,
        "bnd_info": bnd_info,
        "cf": cf,
        "fragility": fragility,
        "expected_elim_ratio": elim_ratio,
        "worst_no_elim_ratio": worst_no_ratio,
        "anchor_safe_fragility": anchor_frag,
        "expected_gain_shift": gain_shift,
        "collateral_old_loss": collateral,
        "gain_before": gain_before,
        "panel_fragility_anchor": float(np.max(anchor_frag)) if n else 0.0,
        "panel_fragility_ratio": float(np.max(elim_ratio)) if n else 0.0,
        "panel_fragility_worst_no": float(np.max(worst_no_ratio)) if n else 0.0,
    }


def select(method: str, scores: dict[str, Any], seed: int) -> int:
    """Select one candidate index using a shared random tie-breaker."""
    n = len(scores["risk"])
    order = np.random.default_rng(int(seed)).permutation(n)
    if method == "random":
        return int(order[0])
    if method not in METHODS and method != "vice":
        raise ValueError(f"Unknown method: {method}")
    vals = np.asarray(scores[method], dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError(f"Nonfinite scores for {method}")
    mx = float(np.max(vals))
    idx = order[vals[order] >= mx - 1e-12]
    if method == "cf":
        return int(idx[int(np.argmax(scores["risk"][idx]))])
    return int(idx[0])
