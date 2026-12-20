"""Ungated one-label comparisons. Ranking has access to features and scores only.

For IDRL-style selection the policies are fixed and the binary label is
approximated by a noisy observation of a Gaussian process. Use CoVeR's
linear novelty kernel and noise, with equal prior treatment of all arms.
"""
from __future__ import annotations

import numpy as np

from cover import bidirectional_audit as ba
from cover.online_head_verify import vlm_prior_from_score

METHODS = ("random", "vice", "risk", "idrl", "shift", "cf")


def records(features, scores, cutoff):
    if not np.isfinite(features).all() or not np.isfinite(scores).all() or not np.isfinite(cutoff):
        raise ValueError("Nonfinite observation")
    result = []
    for i, (feat, score) in enumerate(zip(features, scores, strict=True)):
        raw = int(score > cutoff)
        result.append(ba.OnlineEpisodeRecord(i+1, i, feat, score, raw, raw, raw, "probe"))
    return result


def predict(ver, cutoff, rows):
    return np.array([ver.predict_online(r.feat, r.score, cutoff)[0] for r in rows], dtype=int)


def gain(ver, cutoff, old, new):
    if not old or len(old) != len(new):
        raise ValueError("Expected two equal nonempty windows")
    return float((predict(ver, cutoff, new).sum() - predict(ver, cutoff, old).sum()) / len(old))


def information(cov, noise):
    """Gaussian mutual information between the latent mean gap and each new label."""
    n = len(cov) // 2
    if not n or cov.shape != (2*n, 2*n) or not noise > 0.:
        raise ValueError("Invalid posterior covariance or noise")
    weights = np.repeat([-1./n, 1./n], n)
    cov_gap = cov @ weights
    var_gap = float(weights @ cov_gap)
    if var_gap <= 1e-12:
        return np.zeros(n)
    rho_sq = cov_gap[n:]**2 / (var_gap * (np.diag(cov)[n:] + noise))
    return -.5 * np.log1p(-np.clip(rho_sq, 0., 1.-1e-12))


def positive_shift(x, predicted):
    """Change in local rewarded mass; use one median bandwidth for both windows."""
    n = len(x)//2
    dist = np.maximum(0., np.sum(x*x, axis=1)[:, None] + np.sum(x*x, axis=1) - 2*(x @ x.T))
    pairs = dist[np.triu_indices(len(x), 1)]
    nz = pairs[pairs > 1e-12]
    width = max(1e-12, float(np.median(nz))) if nz.size else 1.
    kernel = np.exp(-dist[n:] / width)
    pred = np.asarray(predicted)
    delta = (kernel[:, n:] @ pred[n:] - kernel[:, :n] @ pred[:n]) / n
    return pred[n:] * np.maximum(0., delta)


def rank(ver, cutoff, old, new):
    """Score EVERY current observation, including confident positives and negatives."""
    if not old or len(old) != len(new) or ver.head.kernel != "linear":
        raise ValueError("Need paired windows and the linear CoVeR head")
    if any(r.confirmed is not None or r.intervened for r in old+new):
        raise ValueError("Expected unaudited autonomous observations")
    x = np.stack([r.feat for r in old+new]).astype(float)
    labels = predict(ver, cutoff, old+new)
    p = np.array([ba.calibrated_pos_prob(
        ver, r.feat, prior=vlm_prior_from_score(r.score, cutoff, scale=ver.prior_scale))
        for r in new])
    shift = positive_shift(x, labels)
    noise = ver.head.novelty_lam
    cov = x @ x.T + 1.
    if ver.head.E is not None:
        # Condition on all labels already available, without using probe truths.
        e = ver.head.E.astype(float)
        cross = x @ e.T + 1.
        cov -= cross @ np.linalg.solve(e @ e.T + 1. + noise*np.eye(len(e)), cross.T)
    info = information(cov, noise)
    n = len(new)
    cf = np.zeros(n)
    if labels[n:].sum() > labels[:n].sum():
        for i, rec in enumerate(new):
            cf[i] = ba.counterfactual_gain(ver, cutoff, old, new, rec)["expected_gain_loss"]
    return dict(vice=p, risk=np.where(labels[n:], 1.-p, p), idrl=info, shift=shift, cf=cf)


def select(method, scores, seed):
    """Use a common random priority for ties. CF retains the original risk fallback."""
    n = len(scores["risk"])
    order = np.random.default_rng(seed).permutation(n)
    if method == "random":
        return int(order[0])
    if method not in METHODS or not np.isfinite(scores[method]).all():
        raise ValueError("Unknown rule or nonfinite scores")
    idx = order[scores[method][order] == np.max(scores[method])]
    if method == "cf":
        return int(idx[np.argmax(scores["risk"][idx])])
    return int(idx[0])
