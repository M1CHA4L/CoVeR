"""Blind scoring at a frozen SAC fork and budget-matched historical replay."""
from dataclasses import dataclass

import numpy as np
import torch

from cover.conformal_purify import ConformalPurifier
from cover.online_head_verify import vlm_prior_from_score
from cover.rl_sac import OBS_KEY

ARMS = {"fp_replay_uniform": "uniform", "fp_replay_shuffled": "priority", "fp_replay_reverse": "reverse"}
RANKERS = ("product", "visual", "novelty", "low_logit", "q", "advantage")
CHECKS = (0, 1, 5, 25, 35, 50, 70, 175, 350, 1925)


@dataclass(frozen=True)
class Candidate:
    episode: int
    end_idx: int
    score: float
    feature: np.ndarray


@dataclass(frozen=True)
class Span:
    start_idx: int
    end_idx: int


def ranked(rows, key):
    """Return episode IDs. Only the product rule uses risk to break zero ties."""
    if key not in RANKERS:
        raise ValueError(key)
    return [x["episode"] for x in sorted(rows, key=lambda r: (
        -r[key], -r["visual"] if key == "product" else 0, r["episode"]))]


@torch.no_grad()
def score_candidates(candidates, head, threshold, learner, states, actions, seed):
    """No outcomes, future actions, or operator metadata. SAC here runs on CPU."""
    if not candidates:
        return []
    ids = [c.end_idx for c in candidates]
    obs = {OBS_KEY: states[ids]}
    q = learner._critic_forward(obs, actions[ids], use_target=False).amin(dim=0).reshape(-1)
    draws = 32
    repeated = {OBS_KEY: obs[OBS_KEY].repeat_interleave(draws, dim=0)}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 4829)
        a, _, _ = learner.policy.actor(repeated)
        v = learner._critic_forward(repeated, a, use_target=False).amin(dim=0).reshape(-1, draws).mean(dim=1)
    out = []
    for c, qi, vi in zip(candidates, q.tolist(), v.tolist(), strict=True):
        mu, sd, nov = head.predict(c.feature)
        lcb = mu - 1.5*sd if head.alphas is not None else vlm_prior_from_score(c.score, threshold)
        risk = float((1 - np.clip(lcb, -1., 1.))/2 + nov)
        adv = max(0., qi - vi)
        row = dict(episode=c.episode, low_logit=-float(c.score), lcb=float(lcb), novelty=float(nov),
                   visual=risk, q=qi, v=vi, advantage=adv, product=risk*adv)
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Nonfinite audit score")
        out.append(row)
    return out


def plan(arm, targets, seed):
    """Use the existing depth queue, overriding both modes to standard TD targets."""
    purifier = ConformalPurifier(None, replay_capacity=0, unlearn_passes=2, seed=seed+100)
    purifier.enqueue_revoked_trajectories(targets, mode=ARMS[arm], fresh_target=False)
    return [indices.tolist() for indices, _ in purifier.reverse_stage_queue]


@torch.no_grad()
def snapshot(learner, replay, removed, kept, update):
    def values(indices):
        if not indices:
            return []
        obs = {OBS_KEY: replay.states[OBS_KEY][indices]}
        return learner._critic_forward(obs, replay.actions[indices], use_target=False).amin(dim=0).flatten().tolist()
    return dict(update=update, removed=values(removed), kept=values(kept))
