"""Reproduce visual training and record policy checkpoints without modifying the training RNG."""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from cover.envs import make_task_env
from cover.online_head_verify import DualSpeedCoVeR
from cover.paths import MODEL_PATH
from cover.usb_perception import USBScorer
from experiments.visual_audit import validate_hil_visual as v

STEPS = (12, 25, 40, 50, 60, 70, 80, 90, 100)
ARMS = ("raw_vlm", "cover_relabel")


def save_step(dest, trial, arm, ver, cutoff):
    n = len(trial.log)
    if n not in STEPS:
        return
    seed = trial.seed
    key = f"{seed}_{arm}_{n}"
    agent = trial.agent
    torch.save(agent.policy.state_dict(), dest / (key + ".pt"))
    if arm == "prefix" or (arm == "cover_relabel" and n == 50):
        h = ver.head
        np.savez(dest / (key + ".npz"), radius=ver.radius, cutoff=cutoff, features=h.features,
                 labels=h.labels, weights=h.weights, priors=h.priors, positives=h.vlm_positives,
                 audited=h.is_audited, audit_probs=h.audit_probs)
    if n == 80:
        replay = trial.buf
        # All resume inputs are local tensors and plain Python primitives.
        state = dict(sac=agent.state_dict(), optim={k: opt.state_dict() for k, opt in agent.optimizers.items()},
                     clock=agent.pixel_policy_clock, steps=agent.pixel_actor_steps,
                     update=agent._optimization_step, torch_rng=torch.random.get_rng_state(),
                     gpu_rng=torch.cuda.get_rng_state(trial.device) if trial.devices else None,
                     replay_rng=trial.rng.bit_generator.state, starts=trial.starts, demo_ids=trial.ids,
                     interventions=trial.interventions, log=trial.log,
                     obs={k: a[:replay.size*(replay.horizon+1)].clone() for k, a in replay.obs.items()},
                     actions=replay.actions[:replay.num_transitions].clone(),
                     rewards=replay.rewards[:replay.num_transitions].clone())
        torch.save(state, dest / (key + "_resume.pt"))
    print("saved", key, flush=True)


def read_head(dest, seed, *, online=False, cold=False):
    if cold and online:
        raise ValueError("Select one head")
    suffix = "cover_relabel_50" if online else "prefix_12"
    with np.load(dest / f"{seed}_{suffix}.npz", allow_pickle=False) as a:
        ver = DualSpeedCoVeR.make_calibrated(float(a["radius"]), .10, seed=seed, hard_weight=2.)
        for j, feat in enumerate(a["features"]):
            if cold and a["audited"][j]:
                continue
            ver.add_label(feat, int(a["labels"][j]), hard=bool(a["weights"][j] > 1),
                          vlm_prior=float(a["priors"][j]), vlm_positive=bool(a["positives"][j]),
                          is_anchor=not a["audited"][j], audit_prob=float(a["audit_probs"][j]))
        return ver, float(a["cutoff"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[251, 257])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    scorer = USBScorer(MODEL_PATH, device)
    for seed in args.seeds:
        with make_task_env(v.TASK) as env, make_task_env(v.TASK) as ev:
            v.run_visual(seed, env, ev, device, 100, args.cache, scorer, arms=ARMS,
                         checkpoint=partial(save_step, args.cache))


if __name__ == "__main__":
    main()
