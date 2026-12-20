"""Controlled dual-view RLPD pilot with scripted corrections and unassisted evaluation."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cover import pixel_sac as px
from cover.envs import TASK_SPECS, make_task_env
from cover.envs.tabletop_envs import expert_action
from cover.usb_rollouts import EVAL_SEEDS
from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core

TASK = "pick_cube"
OUT = Path("results/visual_interventions")
TUNING = px.ONLINE_PROFILES["rlpd"]
VISUAL_MODES = {"raw_vlm": "keep", "cover_future_only": "keep",
                "cover_purge": "purge", "cover_relabel": "relabel"}


def visual_modes(names):
    if names is None:
        return list(VISUAL_MODES.items())
    if not names or len(set(names)) != len(names) or not set(names) <= VISUAL_MODES.keys():
        raise ValueError("Select distinct visual reward arms")
    return [(name, VISUAL_MODES[name]) for name in names]


def assisted(ep):
    return (1 <= ep <= 25 and ep % 2 == 1) or ep in (29, 33, 37, 41, 45, 49)


class Pool:
    """A transition subset of a single replay. Both pools see every relabel immediately."""

    def __init__(self, buf, ids):
        self.buf = buf
        self.ids = np.asarray(ids, dtype=np.int64)
        self.size = self.num_transitions = len(self.ids)

    def fetch(self, indices):
        return self.buf.fetch(self.ids[indices])


def pools(buf, n_demo, interventions):
    if len(interventions) != buf.size - n_demo:
        raise ValueError("Expected one intervention mask per online episode")
    h = buf.horizon
    demos = list(range(n_demo * h))
    for i, indices in enumerate(interventions, n_demo):
        demos.extend(i * h + t for t in indices)
    return Pool(buf, demos), Pool(buf, range(n_demo * h, buf.num_transitions))


class Trial:
    def __init__(self, seed, device, env, ev, episodes, *, use_expert=True):
        self.seed, self.device, self.use_expert = seed, device, use_expert
        self.devices = [device] if device.type == "cuda" else []
        self.h = TASK_SPECS[TASK]["horizon"]
        self.starts = px.visual_schedule(seed + 7701, episodes, "legacy")
        demos, self.anchors, self.ids = px.collect_pixel_demos_and_anchors(
            TASK, env, seed, demo_count=10, anchor_count=5)
        self.n_demo = demos.size
        self.agent = px.new_pixel_sac_learner(TASK, seed, device)
        self.initial = px.evaluate_pixel_policy(TASK, ev, self.agent, device, seeds=EVAL_SEEDS)
        self.buf = px.PixelReplayBuffer(demos.size + episodes, self.h, demos.proprio_dim, demos.action_dim)
        for ep in range(demos.size):
            frames = [{k: v[ep * (self.h + 1) + t] for k, v in demos.obs.items()}
                      for t in range(self.h + 1)]
            self.buf.append(frames, demos.actions[ep*self.h:(ep+1)*self.h].numpy(), 1.)
        self.rng = np.random.default_rng(seed + 50)
        self.interventions, self.log, self.curve, self.held = [], [], [], {}

    def rollout(self, env):
        ep = len(self.log) + 1
        gen = np.random.default_rng(self.seed * 10000 + ep)

        def correct(t, info):
            if t >= 7:
                return expert_action(TASK, info, t, gen)
            return None

        obs, acts, info = px.rollout_pixel_episode(
            TASK, env, self.starts[ep-1], self.agent, self.device,
            intervene=correct if self.use_expert and assisted(ep) else None)
        self.interventions.append(info.get("interventions", []))
        return obs, acts, int(info["terminal_success"])

    def update(self, ev, name, rollout, label, **metrics):
        ep = len(self.log) + 1
        obs, acts, truth = rollout
        self.buf.append(obs, acts, float(label))
        self.log.append(dict(ep=ep, start=self.starts[ep-1], interventions=len(self.interventions[-1]),
                             truth=truth, reward=int(label), **metrics))
        de, on = pools(self.buf, self.n_demo, self.interventions)
        batches = px.make_pixel_batches(de, on, self.rng, self.device, batch_size=64, demo_pct=50)
        px.train_pixel_updates(self.agent, batches, TASK_SPECS[TASK]["updates"],
                               critic_only=ep <= 2, tuning=TUNING)
        with torch.random.fork_rng(devices=self.devices):
            if ep % 5 == 0 or ep == len(self.starts):
                result = px.evaluate_pixel_policy(TASK, ev, self.agent, self.device, seeds=EVAL_SEEDS)
                self.curve.append(dict(ep=ep, **result))
                print(self.seed, name, ep, "eval", result["terminal"], "assisted/autonomous train",
                      [sum(r["truth"] for r in self.log if bool(r["interventions"]) == a)
                       for a in [True, False]], flush=True)
            if ep in (25, 50, len(self.starts)):
                result = px.evaluate_pixel_policy(TASK, ev, self.agent, self.device, seeds=core.FINAL_SEEDS)
                self.held[str(ep)] = result
                print(self.seed, name, ep, "held", result, flush=True)

    def fork(self, mode, history, confirmed, verifier, cutoff):
        from experiments.visual_audit.run_visual_cover_benchmark import _history_rewards

        rewards = _history_rewards(mode, history, confirmed, verifier, cutoff)
        branch = deepcopy(self, {id(self.buf): self.buf.clone()})
        for row, label in zip(history, rewards, strict=True):
            branch.buf.relabel_terminal(row["ep_idx"], label)
        return branch, rewards

    def save(self, out, name, **metrics):
        result = dict(task=TASK, seed=self.seed, arm=name, use_expert=self.use_expert,
                      demo_ids=self.ids, demo_pct=50, bc_steps=0, critic_steps=0, tuning=asdict(TUNING),
                      schedule="legacy", horizon=self.h, assisted_from_step=7, batch_size=64,
                      updates=TASK_SPECS[TASK]["updates"], critic_only_episodes=2,
                      eval_seeds=list(EVAL_SEEDS), final_seeds=list(core.FINAL_SEEDS),
                      initial=self.initial, log=self.log, curve=self.curve, held=self.held,
                      actor_steps=getattr(self.agent, "pixel_actor_steps", 0), **metrics)
        core._write_json_atomic(out / f"{name}_{self.seed}.json", result)


def run_visual(seed, env, ev, device, episodes, out, scorer, prefix=12, *, arms=None, checkpoint=None):
    """Use the same agent, replay and RNG for every selected continuation."""
    import json
    from experiments.visual_audit import run_visual_cover_benchmark as b

    if episodes <= prefix:
        raise ValueError("Need recovery episodes after the shared prefix")
    calibration = Path("results/calibration/pick_cube.json")
    cutoff = b.validate_calibration(json.loads(calibration.read_text()), TASK)
    base = Trial(seed, device, env, ev, episodes)
    instruction = TASK_SPECS[TASK]["instruction"]

    def score(clip):
        with torch.random.fork_rng(devices=base.devices):
            value, feat = scorer.score_and_feature(clip, instruction=instruction,
                                                  feature_mode="visual", two_view=True)
        return float(value), feat

    pairs = [score(c) for c in base.anchors]
    scores = [s for s, _ in pairs]
    features = np.stack([f for _, f in pairs])
    distance = np.maximum(0., 1. - features @ features.T)
    np.fill_diagonal(distance, np.inf)
    radius = float(np.median(distance.min(axis=1)) / 2.)
    history = []
    for _ in range(prefix):
        rollout = base.rollout(env)
        sc, feat = score(px.clip_from_pixel_obs(rollout[0], base.h))
        raw = int(sc > cutoff)
        history.append(dict(ep_idx=base.buf.size, score=sc, feat=feat, truth=rollout[-1], raw_rew=raw))
        base.update(ev, "prefix", rollout, raw, score=sc, raw=raw)
    positions = b._select_audit_positions(radius, seed, features, scores, cutoff, history)
    confirmed = {history[i]["ep_idx"]: history[i]["truth"] for i in positions}
    verifier = b._fit_verifier("cover_fixed", radius, seed, features, scores, cutoff, history, positions)
    if checkpoint is not None:
        checkpoint(base, "prefix", verifier, cutoff)
    blinded = [{k: v for k, v in row.items() if k != "truth"} for row in history]
    for name, mode in visual_modes(arms):
        with torch.random.fork_rng(devices=base.devices):
            ver = None if name == "raw_vlm" else deepcopy(verifier)
            trigger = b.OnlineAuditTrigger(max_queries=4, min_gap=3)
            trial, labels = base.fork(mode, blinded, confirmed if ver else {}, ver, cutoff)
            for j in range(1, episodes - prefix + 1):
                rollout = trial.rollout(env)
                sc, feat = score(px.clip_from_pixel_obs(rollout[0], trial.h))
                raw = int(sc > cutoff)
                auto, reason, query = raw, "raw", False
                if ver is not None:
                    auto, info = ver.predict_online(feat, sc, cutoff)
                    reason = info["reason"]
                    query = trigger.should_query(j, vlm_pos=bool(raw), issued=auto, reason=reason)
                    if query:
                        trigger.confirm(ver, j, feat, rollout[-1], sc, cutoff, reason=reason)
                trial.update(ev, name, rollout, rollout[-1] if query else auto,
                             score=sc, raw=raw, automatic=int(auto), reason=reason, queried=query)
                if checkpoint is not None:
                    checkpoint(trial, name, ver, cutoff)
            trial.save(out, name, prefix=prefix, history_after=labels, cutoff=cutoff,
                       audit_episodes=[p + 1 for p in positions] if ver else [],
                       n_online_queries=trigger.used, n_anchors=len(scores) if ver else 0)
            del trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[251, 257])
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--arms", nargs="+", choices=["oracle", "zero", "unassisted", "visual"],
                        default=["oracle", "zero"])
    parser.add_argument("--visual-arms", nargs="+", choices=list(VISUAL_MODES),
                        help="Optional subset of the four forks for --arms visual")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.visual_arms and "visual" not in args.arms:
        parser.error("--visual-arms requires --arms visual")
    if args.episodes <= 0 or ("visual" in args.arms and args.episodes <= 12):
        parser.error("Use positive episodes, with at least 13 for visual recovery")
    device = torch.device(args.device)
    for name in args.arms:
        if name == "visual":
            from cover.usb_perception import USBScorer
            from cover.paths import MODEL_PATH

            scorer = USBScorer(MODEL_PATH, device)
            for seed in args.seeds:
                with make_task_env(TASK) as env, make_task_env(TASK) as ev:
                    run_visual(seed, env, ev, device, args.episodes, args.out, scorer,
                               arms=args.visual_arms)
            del scorer
            continue
        for seed in args.seeds:
            with make_task_env(TASK) as env, make_task_env(TASK) as ev:
                trial = Trial(seed, device, env, ev, args.episodes, use_expert=name != "unassisted")
                for ep in range(1, args.episodes + 1):
                    rollout = trial.rollout(env)
                    trial.update(ev, name, rollout, 0 if name == "zero" else rollout[-1])
                    if str(ep) in trial.held:
                        trial.save(args.out, name)
                del trial


if __name__ == "__main__":
    main()
