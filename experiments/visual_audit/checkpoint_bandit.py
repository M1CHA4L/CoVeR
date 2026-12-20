"""On-policy REINFORCE on a *fixed* table of MuJoCo outcomes.

Each action selects a saved policy checkpoint, not a motor command. No SAC,
Q estimates or replay writes are used to optimize the categorical policy.
Do not treat the folds or learner randomizations as independent robot runs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from cover.bidirectional_audit import BidirectionalAuditController, OnlineEpisodeRecord
from experiments.visual_audit.reward_source_controls import TASKS

BANKS = (251, 257, 263, 269, 271)
MODES = ("raw", "static", "online", "oracle")
EPISODES, PREFIX, K, LR = 100, 12, 6, 0.30


def partition(fold):
    if fold not in range(3):
        raise ValueError("Unknown fold")
    ids = np.arange(24)
    return ids[ids % 3 != fold], ids[ids % 3 == fold]


def probabilities(logits):
    mass = np.exp(logits - logits.max())
    return mass / mass.sum()


def step(logits, action, reward, baseline):
    grad = -probabilities(logits)
    grad[action] += 1.
    return logits + LR * (reward - baseline) * grad


@dataclass(frozen=True)
class AuditIndex:
    """Only an episode count. Any attempt to access replay rewards will fail."""
    size: int


def learn(data, mode, train_ids, learner_seed, request_label):
    """Only the selected (policy, start) observation is available per update."""
    if mode not in MODES:
        raise ValueError(mode)
    rng = np.random.default_rng(learner_seed)
    starts = rng.choice(train_ids, EPISODES)
    uniforms = rng.random(EPISODES)
    threshold = float(data["cutoff"])
    logits = np.zeros(len(data["scores"]))
    active = mode in ("static", "online")
    baseline = 0.0
    queries = 0
    records, visits = [], []
    controller = BidirectionalAuditController(
        seed=learner_seed, max_queries=8, relabel_mode="future_only")
    ver = None
    for ep, (s, u) in enumerate(zip(starts, uniforms), 1):
        a = int(np.searchsorted(probabilities(logits).cumsum(), u))
        visits.append((a, s))
        if mode == "oracle":
            reward = request_label(a, s)
            queries += 1
        else:
            score = float(data["scores"][a, s])
            raw = int(score > threshold)
            reward = raw
            if active:
                feat = data["features"][a, s]
                reason = "prefix"
                if ver is not None:
                    reward, info = ver.predict_online(feat, score, threshold)
                    reason = info["reason"]
                records.append(OnlineEpisodeRecord(
                    ep, ep-1, feat, score, raw, reward, reward, reason))

        # Once issued, rewards for already-consumed actions cannot change.
        logits = step(logits, a, reward, baseline)
        baseline = 0.9 * baseline + 0.1 * reward
        if active and ep == PREFIX:
            from experiments.visual_audit.run_visual_cover_benchmark import _fit_verifier
            audit_rng = np.random.default_rng(learner_seed + 909)
            positions = sorted(audit_rng.choice(PREFIX, K, replace=False).tolist())
            history = [dict(score=r.score, feat=r.feat, raw_rew=r.raw) for r in records]
            for i in positions:
                label = request_label(*visits[i])
                records[i].confirmed = label
                history[i]["truth"] = label
                queries += 1
            ver = _fit_verifier("cover_fixed", float(data["radius"]), learner_seed,
                                data["anchor_features"], data["anchor_scores"],
                                threshold, history, positions)
        if mode == "online" and ep > PREFIX:
            controller.on_episode(ep, PREFIX)
            selection = controller.select(ver, threshold, records, current_ep=ep)
            if selection is not None:
                rec, trigger, channel, diag = selection
                label = request_label(*visits[rec.ep-1])
                queries += 1
                controller.confirm_and_relabel(
                    ep, ver, threshold, records, rec, trigger, channel, diag, label, AuditIndex(ep))
    return dict(queries=queries, policy=probabilities(logits).tolist())


def evaluate(bank, task, seed, repeats):
    with np.load(bank, allow_pickle=False) as archive:
        if str(archive["task"]) != task or int(archive["seed"]) != seed:
            raise ValueError("Mismatched checkpoint bank")
        if not np.array_equal(archive["steps"], np.arange(40, 101, 10)):
            raise ValueError("Incomplete checkpoint bank")
        if len(np.unique(archive["probe_seeds"])) != 24:
            raise ValueError("Expected 24 unique probe starts")
        data = {k: archive[k] for k in ("scores", "features", "radius", "cutoff",
                                        "anchor_scores", "anchor_features")}
        outcomes = archive["truths"]
    rows = []
    for fold in range(3):
        train, test = partition(fold)
        def oracle(a, s):
            if s not in train:
                raise ValueError("Requested a held-out label")
            return int(outcomes[a, s])

        for i in range(repeats):
            learner_seed = 1000 * seed + 100 * fold + i
            for mode in MODES:
                result = learn(data, mode, train, learner_seed, oracle)
                pi = np.asarray(result["policy"])
                if not np.isclose(pi.sum(), 1):
                    raise ValueError("Invalid policy")
                held_rates = outcomes[:, test].mean(axis=1)
                rows.append(dict(task=task, bank=seed, fold=fold, learner_seed=learner_seed,
                                 mode=mode, uniform=float(held_rates.mean()),
                                 success=float(pi @ held_rates), **result))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", type=Path, default=Path("results/demo_anchor_ablation_5seeds"))
    parser.add_argument("--out", type=Path, default=Path("results/reward_source_ablation/bandit.json"))
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("Use 1..100 randomizations per fold")
    rows = []
    for task in TASKS:
        for seed in BANKS:
            bank = args.banks / task / "probes" / f"{task}_seed{seed}_error_risk_gated.npz"
            rows.extend(evaluate(bank, task, seed, args.repeats))
            print("finished", task, seed, flush=True)
    summary = {}
    for key in (*TASKS, "pooled"):
        subset = [r for r in rows if key == "pooled" or r["task"] == key]
        summary[key] = {"uniform": float(np.mean([r["uniform"] for r in subset]))}
        for mode in MODES:
            runs = [r for r in subset if r["mode"] == mode]
            summary[key][mode] = dict(
                success=float(np.mean([r["success"] for r in runs])),
                queries=float(np.mean([r["queries"] for r in runs])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
