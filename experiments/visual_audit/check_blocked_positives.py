"""Exploratory one-query tests on raw positives rejected by a frozen online head."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cover.paths import MODEL_PATH
from cover.usb_perception import USBScorer
from experiments.visual_audit import audit_checkpoint_gap as a
from experiments.visual_audit import probe_policy_gap as gap
from experiments.visual_audit import validate_hil_visual as v
from experiments.visual_audit.collect_gap_checkpoints import ARMS, read_head

RULES = ("random", "shift", "expected_gain")


def eligible(before, scores, cutoff):
    return (np.arange(len(before)) >= len(before)//2) & (scores > cutoff) & (before == 0)


def rank_blocked(data, mask, q, ref):
    n = len(mask) // 2
    idx = (n + q)[mask[n + q]]
    if not len(idx):
        return idx, {}
    j = np.r_[ref, n + ref]
    ix = np.ix_(idx, j)
    w = np.repeat([-1., 1.], len(ref)) / len(ref)
    base = data["before"][j] @ w
    # Opposite direction from the FP audit. A correction may restore a missed improvement.
    dn = np.maximum(0., data["no"][ix] @ w - base)
    dy = np.maximum(0., data["yes"][ix] @ w - base)
    p = data["p_no"][idx]
    return idx, dict(random=gap.best(np.ones(len(idx))),
                     shift=gap.best(np.maximum(0., data["kernel"][ix] @ w)),
                     expected_gain=gap.best(p * dn + (1. - p) * dy))


def blocked_test(cache, seed, arm):
    ver, cutoff = read_head(cache, seed, online=True)
    n = len(a.STARTS)
    reasons = Counter()
    counts = Counter()
    stats = {name: Counter() for name in RULES}
    prev = None
    for step in a.STEPS:
        rows = a.load_scored(cache, seed, arm, step)
        for x, s, y in zip(rows["features"], rows["scores"], rows["truth"], strict=True):
            if y:
                _, info = ver.predict_online(x, float(s), cutoff)
                reasons[info["reason"]] += 1
        if prev is None:
            prev = rows
            continue
        x, scores = a.paired_inputs(prev, rows)
        truth = np.r_[prev["truth"], rows["truth"]]
        before = a.predictions(ver, cutoff, x, scores)
        mask = eligible(before, scores, cutoff)
        data = a.simulate(ver, cutoff, x, scores, candidates=mask)
        for q, ref, test in a.splits(n):
            idx, choices = rank_blocked(data, mask, q, ref)
            if not choices:
                continue
            hold = np.r_[test, test + n]
            after = np.where(truth[idx, None] == 0, data["no"][np.ix_(idx, hold)],
                             data["yes"][np.ix_(idx, hold)])
            target = a.gain(truth[hold])
            new = after[:, len(test):]
            y = truth[test + n]
            tp = new @ y
            fp = new @ (1 - y)
            counts.update(queries=1, available_yes=int(truth[idx].max()), positives=int(y.sum()),
                          negatives=int(len(y) - y.sum()), tp=int(before[test + n] @ y),
                          fp=int(before[test + n] @ (1 - y)), best_tp=int(tp.max()),
                          sum_ae=float(abs(a.gain(before[hold]) - target)))
            for name, prob in choices.items():
                stats[name].update(yes=float(prob @ truth[idx]), tp=float(prob @ tp), fp=float(prob @ fp),
                                   sum_ae=float(prob @ np.abs(a.gain(after) - target)))
        prev = rows
    return dict(seed=seed, arm=arm, success_reasons=dict(reasons), before=dict(counts),
                after={name: dict(row) for name, row in stats.items()})

def verify_replay(cache, seed, scorer, device):
    """Verify the actual 13..80 reward decisions, including all recorded updates."""
    from types import SimpleNamespace
    from experiments.visual_audit.continue_checkpoint_gap import recover_history
    state = torch.load(cache / f"{seed}_cover_relabel_80_resume.pt", map_location="cpu", weights_only=True)
    proxy = SimpleNamespace(log=state["log"], h=v.TASK_SPECS[v.TASK]["horizon"],
                            buf=SimpleNamespace(obs=state["obs"]), n_demo=len(state["demo_ids"]),
                            devices=[device] if device.type == "cuda" else [])
    history = recover_history(proxy, scorer)
    ver, cutoff = read_head(cache, seed)
    saved, _ = read_head(cache, seed, online=True)
    for row, (s, x) in zip(proxy.log[12:], history[12:], strict=True):
        auto, info = ver.predict_online(x, s, cutoff)
        if (auto, info["reason"]) != (row["automatic"], row["reason"]):
            raise ValueError(f"Replay mismatch in episode {row['ep']}")
        if row["queried"]:
            gap.add(ver, cutoff, x, s, row["truth"])
        if row["ep"] > 50 and saved.predict_online(x, s, cutoff)[0] != auto:
            raise ValueError("Mismatch with saved online verifier")
    checked = 0
    for arm in ARMS:
        for step in a.STEPS:
            rows = a.load_scored(cache, seed, arm, step)
            for s, x in zip(rows["scores"], rows["features"], strict=True):
                if ver.predict_online(x, s, cutoff)[0] != saved.predict_online(x, s, cutoff)[0]:
                    raise ValueError("Saved verifier differs on test rollout")
                checked += 1
    return dict(seed=seed, scores_verified=len(history), decisions_verified=len(history)-12,
                matched_probe_predictions=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=a.OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[251, 257])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.verify:
        device = torch.device(args.device)
        scorer = USBScorer(MODEL_PATH, device)
        results = [verify_replay(args.cache, seed, scorer, device) for seed in args.seeds]
        v.core._write_json_atomic(args.out / "restore_checks.json", results)
    else:
        rows = [blocked_test(args.cache, s, arm) for s in args.seeds for arm in ARMS]
        v.core._write_json_atomic(args.out / "blocked.json", rows)


if __name__ == "__main__":
    main()
