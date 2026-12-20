"""Compare verifier snapshots on identical held-out probes from full CoVeR."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.visual_audit.checkpoint_bandit import BANKS
from experiments.visual_audit.reward_source_controls import TASKS
from experiments.visual_audit.summarize_reward_sources import pool_metrics, read_arm


def prefix_only(archive, step, anchors, k):
    """The audit head appends records, with immutable demo and prefix rows."""
    tag = f"ver_{step}_"
    snap = {name: archive[name] for name in ("seed", "cutoff", "radius")}
    snap.update({key: archive[key][:anchors+k] for key in archive if key.startswith(tag)})
    if snap[tag+"audited"].tolist() != [False]*anchors + [True]*k:
        raise ValueError("Unexpected order of demos / checks in verifier snapshot")
    return snap


def compare(root, task, seed):
    from experiments.visual_audit.run_bidirectional_online import _cls_counts, load_probe_verifier

    key = "error_risk_gated"
    doc, arm = read_arm(root, task, seed, key)
    path = root / task / "probes" / f"{task}_seed{seed}_{key}.npz"
    with np.load(path, allow_pickle=False) as bank:
        if (bank["probe_seeds"].tolist() != doc["probe_seeds"] or bank["steps"].tolist() != doc["progress_eps"]
                or str(bank["task"]) != task or int(bank["seed"]) != seed or str(bank["arm"]) != key
                or float(bank["cutoff"]) != doc["cutoff"] or doc["protocol"]["cutoff_source"] != "demo_anchors"):
            raise ValueError("Probe metadata mismatch")
        first = int(bank["steps"][0])
        snap = prefix_only(bank, first, doc["protocol"]["anchor_count"], arm["prefix_queries"])
        frozen, cutoff = load_probe_verifier(snap, first)
        x, scores, y = bank["features"], bank["scores"], bank["truths"].reshape(-1)
        outputs = dict(raw=(scores > cutoff).astype(int).ravel().tolist(), static=[], online=[])
        for step, features, logits in zip(bank["steps"], x, scores, strict=True):
            ver, _ = load_probe_verifier(bank, int(step))
            for mode, model in (("static", frozen), ("online", ver)):
                outputs[mode].extend(int(model.predict_online(f, float(s), cutoff)[0])
                                     for f, s in zip(features, logits, strict=True))
    metrics = {mode: _cls_counts(y, preds) for mode, preds in outputs.items()}
    if metrics["raw"] != arm["probe_all_raw_metrics"]:
        raise ValueError("Cannot reproduce raw outputs")
    # Probe embeddings were archived at fp16. Track any discrepancy explicitly.
    drift = sum(abs(metrics["online"][k] - arm["probe_all_ver_metrics"][k]) for k in ("fp", "fn"))
    return dict(task=task, seed=seed, count_drift=drift, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, default=Path("results/demo_anchor_ablation_5seeds"))
    parser.add_argument("--out", type=Path, default=Path("results/reward_source_ablation/same_probes.json"))
    args = parser.parse_args()
    rows = [compare(args.full, task, seed) for task in TASKS for seed in BANKS]
    summary = {}
    for group in (*TASKS, "pooled"):
        sub = [r for r in rows if group == "pooled" or r["task"] == group]
        summary[group] = {mode: pool_metrics([r[mode] for r in sub]) for mode in ("raw", "static", "online")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2)+"\n")
    print("Absolute discrepancy in FP/FN counts", sum(r["count_drift"] for r in rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
