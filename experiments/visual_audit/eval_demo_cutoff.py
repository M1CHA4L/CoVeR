"""Change the raw cutoff and refit heads on the exact same purchased labels.

This tests sensitivity on fixed trajectories. It cannot measure how a change in
the prefix reward would affect exploration, later queries or policy learning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from cover.paths import RESULTS_DIR
from experiments.visual_audit.run_bidirectional_online import _cls_counts, _pool_cls, anchor_cutoff
from experiments.visual_audit.summarize_multitask_audit import SEEDS, TASKS

ARM = "error_risk_gated"


def confirmed_scores(doc, step):
    arm = doc["arms"][ARM]
    ids = list(doc["prefix_audit_episodes"])
    ids.extend(e["queried_ep"] for e in arm["query_events"] if e["at_ep"] <= step)
    return [arm["log"][i-1]["score"] for i in ids]


def refit(z, step, purchased, cutoff):
    v = DualSpeedCoVeR.make_calibrated(float(z["radius"]), seed=int(z["seed"]))
    anchors = z["anchor_scores"]
    key = f"ver_{step}"
    rows = zip(z[key + "_features"], z[key + "_labels"], z[key + "_audit_probs"],
               [*anchors, *purchased], strict=True)
    for j, (feat, y, prob, sc) in enumerate(rows):
        is_anchor = j < len(anchors)
        positive = bool(float(sc) > cutoff)
        prior = vlm_prior_from_score(float(sc), cutoff, scale=v.prior_scale)
        v.add_label(feat, int(y), hard=not is_anchor and positive != bool(y),
                    vlm_prior=prior, vlm_positive=positive, is_anchor=is_anchor, audit_prob=float(prob))
    return v


def evaluate(root, task, seed):
    folder = root / ("error_risk_gated_5seeds" if task == "pick_cube" else f"multitask_visual_audit/{task}")
    name = f"{task}_seed{seed}"
    doc = json.loads((folder / f"{name}.json").read_text())
    proto = doc["protocol"]
    results = {}
    with np.load(folder / "probes" / f"{name}_{ARM}.npz", allow_pickle=False) as z:
        if (int(z["seed"]) != seed or str(z["arm"]) != ARM or str(z["task"]) != task
                or z["steps"].tolist() != proto["progress_eps"] or float(z["cutoff"]) != doc["cutoff"]
                or z["probe_seeds"].tolist() != proto["probe_seeds"]):
            raise ValueError(f"Probe metadata mismatch for {name}")
        feats, scores, truth = z["features"], z["scores"], z["truths"].ravel().tolist()
        for mode, cut in (("task_calibration", doc["cutoff"]), ("demo_anchors", anchor_cutoff(z["anchor_scores"]))):
            pred = []
            for i, step in enumerate(z["steps"]):
                v = refit(z, step, confirmed_scores(doc, step), cut)
                pred.extend(v.predict_online(f, float(sc), cut)[0]
                            for f, sc in zip(feats[i], scores[i], strict=True))
            results[mode] = dict(cutoff=cut, verifier=_cls_counts(truth, pred),
                                 raw=_cls_counts(truth, (scores > cut).astype(int).ravel().tolist()))
    for kind, field in (("verifier","probe_all_ver_metrics"), ("raw","probe_all_raw_metrics")):
        saved = doc["arms"][ARM][field]
        if any(saved[k] != results["task_calibration"][kind][k] for k in ("tp", "tn", "fp", "fn")):
            raise ValueError(f"Baseline reconstruction mismatch for {name}")
    return dict(task=task, seed=seed, source=proto["source_sha256"], **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = [evaluate(args.results_root, t, s) for t in TASKS for s in SEEDS]
    if len({r["source"] for r in rows}) != 1:
        raise ValueError("Mixed training code revisions")
    overall = {m: {k: _pool_cls([r[m][k] for r in rows]) for k in ("verifier", "raw")}
               for m in ("task_calibration", "demo_anchors")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(fixed_queries=True, overall=overall, runs=rows), indent=2) + "\n")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
