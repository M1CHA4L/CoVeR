"""Compare the same CoVeR controller with task calibration vs existing demos.

Read completed runs only. Pair starting conditions rather than post-reward
trajectories. The first threshold decision can already change SAC training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ARM = "error_risk_gated"
TASKS = ("usb_insertion", "place_in_bin", "push_cube")
SEEDS = (251, 257, 263, 269, 271)
MODES = ("task_calibration", "demo_anchors")
RESULTS = Path(__file__).resolve().parents[2] / "results"


def check_pair(a, b):
    """Ignore unused sibling arms and cutoff metadata, check the actual arm."""
    pa, pb = a["protocol"], b["protocol"]
    if (pa["cutoff_source"], pb["cutoff_source"]) != MODES:
        raise ValueError("Expected calibration reference and demo-only treatment")
    if pb["calibration_sha256"] != "demo_anchors" or pb["cutoff"] is not None:
        raise ValueError("Fixed cutoff or calibration file in the demo condition")
    if not pa.get("source_sha256") or not 0 < pa["anchor_count"] <= pa["demo_count"]:
        raise ValueError("Missing code hash or anchors require extra rollouts")
    skip = {"cutoff", "cutoff_source", "calibration_sha256", "arms",
            "arm_settings", "prefix_relabel_settings"}
    if {k: v for k, v in pa.items() if k not in skip} != {k: v for k, v in pb.items() if k not in skip}:
        raise ValueError("Training protocol mismatch")
    for doc in (a, b):
        p, run = doc["protocol"], doc["arms"][ARM]
        if any(p[k] != doc[k] for k in ("seed", "task")) or ARM not in p["arms"]:
            raise ValueError("Incorrect run identity")
        if len(doc["demo_ids"]) != p["demo_count"] or len(run["log"]) != p["episodes"]:
            raise ValueError("Incomplete run")
        if (run["settings"] != p["arm_settings"][ARM] or
                run["settings"] != pa["arm_settings"][ARM] or
                run["prefix_relabel_mode"] != p["prefix_relabel_settings"][ARM] or
                run["prefix_relabel_mode"] != pa["prefix_relabel_settings"][ARM]):
            raise ValueError("Different replay or query settings")
    if any(a[k] != b[k] for k in ("demo_ids", "prefix_audit_episodes")):
        raise ValueError("Demos or prefix audit schedule differ")
    x, y = (d["arms"][ARM]["log"] for d in (a, b))
    if [r["start"] for r in x] != [r["start"] for r in y] or x[0]["score"] != y[0]["score"]:
        raise ValueError("Unpaired training starts or initial VLM output")


def check_threshold(scores, actual):
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or float(np.quantile(scores, .10)) != actual:
        raise ValueError("Reported cutoff is not the demo score 10th percentile")


def sign_flip(deltas):
    """Exact two-sided comparison on paired differences, enumerated up to 15 pairs."""
    x = np.array(deltas, dtype=float)
    n = len(x)
    if not 1 <= n <= 15:
        raise ValueError("Expected 1..15 paired differences")
    masks = np.arange(1 << n)[:, None] >> np.arange(n)
    sums = (2 * (masks & 1) - 1) @ x
    return float(np.mean(np.abs(sums) >= abs(x.sum()) - 1e-10))


def load_run(root, task, seed):
    name = f"{task}_seed{seed}"
    doc = json.loads((root / task / f"{name}.json").read_text())
    p, run = doc["protocol"], doc["arms"][ARM]
    if (doc["task"], doc["seed"]) != (task, seed):
        raise ValueError(f"File/content mismatch: {name}")
    with np.load(root / task / "probes" / f"{name}_{ARM}.npz", allow_pickle=False) as z:
        if (str(z["arm"]) != ARM or int(z["seed"]) != seed or str(z["task"]) != task
                or z["steps"].tolist() != p["progress_eps"] or z["probe_seeds"].tolist() != p["probe_seeds"]
                or float(z["cutoff"]) != doc["cutoff"]):
            raise ValueError(f"Probe metadata mismatch: {name}")
        scores = z["anchor_scores"]
        if len(scores) != p["anchor_count"]:
            raise ValueError(f"Anchor count mismatch: {name}")
        if p["cutoff_source"] == "demo_anchors":
            check_threshold(scores, doc["cutoff"])
        if z["truths"][-1].sum() != run["probe_final_success"]["terminal"]:
            raise ValueError(f"Incorrect probe success count: {name}")
        return doc, scores, z["anchor_features"]


def metrics(doc):
    p, r = doc["protocol"], doc["arms"][ARM]
    held, probe = r["held"][str(p["episodes"])], r["probe_final_success"]
    recent = r["curve"][-5:]
    if (held["n"] != len(p["final_seeds"]) or probe["n"] != len(p["probe_seeds"])
            or len(recent) != 5 or r["eval_last5_n"] != 5 * len(p["eval_seeds"])
            or r["prefix_queries"] != p["prefix_k"]
            or r["total_queries"] != r["prefix_queries"] + r["online_queries"]
            or sum(c["terminal"] for c in recent) != r["eval_last5_sum"]
            or sum(c["n"] for c in recent) != r["eval_last5_n"]
            or r["online_queries"] != len(r["query_events"]) or r["online_queries"] > p["online_budget"]):
        raise ValueError("Evaluation or audit count mismatch")
    fp = sum(t["replay_final"] == 1 and not t["truth"] for t in r["log"])
    fn = sum(t["replay_final"] == 0 and t["truth"] for t in r["log"])
    if (fp, fn) != tuple(r["final_replay_all_metrics"][k] for k in ("fp", "fn")):
        raise ValueError("Replay counts do not match episode logs")
    return dict(cutoff=doc["cutoff"], held=held["terminal"], held_n=held["n"],
                probe=probe["terminal"], probe_n=probe["n"],
                last5=r["eval_last5_sum"], last5_n=r["eval_last5_n"],
                autonomous=r["autonomous_train_succ"], autonomous_n=r["autonomous_train_n"],
                fp=fp, fn=fn, prefix_fp=doc["prefix_before_metrics"]["fp"],
                prefix_fn=doc["prefix_before_metrics"]["fn"], online_queries=r["online_queries"],
                queries=r["total_queries"],
                **{"probe_"+k: r["probe_all_ver_metrics"][k] for k in ("tp", "fp", "fn", "tn")})


def pair(reference, treatment, calibration, task, seed):
    a, scores_a, features_a = load_run(reference, task, seed)
    b, scores_b, features_b = load_run(treatment, task, seed)
    check_pair(a, b)
    if not np.array_equal(scores_a, scores_b) or not np.array_equal(features_a, features_b):
        raise ValueError(f"Anchor score or feature mismatch: {task} {seed}")
    # Only the reference is checked against the stored calibration file, after training.
    data = (calibration / f"{task}.json").read_bytes()
    cal = json.loads(data)
    if (hashlib.sha256(data).hexdigest() != a["protocol"]["calibration_sha256"]
            or cal["threshold"] != a["cutoff"] or a["cutoff"] != a["protocol"]["cutoff"]):
        raise ValueError(f"Calibration provenance mismatch: {task}")
    return dict(task=task, seed=seed, source_sha256=a["protocol"]["source_sha256"],
                demo_ids=a["demo_ids"], anchor_scores=scores_b.tolist(),
                reference_clips=len(cal["rows"]), task_calibration=metrics(a), demo_anchors=metrics(b))

def aggregate(rows):
    out = {"n_pairs": len(rows)}
    for mode in MODES:
        vals = [x[mode] for x in rows]
        sums = {k: sum(v[k] for v in vals) for k in vals[0] if k != "cutoff"}
        for k in ("held", "probe", "last5", "autonomous"):
            sums[k+"_pct"] = 100 * sums[k] / sums[k+"_n"]
        for k, num, err in (("probe_recall_pct", "tp", "fn"), ("probe_fpr_pct", "fp", "tn")):
            n = sums["probe_"+num] + sums["probe_"+err]
            sums[k] = 100 * sums["probe_"+num] / n if n else None
        out[mode] = sums

    paired = {}
    for k in ("held", "probe", "last5", "autonomous"):
        deltas = [100 * (x["demo_anchors"][k] - x["task_calibration"][k]) / x["demo_anchors"][k+"_n"]
                  for x in rows]
        seeds = sorted({x["seed"] for x in rows})
        by_seed = [float(np.mean([d for x, d in zip(rows, deltas, strict=True) if x["seed"] == seed]))
                   for seed in seeds]
        paired[k] = dict(mean_pp=float(np.mean(deltas)), win=sum(d > 0 for d in deltas),
                         tie=deltas.count(0), loss=sum(d < 0 for d in deltas),
                         seed_means_pp=dict(zip(seeds, by_seed, strict=True)),
                         p_by_seed=sign_flip(by_seed), p_by_task_seed=sign_flip(deltas))
    out["paired_delta"] = paired
    return out


def compare(reference, treatment, calibration):
    rows = [pair(reference, treatment, calibration, t, s) for t in TASKS for s in SEEDS]
    if len({r["source_sha256"] for r in rows}) != 1:
        raise ValueError("Mixed training code revisions")
    by_task = {t: aggregate([r for r in rows if r["task"] == t]) for t in TASKS}
    return dict(arm=ARM, primary="held", delta="demo_anchors minus task_calibration",
                reference_clips_per_task={t: next(r["reference_clips"] for r in rows if r["task"] == t)
                                          for t in TASKS},
                overall=aggregate(rows), by_task=by_task, pairs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=RESULTS / "visual_relabel_ablation_5seeds")
    parser.add_argument("--treatment", type=Path, default=RESULTS / "demo_anchor_ablation_5seeds")
    parser.add_argument("--calibration", type=Path, default=RESULTS / "calibration")
    parser.add_argument("--out", type=Path, help="Defaults to the treatment root")
    args = parser.parse_args()
    summary = compare(args.reference, args.treatment, args.calibration)
    dest = args.out or args.treatment
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fields = ["task", "seed", "mode", *summary["pairs"][0][MODES[0]]]
    with (dest / "pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in summary["pairs"]:
            for mode in MODES:
                writer.writerow(dict(task=row["task"], seed=row["seed"], mode=mode, **row[mode]))
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
