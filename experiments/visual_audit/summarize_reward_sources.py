"""Compare six sources of sparse rewards, on the same visual SAC schedule."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from experiments.visual_audit.reward_source_controls import (
    TASKS, verify_data_ids, verify_direct, replay_errors,
)

# name, directory, underlying controller, effective prefix checks, online cap.
GROUPS = (
    ("A_separate_resnet", "separate", "raw_vlm", 0, 0),
    ("B_demo_resnet", "demo", "raw_vlm", 0, 0),
    ("C_raw_vlm", "fixed", "raw_vlm", 0, 0),
    ("D_static", "fixed", "gated_future_only", 6, 0),
    ("E_online", "online", "gated_future_only", 6, 8),
    ("F_full", "full", "error_risk_gated", 6, 8),
)
MATCH = ("source_sha256", "task", "seed", "episodes", "prefix", "probe_seeds", "progress_eps",
         "demo_count", "anchor_count", "updates", "eval_seeds", "final_seeds", "tuning",
         "window_size", "audit_interval", "min_gap", "risk_threshold")
COUNTS = ("held", "held3", "held_n", "probe", "probe_n", "last5", "last5_n", "auto", "auto_n",
          "fp", "fn", "extra_rollouts", "prefix_queries", "online_queries", "queries")


def check_trajectories(ref, log, shared_prefix):
    for i, (a, b) in enumerate(zip(ref, log, strict=True)):
        if any(a[k] != b[k] for k in ("ep", "start", "interventions")):
            raise ValueError("Training schedule mismatch")
        if i < shared_prefix and any(a[k] != b[k] for k in ("score", "raw", "truth")):
            raise ValueError(f"Different observations in shared prefix at episode {i+1}")


def pool_metrics(items):
    x = {k: sum(m[k] for m in items) for k in ("tp", "fn", "tn", "fp")}
    neg, pos = x["fp"] + x["tn"], x["tp"] + x["fn"]
    x.update(fpr=x["fp"]/neg if neg else None, recall=x["tp"]/pos if pos else None)
    return x


def read_arm(folder, task, seed, key):
    path = folder / task / f"{task}_seed{seed}.json"
    doc = json.loads(path.read_text())
    arm = doc["arms"][key]
    protocol = doc["protocol"]
    if any(doc[k] != protocol[k] for k in ("seed", "task", "episodes", "prefix", "online_budget")):
        raise ValueError(f"Contradictory protocol in {path}")
    if (doc["task"], doc["seed"], doc["episodes"], len(arm["log"])) != (task, seed, 100, 100):
        raise ValueError(f"Wrong task, seed or incomplete experiment in {path}")
    if arm["settings"] != protocol["arm_settings"][key] or (
            arm["prefix_relabel_mode"] != protocol["prefix_relabel_settings"][key]):
        raise ValueError(f"Unexpected controller settings in {path}")
    return doc, arm


def collect(root, full, task, seed):
    ref, baseline = read_arm(full, task, seed, "error_risk_gated")
    if not ref["protocol"]["source_sha256"] or len(ref["demo_ids"]) != 10:
        raise ValueError("Missing training version or demonstrations")
    rows = []
    for group, source, key, initial, cap in GROUPS:
        doc, arm = read_arm(full if source == "full" else root/source, task, seed, key)
        p, log = doc["protocol"], arm["log"]
        if any(p[k] != ref["protocol"][k] for k in MATCH) or doc["demo_ids"] != ref["demo_ids"]:
            raise ValueError(f"{task} {group} is not paired with full CoVeR")
        if arm["actor_steps"] != baseline["actor_steps"] or not arm["actor_steps"]:
            raise ValueError("Different number of policy updates")
        if (p["online_budget"] != cap or arm["prefix_queries"] != initial or
                not 0 <= arm["online_queries"] <= cap or
                arm["total_queries"] != initial + arm["online_queries"]):
            raise ValueError("Unexpected confirmation count")

        resnet = source in ("separate", "demo")
        check_trajectories(baseline["log"], log, 0 if resnet else doc["prefix"])
        if resnet:
            verify_direct(arm)
            data = doc["classifier"]["data"]
            forbidden = set(r["start"] for r in log)
            forbidden.update(p["probe_seeds"], p["eval_seeds"], p["final_seeds"])
            verify_data_ids(source, data["ids"], ref["demo_ids"], forbidden)
            if (doc["cutoff"] != 0 or doc["reward_source"] != "hilserl_resnet_" + source
                    or data["source"] != source or data["task"] != task or data["seed"] != seed
                    or len(data["ids"]) != (48 if source == "separate" else 10)):
                raise ValueError("Unexpected ResNet reward protocol")
        elif (p["cutoff_source"] != "demo_anchors" or p["calibration_sha256"] != "demo_anchors"
              or doc["cutoff"] != ref["cutoff"]
              or doc["prefix_audit_episodes"] != ref["prefix_audit_episodes"]):
            raise ValueError("Different VLM cutoff or audit schedule")
        if key == "raw_vlm" and any(r["reward"] != r["raw"] for r in log):
            raise ValueError("Modified direct reward")
        if source != "full" and any(r["replay_final"] != r["reward"] for r in log):
            raise ValueError("Unexpected changes to past rewards")

        held, probe = arm["held"]["100"], arm["probe_final_success"]
        auto = arm["autonomous_train_succ"]
        errors = arm["final_replay_all_metrics"]
        fp, fn = replay_errors([dict(reward=r["replay_final"], truth=r["truth"]) for r in log])
        if (fp, fn) != (errors["fp"], errors["fn"]):
            raise ValueError("Incorrect replay metrics")
        metrics = arm["probe_all_ver_metrics"]
        if ((held["n"], probe["n"], arm["eval_last5_n"], arm["autonomous_train_n"]) != (12,24,45,50)
                or sum(metrics[k] for k in ("tp","fp","tn","fn")) != 168):
            raise ValueError("Missing evaluation trials")
        rows.append(dict(task=task, seed=seed, group=group,
                         held=held["terminal"], held3=held["held3"], held_n=held["n"],
                         probe=probe["terminal"], probe_n=probe["n"],
                         last5=arm["eval_last5_sum"], last5_n=arm["eval_last5_n"],
                         auto=auto, auto_n=arm["autonomous_train_n"], fp=fp, fn=fn,
                         extra_rollouts=48 if source == "separate" else 0,
                         prefix_queries=initial, online_queries=arm["online_queries"],
                         queries=arm["total_queries"], probe_metrics=metrics,
                         direct_on_same_probes=arm["probe_all_raw_metrics"]))
    return rows


def aggregate(rows):
    out = {}
    for group, *_ in GROUPS:
        sub = [r for r in rows if r["group"] == group]
        sums = {k: sum(r[k] for r in sub) for k in COUNTS}
        for k in ("held", "probe", "last5", "auto"):
            sums[k+"_pct"] = 100 * sums[k] / sums[k+"_n"]
        for k in ("probe_metrics", "direct_on_same_probes"):
            sums[k] = pool_metrics([r[k] for r in sub])
        out[group] = sums
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/reward_source_ablation"))
    parser.add_argument("--full", type=Path, default=Path("results/demo_anchor_ablation_5seeds"))
    parser.add_argument("--seed", type=int, default=251)
    args = parser.parse_args()
    rows = [row for task in TASKS for row in collect(args.root, args.full, task, args.seed)]
    pooled = aggregate(rows)
    result = dict(seed=args.seed, primary="held", full_reference=str(args.full), pooled=pooled, rows=rows)
    (args.root/"comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.root/"comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "seed", "group", *COUNTS], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for k, m in pooled.items():
        print(k, {col:m[col] for col in ("held","held3","probe","last5","auto","fp","fn","queries")})


if __name__ == "__main__":
    main()
