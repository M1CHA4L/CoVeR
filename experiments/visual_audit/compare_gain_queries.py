"""Budget-matched six-way selection on paired, archived visual SAC probes.

Each fold is an independent one-step intervention on the original reward
head. All choices are committed without labels. Scoring each possible
choice on a different copy also gives the exact uniform baseline.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from cover import bidirectional_audit as ba
from experiments.visual_audit import gain_query as g
from experiments.visual_audit.run_bidirectional_online import load_probe_verifier
from experiments.visual_audit.summarize_multitask_audit import SEEDS, TASKS

DEMO_TASKS = ("usb_insertion", "place_in_bin", "push_cube")
OUTPUT = Path("results/ungated_gain_audit")


def panel_counts(old, new, old_y, new_y):
    p, q = int(sum(old)), int(sum(new))
    y = np.asarray([*old_y, *new_y])
    pred = np.asarray([*old, *new])
    return dict(old_pos=p, new_pos=q, saturated_zero=int(p+q == 0 and y.sum() > 0),
                recovered_drop=int(p > q and sum(old_y) > sum(new_y)),
                fp=int(np.sum((pred == 1) & (y == 0))), fn=int(np.sum((pred == 0) & (y == 1))))


def evaluate(ver, cutoff, old, new, truths, train, test, seed):
    n = len(new)
    if (len(old) != n or not train or not test or sorted(train+test) != list(range(n))
            or np.shape(truths) != (2, n)):
        raise ValueError("Mismatched starts, empty, or overlapping folds")
    a, b = [old[i] for i in train], [new[i] for i in train]
    scores = g.rank(ver, cutoff, a, b)
    picks = {m: g.select(m, scores, seed) for m in g.METHODS}
    # Counterfactual scores are identical to zero if the selector sees no gain.
    local = g.gain(ver, cutoff, a, b)
    pred = g.predict(ver, cutoff, b)
    old_test, new_test = [old[i] for i in test], [new[i] for i in test]
    def measure(head):
        return panel_counts(g.predict(head, cutoff, old_test), g.predict(head, cutoff, new_test),
                            truths[0, test], truths[1, test])

    baseline = measure(ver)
    before = (baseline["new_pos"] - baseline["old_pos"]) / len(test)
    outcomes = []
    for j, rec in enumerate(b):
        # A fresh copy sees one label from the current checkpoint only.
        label = int(truths[1, train[j]])
        copy = deepcopy(ver)
        ba._add_observation(copy, cutoff, rec, label)
        panel = measure(copy)
        after = (panel["new_pos"] - panel["old_pos"]) / len(test)
        outcomes.append(dict(index=int(train[j]), after=after, label=label, panel=panel,
                             miss=int(pred[j] != label), prediction=int(pred[j]),
                             raw=rec.raw, risk=float(scores["risk"][j]),
                             cf=float(scores["cf"][j]), shift=float(scores["shift"][j]),
                             idrl=float(scores["idrl"][j]), p=float(scores["vice"][j])))
    actual = float((sum(int(truths[1, k]) for k in test) -
                    sum(int(truths[0, k]) for k in test)) / len(test))
    return dict(picks=picks, alternatives=outcomes, true=actual, before=before, panel=baseline,
                rank_before=local, cf_max=float(max(scores["cf"])))


def metrics(estimate, true):
    return dict(mae_pp=100*abs(estimate-true), false=int(estimate > 0 and true <= 0),
                opposite=int(estimate > 0 and true < 0), missed=int(estimate <= 0 and true > 0),
                claims=int(estimate > 0))


def result(row, method):
    if method == "unchanged":
        return dict(**metrics(row["before"], row["true"]), miss=0, below_gate=0, **row["panel"])
    if method == "cf_random_fallback":
        method = "uniform" if row["cf_max"] == 0 else "cf"
    if method == "uniform":
        outcomes = row["alternatives"]
    else:
        outcomes = [row["alternatives"][row["picks"][method]]]
    values = [dict(**metrics(v["after"], row["true"]), miss=v["miss"],
                   below_gate=int(v["risk"] < .35), **v["panel"]) for v in outcomes]
    return {k: sum(r[k] for r in values)/len(values) for k in values[0]}


def paired_ci(rows, deltas):
    """Stratify by task and resample seed runs, keeping both folds and all checkpoints together."""
    by_run = defaultdict(list)
    for r, x in zip(rows, deltas, strict=True):
        by_run[r["task"], r["seed"]].append(x)
    by_task = defaultdict(list)
    for (task, _), values in sorted(by_run.items()):
        by_task[task].append(float(np.mean(values)))
    rng = np.random.default_rng(85731)
    means = [rng.choice(x, (10000, len(x)), replace=True).mean(1) for x in by_task.values()]
    return np.quantile(np.mean(means, axis=0), [.025, .975]).tolist()


def summarize(rows):
    summary = {}
    cache = {}
    for method in ("unchanged", *g.METHODS, "uniform", "cf_random_fallback"):
        values = [result(r, method) for r in rows]
        cache[method] = values
        totals = {k: float(sum(item[k] for item in values)) for k in values[0]}
        totals["mae_pp"] /= len(rows)
        totals["queries"] = 0 if method == "unchanged" else len(rows)
        summary[method] = totals
    comparisons = {}
    for other in ("risk", "idrl", "shift", "vice", "uniform", "unchanged"):
        diffs = {}
        for metric in ("mae_pp", "false", "missed", "opposite"):
            deltas = [x[metric]-y[metric] for x, y in zip(cache["cf"], cache[other], strict=True)]
            diffs[metric] = dict(mean=float(np.mean(deltas)), ci95=paired_ci(rows, deltas))
        comparisons[other] = diffs
    return dict(folds=len(rows), true_up=sum(r["true"]>0 for r in rows),
                true_down=sum(r["true"]<0 for r in rows),
                rank_up=sum(r["rank_before"]>0 for r in rows),
                cf_positive=sum(r["cf_max"]>0 for r in rows),
                cf_diff_risk=sum(r["picks"]["cf"] != r["picks"]["risk"] for r in rows),
                methods=summary, cf_minus=comparisons)


def cost_control(rows, previous):
    """Keep only the old query times. All other folds retain the same predictions."""
    active = []
    for r, ref in zip(rows, previous, strict=True):
        if ((r["task"], r["seed"], r["to_ep"], r["fold"]) !=
                (ref["task"], ref["seed"], ref["to_ep"], ref["rank_half"])
                or abs(r["true"]-ref["true_gain"]) > 1e-9
                or abs(r["before"]-ref["gain_before"]) > 1e-9):
            raise ValueError("Reference schedule does not match the current folds")
        active.append(ref["cf_gain_gated"]["selection"] is not None)
    totals = {}
    for name in (*g.METHODS, "uniform"):
        values = [result(r, name if on else "unchanged") for r, on in zip(rows, active, strict=True)]
        x = {k: sum(item[k] for item in values) for k in values[0]}
        x["mae_pp"] /= len(rows)
        x["queries"] = sum(active)
        totals[name] = x
    return totals


def splits(repeats):
    """Fixed primary split and optional prespecified random sensitivity splits."""
    if repeats < 0:
        raise ValueError("Negative repeat count")
    rng = np.random.default_rng(20261219)
    orders = [list(range(24)), *(rng.permutation(24).tolist() for _ in range(repeats))]
    return [(order[:12], order[12:]) for order in orders]


def repeat_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"]].append(r)
    if len({len(group) for group in groups.values()}) != 1:
        raise ValueError("Missing folds in resampled comparison")
    by_split = [summarize(group)["methods"] for group in groups.values()]
    means = {m: {k: float(np.mean([rep[m][k] for rep in by_split])) for k in stats}
             for m, stats in by_split[0].items()}
    return dict(mean_per_split=means, by_split=by_split, cf_minus=summarize(rows)["cf_minus"])


def analyze_bank(root, kind, task, seed, repeats=0):
    arm = "error_risk_gated"
    if kind == "demo":
        folder = root / "demo_anchor_ablation_5seeds" / task
    elif kind == "case":
        arm = "gated_future_only"
        folder = root / "reward_source_ablation" / "fixed" / task
    else:
        folder = (root / "error_risk_gated_5seeds" if task == "pick_cube"
                  else root / "multitask_visual_audit" / task)
    base = f"{task}_seed{seed}"
    path = folder / "probes" / f"{base}_{arm}.npz"
    d = json.loads((folder / f"{base}.json").read_text())
    p = d["protocol"]
    cases = []
    with np.load(path, allow_pickle=False) as z:
        ids = z["probe_seeds"].tolist()
        if ((str(z["task"]), str(z["arm"]), int(z["seed"])) != (task, arm, seed)
                or ids != p["probe_seeds"] or len(set(ids)) != len(ids) or len(ids) != 24
                or list(z["steps"]) != p["progress_eps"] or p["progress_eps"] != list(range(40,101,10))
                or float(z["cutoff"]) != d["cutoff"] or not p["source_sha256"]
                or (kind in ("demo","case")) != (p["calibration_sha256"] == "demo_anchors")
                or (p["task"], p["seed"]) != (task, seed) or arm not in d["arms"]):
            raise ValueError(f"Inconsistent bank {path}")
        excluded = set(d["demo_ids"] + p["final_seeds"] + p["eval_seeds"])
        excluded.update(r["start"] for r in d["arms"][arm]["log"])
        if excluded.intersection(ids):
            raise ValueError("Training and evaluation starts overlap")
        features = z["features"].astype(np.float32)
        scores, labels = z["scores"], z["truths"]
        if (scores.shape != (7,24) or labels.shape != scores.shape or
                not np.isin(labels, [0,1]).all() or features.shape[:2] != scores.shape):
            raise ValueError(f"Invalid probe shapes or labels in {path}")
        for k, step in enumerate(z["steps"][1:], 1):
            ver, cutoff = load_probe_verifier(z, step)
            old, new = [g.records(features[j], scores[j], cutoff) for j in (k-1, k)]
            for split, (a, b) in enumerate(splits(repeats)):
                for fold, (left, right) in enumerate(((a,b), (b,a))):
                    rng_seed = seed + 2*k + fold + 1000*split
                    x = evaluate(ver, cutoff, old, new, labels[k-1:k+1], left, right, rng_seed)
                    cases.append(dict(task=task, seed=seed, to_ep=int(step), fold=fold, split=split, **x))
    info = dict(task=task, seed=seed, arm=arm, starts=ids, source=p["source_sha256"],
                file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return info, cases


def run(root, out, kind, repeats=0):
    tasks = TASKS if kind == "main" else DEMO_TASKS if kind == "demo" else ("place_in_bin",)
    seeds = SEEDS if kind != "case" else (251,)
    rows, files = [], []
    for task in tasks:
        for seed in seeds:
            info, cases = analyze_bank(root, kind, task, seed, repeats)
            files.append(info)
            rows.extend(cases)
        print(kind, task, len(rows), flush=True)
    if len({(s["source"],tuple(s["starts"])) for s in files}) != 1:
        raise ValueError("Do not mix sources or start schedules")
    extra = [x for x in rows if x["split"]]
    rows = [x for x in rows if not x["split"]]
    doc = dict(kind=kind, files=files, overall=summarize(rows),
               per_task={t: summarize([x for x in rows if x["task"] == t]) for t in tasks},
               runner_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               rules_sha=hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest(), rows=rows)
    if extra:
        doc["resampling"] = repeat_summary(extra)
        doc["resampling"]["partitions"] = splits(repeats)[1:]
    if kind == "main":
        ref = json.loads((root/"controlled_visual_audit/gain_crossfit.json").read_text())
        if ref["protocol"] != files[0]["source"]:
            raise ValueError("Reference source mismatch")
        doc["at_original_times"] = cost_control(rows, ref["rows"])
        doc["original"] = ref["overall"]
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{kind}.json"
    dest.with_suffix(".tmp").write_text(json.dumps(doc, allow_nan=False, separators=(",",":"))+"\n")
    dest.with_suffix(".tmp").replace(dest)
    print(json.dumps(doc["overall"]["methods"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path, default=OUTPUT)
    cli.add_argument("--banks", nargs="+", choices=("main", "demo", "case"),
                     default=("main", "demo", "case"))
    cli.add_argument("--repeats", type=int, default=0, help="Extra partitions per pair, beyond the primary split")
    args = cli.parse_args()
    for name in args.banks:
        run(args.root, args.out, name, args.repeats)
