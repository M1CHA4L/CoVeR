"""One-label policy-gap probe on fixed LIBERO clips. No policy is trained.

The mixture weights are designed, not estimated from SAC checkpoints. Rank on
two trajectories, measure generalization on another two and obtain one label
from the remaining two. Ties use the exact expectation under uniform selection.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import itertools
import json
from pathlib import Path

import numpy as np

from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from experiments.visual_audit.score_libero_probes import (
    MODEL_PATH, SUITES, USBScorer, read_and_score, select_threshold,
)


def partitions(ids):
    starts = sorted(set(ids.tolist()))
    if len(starts) != 6:
        raise ValueError("Need six separate trajectories")
    for a in itertools.combinations(starts, 2):
        for b in itertools.combinations([x for x in starts if x not in a], 2):
            q, ref = np.isin(ids, a), np.isin(ids, b)
            yield q, ref, ~(q | ref)


def weights(kinds, target):
    """Mixture difference. New = (.40, .30, .30) for (earlier, near, end).
    Old = (.69, .01, .30) or (.69, .30, .01), resp.
    """
    groups = [kinds == kind for kind in ("earlier", "near", "end")]
    if target not in ("near", "end") or not all(g.sum() * 3 == len(kinds) for g in groups):
        raise ValueError("Expected matched triples and a valid rising mode")
    return .29 * ((kinds == target).astype(float) - groups[0]) / groups[0].sum()


def fit(rows):
    labels = np.array([r["truth"] for r in rows])
    cutoff = select_threshold([r["score"] for r in rows], labels)["threshold"]
    x = np.stack([r["feat"] for r in rows])
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    D = np.maximum(0., 1. - x @ x.T)
    np.fill_diagonal(D, np.inf)
    radius = max(1e-8, float(np.median(D.min(axis=1)) / 2.))
    ver = DualSpeedCoVeR.make_calibrated(radius, 1., seed=1729, hard_weight=2.)
    for r in rows:
        add(ver, cutoff, r["feat"], r["score"], r["truth"])
    return ver, cutoff, x, labels, radius


def add(ver, cutoff, feat, score, y):
    prior = vlm_prior_from_score(score, cutoff, scale=ver.prior_scale)
    raw = score > cutoff
    ver.add_label(feat, int(y), hard=(raw != y), vlm_positive=raw, vlm_prior=prior, audit_prob=1.)


def counterfactuals(base, x, scores):
    """No target labels or timestamps are available here. Both forks use the same initial RNG."""
    ver, cutoff, cal_x, cal_y, radius = base

    def predict(v):
        return [v.predict_online(f, s, cutoff) for f, s in zip(x, scores, strict=True)]

    records = predict(ver)
    # A smoothed local vote is a ranking heuristic, not a calibrated error probability.
    near = np.argsort(-(x @ cal_x.T), axis=1)[:, :3]
    p_no = (1 + (1 - cal_y[near]).sum(axis=1)) / 5
    kernel = np.exp(-np.maximum(0., 1. - x @ x.T) / (2. * radius))
    forks = {key: np.empty((len(x), len(x))) for key in ("no", "yes")}
    for i, (feat, score) in enumerate(zip(x, scores, strict=True)):
        for y, key in enumerate(("no", "yes")):
            child = deepcopy(ver)
            add(child, cutoff, feat, score, y)
            forks[key][i] = [pred for pred, _ in predict(child)]
    return dict(before=np.array([v[0] for v in records]), p_no=p_no, kernel=kernel,
                novelty=np.array([v[1]["nov"] for v in records]), **forks)


def impacts(before, no, yes, w, p_no):
    gap = before @ w
    gap_no, gap_yes = no @ w, yes @ w
    dn, dy = np.maximum(0., gap - gap_no), np.maximum(0., gap - gap_yes)
    return dict(drop_no=dn, expected_drop=p_no * dn + (1. - p_no) * dy,
                sensitivity=np.sqrt(p_no * (1. - p_no)) * np.abs(gap_yes - gap_no))


def best(values):
    winners = np.isclose(values, values.max(), rtol=0., atol=1e-10)
    return winners / winners.sum()


def rank(data, candidate, ref, w):
    if np.any(candidate & ref):
        raise ValueError("Candidate/reference overlap")
    before = data["before"][ref]
    scores = impacts(before, data["no"][candidate][:, ref], data["yes"][candidate][:, ref],
                     w, data["p_no"][candidate])
    scores.update(random=np.ones(candidate.sum()), novelty=data["novelty"][candidate],
                  shift=np.maximum(0., data["kernel"][candidate][:, ref] @ w),
                  local_risk=data["p_no"][candidate])
    return {k: best(v) for k, v in scores.items()}


def outcomes(prob, answers, rising, gaps, near_rates, end_rates, start, gt):
    """Evaluate the chosen label, plus an ablation that only refits on a contradiction."""
    errors = np.abs(gaps - gt)
    before = abs(start - gt)
    return dict(hit_rising=float(prob @ rising),
                selected_fp=float(prob @ (1 - answers)),
                after_mae=float(prob @ errors),
                negative_only_mae=float(prob @ np.where(answers == 0, errors, before)),
                positive_worsens=float(prob @ ((answers == 1) & (errors > before + 1e-9))),
                after_gap=float(prob @ gaps),
                near_fp=float(prob @ near_rates),
                end_recall=float(prob @ end_rates),
                ties=int(np.count_nonzero(prob)))


def probe(base, rows, expected):
    x = np.stack([r["feat"] for r in rows])
    ids = np.array([int(r["init_id"]) for r in rows])
    kinds = np.array([str(r["kind"]) for r in rows])
    if len(set(zip(ids, kinds, strict=True))) != 18 or len(rows) != 18:
        raise ValueError("Need three distinct probes per start")
    data = counterfactuals(base, x, [r["score"] for r in rows])
    initial = data["before"]
    if initial.tolist() != [expected[i, k] for i, k in zip(ids, kinds, strict=True)]:
        raise ValueError("Base head differs from the original frozen LIBERO evaluation")
    truth = np.array([int(r["truth"]) for r in rows])
    out = {}
    for target in ("near", "end"):
        folds = []
        for q, ref, test in partitions(ids):
            wr, wt = weights(kinds[ref], target), weights(kinds[test], target)
            candidate = q & (initial == 1)
            gap = float(initial[ref] @ wr)
            query = gap > 1e-9 and candidate.any()
            choices = rank(data, candidate, ref, wr) if query else {}
            # Only use the target labels at evaluation time, after ranking.
            gt = float(truth[test] @ wt)
            start = float(initial[test] @ wt)
            result = dict(ref_gap=gap, test_gap=start, true_gap=gt, initial_mae=abs(start - gt),
                          query_ids=sorted(set(ids[q].tolist())),
                          ref_ids=sorted(set(ids[ref].tolist())), methods={})
            if query:
                corrected = np.where(truth[candidate, None] == 0,
                                     data["no"][candidate][:, test], data["yes"][candidate][:, test])
                gaps = corrected @ wt
                near = kinds[test] == "near"
                end = kinds[test] == "end"
                for name, prob in choices.items():
                    result["methods"][name] = outcomes(
                        prob, truth[candidate], kinds[candidate] == target, gaps,
                        corrected[:, near].mean(axis=1), corrected[:, end].mean(axis=1), start, gt)
            folds.append(result)
        out[target] = folds
    return out


def summarize(folds):
    asked = [r for r in folds if r["methods"]]
    stats = {}
    if asked:
        for name in asked[0]["methods"]:
            vals = [r["methods"][name] for r in asked]
            stats[name] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            stats[name]["all_folds_mae"] = float(np.mean([
                r["methods"][name]["after_mae"] if r["methods"] else r["initial_mae"] for r in folds]))
            stats[name]["all_folds_negative_only_mae"] = float(np.mean([
                r["methods"][name]["negative_only_mae"] if r["methods"] else r["initial_mae"] for r in folds]))
    return dict(n_splits=len(folds), n_asked=len(asked), methods=stats,
                all_folds_initial_mae=float(np.mean([r["initial_mae"] for r in folds])),
                initial_mae_asked=float(np.mean([r["initial_mae"] for r in asked])) if asked else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Optional derived feature cache. Use a new path for different clips.")
    parser.add_argument("--original", type=Path, default=Path("results/visual_interventions/libero"))
    parser.add_argument("--out", type=Path, default=Path("results/policy_gap_probe/summary.json"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    all_folds = {}
    scorer = None
    for suite in SUITES:
        file = args.cache / (suite + ".npz") if args.cache else None
        if file and file.is_file():
            with np.load(file, allow_pickle=False) as data:
                rows = [dict(zip(data.files, row, strict=True)) for row in zip(*(data[k] for k in data.files), strict=True)]
            cal, extra = rows[:12], rows[12:]
        else:
            import torch
            if scorer is None:
                scorer = USBScorer(MODEL_PATH, torch.device(args.device))
            cal, _ = read_and_score(scorer, args.clips, suite, 0, 6)
            extra, _ = read_and_score(scorer, args.clips, suite, 0, 6, start=12, stress=True)
            if file:
                file.parent.mkdir(exist_ok=True, parents=True)
                np.savez_compressed(file, **{k: np.array([r[k] for r in cal + extra]) for k in cal[0]})
        ref = json.loads((args.original / (suite + "_0.json")).read_text())
        truth = {(r["init_id"], r["kind"]): (r["truth"], r["score"])
                 for r in ref["scores"] + ref["stress"]["scores"]}
        if any(truth[r["init_id"], r["kind"]] != (r["truth"], r["score"]) for r in cal + extra):
            raise ValueError("Supplied data does not match the original run")
        if {r["init_id"] for r in cal} != set(range(6)) or {r["init_id"] for r in extra} != set(range(12, 18)):
            raise ValueError("Incorrect calibration or stress split")
        baseline = {(r["init_id"], r["kind"]): r["cover"] for r in ref["stress"]["predictions"]}
        all_folds[suite] = probe(fit(cal), extra, baseline)
    pooled = {target: summarize([f for d in all_folds.values() for f in d[target]]) for target in ("near", "end")}
    by_task = {s: {k: summarize(rows) for k, rows in v.items()} for s, v in all_folds.items()}
    result = dict(split_sizes=[2, 2, 2], query_budget=1, pooled=pooled, by_task=by_task,
                  groups=["earlier", "near", "end"], old_near=[.69, .01, .30],
                  old_end=[.69, .30, .01], new=[.40, .30, .30])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for k, group in pooled.items():
        print(k, "asked", group["n_asked"], "of", group["n_splits"],
              "initial MAE", round(group["all_folds_initial_mae"], 4))
        for name, m in group["methods"].items():
            print(name, *(round(m[n], 4) for n in ["hit_rising", "selected_fp", "all_folds_mae",
                                                   "near_fp", "end_recall", "ties"]))


if __name__ == "__main__":
    main()
