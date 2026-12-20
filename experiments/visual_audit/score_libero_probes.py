"""Score stored SmolVLA clips. The VLM sees only pixels and the task text."""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from cover.paths import MODEL_PATH
from cover.usb_perception import USBScorer
from experiments.visual_audit.calibrate_prior import select_threshold
from experiments.visual_audit.validate_smolvla_libero import SUITES
from experiments.benchmarks.decoupled_core_control.run_decoupled_core_control import _write_json_atomic


def confusion(truth, pred):
    pairs = list(zip(truth, pred, strict=True))
    return dict(tp=pairs.count((1, 1)), fp=pairs.count((0, 1)),
                tn=pairs.count((0, 0)), fn=pairs.count((1, 0)))


def evaluate(rows, split):
    keys = [(r["init_id"], r["kind"]) for r in rows]
    n = len(rows) // 2
    if (not 0 < split < n or len(set(keys)) != len(keys) or
            set(keys) != {(i, kind) for i in range(n) for kind in ("earlier", "end")}):
        raise ValueError("Need one end and one earlier clip per independent start")
    cal = [r for r in rows if r["init_id"] < split]
    test = [r for r in rows if r["init_id"] >= split]
    return fit_and_test(cal, test)


def fit_and_test(cal, test):
    if {r["init_id"] for r in cal} & {r["init_id"] for r in test}:
        raise ValueError("Evaluation start used in calibration")
    y = [r["truth"] for r in cal]
    if set(y) != {0, 1}:
        return dict(calibration=None, reason="single_class_calibration")
    fit = select_threshold([r["score"] for r in cal], y)
    cutoff = fit["threshold"]
    features = np.stack([r["feat"] for r in cal])
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    distance = np.maximum(0., 1. - features @ features.T)
    np.fill_diagonal(distance, np.inf)
    radius = max(1e-8, float(np.median(distance.min(axis=1)) / 2.))
    ver = DualSpeedCoVeR.make_calibrated(radius, 1., seed=1729, hard_weight=2.)
    for r in cal:
        prior = vlm_prior_from_score(r["score"], cutoff, scale=ver.prior_scale)
        raw_pos = r["score"] > cutoff
        ver.add_label(r["feat"], r["truth"], hard=(raw_pos != r["truth"]),
                      vlm_prior=prior, vlm_positive=raw_pos, is_anchor=False, audit_prob=1.)

    preds = []
    for r in test:
        issued, info = ver.predict_online(r["feat"], r["score"], cutoff)
        nearest = int(np.argmax(features @ r["feat"]))
        preds.append(dict(init_id=r["init_id"], kind=r["kind"], threshold=int(r["score"] > cutoff),
                          nearest=y[nearest], cover=int(issued), reason=info["reason"]))
    return dict(calibration=fit, calibration_n=len(cal), radius=radius,
                predictions=preds, summary=summarize(test, preds))


def summarize(test, preds):
    summary = {}
    for kind in ["all", *sorted({r["kind"] for r in test})]:
        ids = [i for i, r in enumerate(test) if kind == "all" or kind == r["kind"]]
        summary[kind] = {method: confusion([test[i]["truth"] for i in ids],
                                           [preds[i][method] for i in ids])
                         for method in ("threshold", "nearest", "cover")}
    return summary


def leave_one_out(rows):
    """Secondary grouped diagnostic, with a larger calibration set than the primary test."""
    preds, tests = [], []
    for i in sorted({r["init_id"] for r in rows}):
        cal = [r for r in rows if r["init_id"] != i]
        test = [r for r in rows if r["init_id"] == i]
        if sorted(r["kind"] for r in test) != ["earlier", "end"]:
            raise ValueError("Each held-out start needs exactly one pair of clips")
        fold = fit_and_test(cal, test)
        if fold["calibration"] is None:
            return dict(reason="single_class_fold")
        preds.extend(fold["predictions"])
        tests.extend(test)
    return dict(calibration_n_per_fold=len(rows) - 2, predictions=preds, summary=summarize(tests, preds))


def compare_label_timing(cal, extra):
    """Exploratory matched 3-of-6 splits. One extra label per selected trajectory.

    The two arms differ only in the position of those labels. Refit all methods
    on the augmented calibration set and keep each entire test trajectory out.
    """
    ids = sorted({r["init_id"] for r in extra})
    pairs = {(r["init_id"], r["kind"]): r for r in extra}
    if (len(ids) != 6 or len(extra) != 18 or set(pairs) !=
            {(i, k) for i in ids for k in ("end", "near", "earlier")}):
        raise ValueError("Expected six new trajectories with three probes each")
    if set(ids).intersection(r["init_id"] for r in cal):
        raise ValueError("Calibration start in extra trajectories")
    folds = []
    for train in combinations(ids, 3):
        test_ids = [i for i in ids if i not in train]
        test = [r for r in extra if r["init_id"] in test_ids]
        fold = dict(train=list(train), test=test_ids, predictions={})
        for kind in ("earlier", "near"):
            fitted = fit_and_test(cal + [pairs[i, kind] for i in train], test)
            fold[kind] = fitted["summary"]
            fold["predictions"][kind] = [[p["init_id"], p["kind"], p["threshold"],
                                          p["nearest"], p["cover"]] for p in fitted["predictions"]]
        folds.append(fold)
    return dict(labels_per_fold=len(cal) + 3, tests_per_trajectory=10, folds=folds,
                prediction_columns=["init_id", "kind", "threshold", "nearest", "cover"])


def read_and_score(scorer, cache, suite, task_id, episodes, *, start=0, stress=False):
    rows, trials = [], []
    fields = [("end", "success"), ("earlier", "earlier_truth")]
    if stress:
        fields.append(("near", "near_truth"))
    for i in range(start, start + episodes):
        key = cache / f"{suite}_{task_id}_{i:02d}"
        meta = json.loads(key.with_suffix(".json").read_text())
        if (meta["suite"], meta["task_id"], meta["init_id"]) != (suite, task_id, i):
            raise ValueError(f"Metadata mismatch in {key}")
        if trials and meta["instruction"] != trials[0]["instruction"]:
            raise ValueError("Instruction changed within task")
        trials.append(meta)
        with np.load(key.with_suffix(".npz"), allow_pickle=False) as clips:
            for kind, field in fields:
                score, feat = scorer.score_and_feature(
                    clips[kind], instruction=meta["instruction"], feature_mode="visual", two_view=True)
                rows.append(dict(init_id=i, kind=kind, truth=meta[field], score=float(score), feat=feat))
    return rows, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/visual_interventions/libero"))
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--split", type=int, default=6)
    parser.add_argument("--stress-episodes", type=int, default=0,
                        help="Use additional starts with both 40- and 5-step prefixes. No recalibration.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    scorer = USBScorer(MODEL_PATH, torch.device(args.device))
    for suite in args.suites:
        rows, trials = read_and_score(scorer, args.cache, suite, args.task_id, args.episodes)
        result = evaluate(rows, args.split)
        result.update(suite=suite, split=args.split, trials=trials, leave_one_out=leave_one_out(rows),
                      scores=[{k: v for k, v in r.items() if k != "feat"} for r in rows])
        if args.stress_episodes:
            extra, extra_trials = read_and_score(scorer, args.cache, suite, args.task_id, args.stress_episodes,
                                                start=args.episodes, stress=True)
            if extra_trials[0]["instruction"] != trials[0]["instruction"]:
                raise ValueError("Stress task differs from calibration task")
            stress = fit_and_test([r for r in rows if r["init_id"] < args.split], extra)
            stress.update(trials=extra_trials, scores=[{k: v for k, v in r.items() if k != "feat"}
                                                       for r in extra])
            result["stress"] = stress
            if args.stress_episodes == 6:
                base = [r for r in rows if r["init_id"] < args.split]
                if len({r["truth"] for r in base}) == 2:
                    result["label_timing"] = compare_label_timing(base, extra)
        _write_json_atomic(args.output / f"{suite}_{args.task_id}.json", result)
        print(suite, sum(t["success"] for t in trials), result.get("summary", {}).get("all"), flush=True)


if __name__ == "__main__":
    main()
