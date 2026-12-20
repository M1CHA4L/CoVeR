"""Cross-fit one human confirmation on paired, frozen SAC rollouts.

No training changes. Selection only sees predicted test-independent quantities.
The simulator supplies the answer after ranking and grades the held-out starts.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from experiments.visual_audit import probe_policy_gap as gap
from experiments.visual_audit import validate_hil_visual as v
from experiments.visual_audit.collect_gap_checkpoints import ARMS, read_head
from experiments.visual_audit.rollout_gap_checkpoints import STARTS, STEPS, assert_paired

METHODS = ("random", "novelty", "shift", "counterfactual", "hybrid")
HEADS = ("cold", "online")
OUT = Path("results/checkpoint_gap")


def splits(n):
    """Rotate four fixed groups. Both policies always use the same starts per role."""
    if n < 4 or n % 4:
        raise ValueError("Expected four equal blocks")
    groups = np.split(np.arange(n), 4)
    for k in range(4):
        yield groups[k], groups[(k+1) % 4], np.r_[groups[(k+2) % 4], groups[(k+3) % 4]]


def predictions(ver, cutoff, features, scores):
    return np.array([ver.predict_online(x, float(s), cutoff)[0]
                     for x, s in zip(features, scores, strict=True)])


def simulate(ver, cutoff, features, scores, *, candidates=None):
    """Simulate both possible answers. Default candidates are accepted new-policy clips."""
    x = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    cal = np.stack(ver.head.features)
    labels = np.asarray(ver.head.labels)
    if len(cal) < 3 or ver.radius <= 0 or len(x) % 2:
        raise ValueError("Invalid reference head or unpaired features")
    near = np.argsort(-(x @ cal.T), axis=1)[:, :3]
    p_no = (1. + (1 - labels[near]).sum(axis=1)) / 5.
    kernel = np.exp(-np.maximum(0., 1. - x @ x.T) / (2. * ver.radius))
    # predict_online reports a constant in the cold state. Use the actual GP variance.
    novelty = np.array([ver.head.predict(f)[2] for f in features])
    before = predictions(ver, cutoff, features, scores)
    forks = {key: np.broadcast_to(before, (len(x), len(x))).copy() for key in ("yes", "no")}
    if candidates is None:
        candidates = before
    for i in np.flatnonzero(candidates & (np.arange(len(x)) >= len(x) // 2)):
        for y, key in enumerate(("no", "yes")):
            child = deepcopy(ver)
            gap.add(child, cutoff, features[i], float(scores[i]), y)
            forks[key][i] = predictions(child, cutoff, features, scores)
    return dict(before=before, p_no=p_no, kernel=kernel, novelty=novelty, **forks)


def choose(data, query, ref, *, force=False):
    """Use only new-policy positives and an independent reference panel. No truth argument."""
    n = len(data["before"]) // 2
    ids = np.r_[query, ref]
    if not len(ref) or len(set(ids)) != len(ids) or np.any((ids < 0) | (ids >= n)):
        raise ValueError("Overlapping or invalid query/reference starts")
    candidate = query[data["before"][n + query] == 1] + n
    reference = np.r_[ref, n + ref]
    w = np.repeat([-1., 1.], len(ref)) / len(ref)
    b = data["before"][reference]
    result = dict(gap=float(b @ w), indices=candidate, methods={})
    if not len(candidate) or (not force and result["gap"] <= 1e-9):
        return result
    ix = np.ix_(candidate, reference)
    drop = gap.impacts(b, data["no"][ix], data["yes"][ix], w, data["p_no"][candidate])["expected_drop"]
    shift = np.maximum(0., data["kernel"][ix] @ w)
    # Retain the top half by shift, including ties. Rank by expected drop, then shift.
    top = shift >= np.sort(shift)[len(shift)//2] - 1e-10
    finalists = top & (drop >= drop[top].max() - 1e-10)
    scores = dict(random=np.ones(len(candidate)), novelty=data["novelty"][candidate],
                  shift=shift, counterfactual=drop, hybrid=np.where(finalists, shift, -1.))
    result["methods"] = {k: gap.best(s) for k, s in scores.items()}
    return result


def gain(x):
    old, new = np.split(x, 2, axis=-1)
    return new.mean(axis=-1) - old.mean(axis=-1)


def measure(before, truth, corrected, p, answers):
    """Exact expected effect, including a uniform tie-break. One label per query."""
    start, target, after = gain(before), gain(truth), gain(corrected)
    n = len(before) // 2
    lost = (truth[n:] == 1) & (before[n:] == 1) & (corrected[:, n:] == 0)
    return dict(selected_fp=float(p @ (1 - answers)), ties=int(np.count_nonzero(p)),
                after_mae=float(p @ np.abs(after - target)),
                worsens=float(p @ (np.abs(after - target) > abs(start - target) + 1e-9)),
                fake_reversed=float(p @ (after <= 0)) if start > 0 and target <= 0 else None,
                real_reversed=float(p @ (after <= 0)) if start > 0 and target > 0 else None,
                lost_tp=float(p @ lost.sum(axis=1)),
                after_tp=float(p @ (corrected[:, n:] @ truth[n:])),
                after_fp=float(p @ (corrected[:, n:] @ (1 - truth[n:]))))


def evaluate(data, truth):
    n = len(truth) // 2
    out = []
    for q, ref, test in splits(n):
        picked = choose(data, q, ref)
        idx = picked["indices"]
        hold = np.r_[test, test+n]
        before, y = data["before"][hold], truth[hold]
        start, target = float(gain(before)), float(gain(y))
        new_y = truth[test+n]
        record = dict(ref_gap=picked["gap"], test_gap=start, true_gap=target, n_candidates=len(idx),
                      initial_mae=abs(start - target), tp=int(data["before"][test+n] @ new_y),
                      fp=int(data["before"][test+n] @ (1-new_y)), n_success=int(new_y.sum()),
                      methods={})
        if picked["methods"]:
            ix = np.ix_(idx, hold)
            # Equivalent to averaging independent single-label trials. Never combine answers.
            after = np.where(truth[idx, None] == 0, data["no"][ix], data["yes"][ix])
            # Hindsight diagnostic only. The rankers cannot access these labels or errors.
            errors = np.abs(gain(after) - target)
            record.update(mixed_labels=bool(np.ptp(truth[idx])), min_mae=float(errors.min()),
                          max_mae=float(errors.max()))
            for name, p in picked["methods"].items():
                metrics = measure(before, y, after, p, truth[idx])
                metrics["winners"] = (idx[p > 0] - n).tolist()
                record["methods"][name] = metrics
        out.append(record)
    return out

def avg(xs):
    values = [v for v in xs if v is not None]
    return float(np.mean(values)) if values else None


def summarize(pairs):
    folds = [f for pair in pairs for f in pair["folds"]]
    eligible = [f for f in folds if f["methods"]]
    false = [f for f in folds if f["test_gap"] > 0 and f["true_gap"] <= 0]
    true = [f for f in folds if f["test_gap"] > 0 and f["true_gap"] > 0]
    total = sum(f["n_success"] for f in eligible)
    old_tp = sum(f["tp"] for f in eligible)
    results = dict(pairs=len(pairs), n_folds=len(folds), n_queries=len(eligible),
                   multiple_candidates=sum(f["n_candidates"] > 1 for f in eligible),
                   mixed_labels=sum(f["mixed_labels"] for f in eligible),
                   distinct_errors=sum(f["max_mae"] - f["min_mae"] > 1e-9 for f in eligible),
                   hindsight_min_mae=avg(f["min_mae"] for f in eligible),
                   n_false=len(false), queried_false=sum(bool(f["methods"]) for f in false),
                   n_true=len(true), queried_true=sum(bool(f["methods"]) for f in true),
                   initial_mae=avg(f["initial_mae"] for f in folds),
                   eligible_mae=avg(f["initial_mae"] for f in eligible),
                   recall=old_tp / total if total else None, tp=old_tp,
                   fp=sum(f["fp"] for f in eligible), n_success=total, methods={})
    for name in METHODS:
        rows = [f["methods"][name] for f in eligible]
        metrics = {k: avg(row[k] for row in rows) for k in
                   ("selected_fp", "worsens", "fake_reversed", "real_reversed", "ties")}
        metrics.update(eligible_mae=avg(row["after_mae"] for row in rows),
                       mae=avg(f["methods"][name]["after_mae"] if f["methods"] else f["initial_mae"]
                               for f in folds),
                       lost_tp=sum(r["lost_tp"] for r in rows),
                       recall=sum(r["after_tp"] for r in rows) / total if total else None,
                       fp=sum(r["after_fp"] for r in rows))
        results["methods"][name] = metrics
    return results


def load_scored(cache, seed, arm, step):
    with np.load(cache / f"{seed}_{arm}_{step}_scored.npz", allow_pickle=False) as stored:
        rows = dict(stored)
    if tuple(rows["starts"]) != STARTS or len(set(rows["initial"])) != len(STARTS):
        raise ValueError("Unexpected or duplicated evaluation starts")
    return rows


def paired_inputs(a, b):
    assert_paired(a, b)
    return np.vstack([a["features"], b["features"]]), np.r_[a["scores"], b["scores"]]


def analyze(cache, seeds):
    records, checkpoints, checks = [], [], []
    first = None
    for seed in seeds:
        verifiers = {h: read_head(cache, seed, online=h == "online", cold=h == "cold") for h in HEADS}
        for arm in ARMS:
            key = f"{arm}_{seed}.json"
            path = cache / key
            previous = v.OUT / "long" / key
            run = json.loads(path.read_text())
            if arm == "cover_relabel" and any(r.get("queried") for r in run["log"][50:]):
                raise ValueError("Verifier was not frozen after step 50")
            used = set(run["demo_ids"] + run["eval_seeds"] + run["final_seeds"])
            used.update(r["start"] for r in run["log"])
            if used.intersection(STARTS):
                raise ValueError("Probe starts overlap training or evaluation")
            checks.append(dict(arm=arm, seed=seed, exact_log_match=(
                path.read_bytes() == previous.read_bytes() if previous.exists() else None)))
            old = None
            for step in STEPS:
                row = load_scored(cache, seed, arm, step)
                if first is None:
                    first = row
                assert_paired(first, row)
                truth = row["truth"]
                meta = dict(seed=seed, arm=arm, step=step)
                summary = dict(**meta, success=int(truth.sum()), held3=int(row["held"].sum()),
                               policy_hash=str(row["policy_hash"]), scores=row["scores"].tolist(),
                               truth=truth.tolist(), held=row["held"].tolist())
                for head, (ver, cutoff) in verifiers.items():
                    curr = predictions(ver, cutoff, row["features"], row["scores"])
                    if head == "cold" and not np.array_equal(curr, row["scores"] > cutoff):
                        raise ValueError("Cold head differs from raw VLM")
                    summary[head] = dict(positive=int(curr.sum()), fp=int(curr @ (1 - truth)),
                                         tp=int(curr @ truth), predicted=curr.tolist())
                    if old is None:
                        continue
                    data = simulate(ver, cutoff, *paired_inputs(old, row))
                    both = np.r_[old["truth"], truth]
                    records.append(dict(**meta, head=head, gap=float(gain(data["before"])),
                                        true_gap=float(gain(both)), folds=evaluate(data, both)))
                checkpoints.append(summary)
                old = row
                print("analyzed", seed, arm, step, flush=True)
    summaries = {f"{h}_{a}": summarize([r for r in records if r["head"] == h and
                                       a in ("all", r["arm"])]) for h in HEADS for a in (*ARMS, "all")}
    return dict(task=v.TASK, starts=STARTS, checks=checks, checkpoints=checkpoints,
                fold_indices=[dict(query=q.tolist(), reference=r.tolist(), test=t.tolist())
                              for q, r, t in splits(len(STARTS))],
                summaries=summaries, pairs=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[251, 257])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    results = analyze(args.cache, args.seeds)
    v.core._write_json_atomic(args.out / "summary.json", results)


if __name__ == "__main__":
    main()
