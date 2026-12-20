"""Offline one-query test on matched starts. No environment steps or policy updates.

For every pair of adjacent checkpoints, use the later reward head for both.
Select on one half of the matched starts, evaluate on the other, then swap.
The two folds share policies and must not be treated as independent runs.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from cover import bidirectional_audit as ba
from cover.paths import RESULTS_DIR
from experiments.visual_audit.run_bidirectional_online import load_probe_verifier
from experiments.visual_audit.summarize_multitask_audit import SEEDS, TASKS

STRATEGIES = ("error_risk_gated", "cf_gain_gated")


def evaluate_fold(ver, cutoff, old, new, truths, rank, test, *, threshold=0.35, seed=0):
    if (not len(rank) or not len(test) or len(old) != len(new)
            or sorted([*rank, *test]) != list(range(len(old)))):
        raise ValueError("Need disjoint nonempty matched splits")
    records = [window[i] for window in (old, new) for i in rank]

    def gain(head):
        def rate(rows):
            return sum(head.predict_online(rows[i].feat, rows[i].score, cutoff)[0] for i in test) / len(test)
        return rate(new) - rate(old)

    # Complete both choices before exposing any labels, including the one selected.
    choices = {}
    for strategy in STRATEGIES:
        ctrl = ba.BidirectionalAuditController(strategy=strategy, window_size=len(rank),
                                               risk_threshold=threshold, seed=seed)
        choices[strategy] = ctrl.select(ver, cutoff, records)
    labels = np.asarray(truths, dtype=int)
    actual = float(labels[1, list(test)].mean() - labels[0, list(test)].mean())
    before = gain(ver)
    row = dict(true_gain=actual, gain_before=before, abs_error_before=abs(before - actual))
    for strategy, choice in choices.items():
        after, selection = before, None
        if choice is not None:
            rec, _, channel, diag = choice
            idx = next(i for i in rank if new[i] is rec)
            label = int(labels[1, idx])
            virtual = deepcopy(ver)
            ba._add_observation(virtual, cutoff, rec, label)
            after = gain(virtual)
            selection = dict(index=int(idx), channel=channel, risk=diag["cand_error_risk"],
                             expected_gain_loss=diag.get("expected_gain_loss"))
        row[strategy] = dict(selection=selection, gain_after=after, abs_error=abs(after - actual))
    return row


def summarize(rows):
    def idx(r, name):
        choice = r[name]["selection"]
        return choice["index"] if choice else None

    result = {"folds": len(rows),
              "different_choices": sum(idx(r, STRATEGIES[0]) != idx(r, STRATEGIES[1]) for r in rows)}
    for name in ("unchanged", *STRATEGIES):
        gains = np.array([r["gain_before"] if name == "unchanged" else r[name]["gain_after"] for r in rows])
        true = np.array([r["true_gain"] for r in rows])
        result[name] = dict(queries=sum(name != "unchanged" and idx(r, name) is not None for r in rows),
                            mae_pp=float(np.mean(np.abs(gains - true)) * 100),
                            false_progress=int(np.sum((gains > 1e-9) & (true <= 1e-9))),
                            claimed_progress=int(np.sum(gains > 1e-9)),
                            missed_progress=int(np.sum((gains <= 1e-9) & (true > 1e-9))))
    return result


def evaluate_saved(root: Path, task: str, seed: int):
    folder = root / ("error_risk_gated_5seeds" if task == "pick_cube" else f"multitask_visual_audit/{task}")
    base = f"{task}_seed{seed}"
    doc = json.loads((folder / f"{base}.json").read_text())
    protocol = doc["protocol"]
    with np.load(folder / "probes" / f"{base}_error_risk_gated.npz", allow_pickle=False) as z:
        starts = z["probe_seeds"].tolist()
        if (str(z["task"]) != task or int(z["seed"]) != seed or str(z["arm"]) != "error_risk_gated"
                or starts != protocol["probe_seeds"] or len(starts) != len(set(starts))
                or z["steps"].tolist() != protocol["progress_eps"] or float(z["cutoff"]) != doc["cutoff"]):
            raise ValueError(f"Probe metadata mismatch for {base}")
        features, scores, truths = z["features"], z["scores"], z["truths"]
        n = len(starts)
        halves = (list(range(n // 2)), list(range(n // 2, n)))
        rows = []
        for k, step in enumerate(z["steps"][1:], start=1):
            ver, cutoff = load_probe_verifier(z, step)

            def window(j):
                return [ba.OnlineEpisodeRecord(j*n+i, j*n+i, f, float(s), int(s > cutoff),
                                               0, 0, "probe")
                        for i, (f, s) in enumerate(zip(features[j], scores[j], strict=True))]

            old, new = window(k-1), window(k)
            for fold in range(2):
                values = evaluate_fold(ver, cutoff, old, new, truths[k-1:k+1], halves[fold], halves[1-fold],
                                       threshold=protocol["risk_threshold"], seed=seed + k*2 + fold)
                rows.append(dict(task=task, seed=seed, to_ep=int(step), rank_half=fold, **values))
    return protocol, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, protocols = [], []
    for task in TASKS:
        for s in SEEDS:
            protocol, items = evaluate_saved(args.results_root, task, s)
            protocols.append(protocol)
            rows.extend(items)
    for key in ("source_sha256", "risk_threshold", "probe_seeds", "progress_eps", "relabel_mode"):
        if any(p[key] != protocols[0][key] for p in protocols):
            raise ValueError(f"Mixed {key}")
    result = dict(overall=summarize(rows), protocol=protocols[0]["source_sha256"],
                  risk_threshold=protocols[0]["risk_threshold"], starts=protocols[0]["probe_seeds"],
                  by_task={task: summarize([r for r in rows if r["task"] == task]) for task in TASKS},
                  rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
