"""Fit a fixed task threshold on separate scripted clips before collecting any policy data."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core


def select_threshold(scores, labels):
    """Maximize balanced accuracy for strict >, breaking ties by fewer false positives."""
    x = np.asarray(scores, dtype=float)
    y = np.asarray(labels)
    if (x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all()
            or set(y.tolist()) != {0, 1}):
        raise ValueError("Need one finite score per binary label and both classes")
    pos = int(y.sum())
    neg = len(y) - pos
    candidates = []
    for threshold in [np.nextafter(x.min(), -np.inf), *np.unique(x)]:
        predicted = x > threshold
        fp = int(np.sum(predicted & (y == 0)))
        tp = int(np.sum(predicted & (y == 1)))
        numerator = tp * neg + (neg - fp) * pos
        candidates.append(((numerator, -fp), dict(
            threshold=float(threshold), balanced_accuracy=numerator / (2 * pos * neg),
            tp=tp, fp=fp, tn=neg-fp, fn=pos-tp,
        )))
    return max(candidates, key=lambda item: item[0])[1]


def validate_calibration(fit, task):
    rows = fit["rows"]
    if (fit["task"] != task or fit["instruction"] != core.TASK_SPECS[task]["instruction"]
            or fit["backend"] != "qwen_visual"
            or fit["rule"] != "balanced_accuracy_then_fewer_FP_strict_gt"
            or [r["reset"] for r in rows] != list(core.THRESHOLD_SEEDS)):
        raise ValueError(f"Invalid calibration protocol for {task}")
    recomputed = select_threshold([r["score"] for r in rows], [r["truth"] for r in rows])
    if any(fit[k] != value for k, value in recomputed.items()):
        raise ValueError(f"Stored threshold or counts disagree with calibration data for {task}")
    return fit["threshold"]


def collect(task, env, reset_seed, profile):
    spec = core.TASK_SPECS[task]
    h = spec["horizon"]
    rng = np.random.default_rng(reset_seed + 40000)
    _, info = env.reset(seed=reset_seed)
    frames = [core.two_view_frame(task, env)]
    stop = int(rng.integers(2, 10))
    for step in range(1, h + 1):
        if profile == "random":
            action = rng.uniform(-1., 1., size=spec["action_dim"]).astype(np.float32)
        elif profile == "partial" and step > stop:
            action = np.zeros(spec["action_dim"], dtype=np.float32)
            if task == "place_in_bin":
                action[-1] = 1.
        else:
            action = core.expert_action(task, info, step, rng)
        _, _, done, truncated, info = env.step(action)
        if (done or truncated) and step < h:
            raise RuntimeError(f"Unexpected early stop on calibration reset {reset_seed}")
        if step % 6 == 0 or step == h:
            frames.append(core.two_view_frame(task, env))
    return np.stack(frames), int(info["is_success"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", default=core.DEFAULT_TASKS, choices=tuple(core.TASK_SPECS))
    parser.add_argument("--read-threshold", action="store_true",
                        help="Validate one saved calibration file and print the cutoff without loading Qwen")
    args = parser.parse_args()
    if args.read_threshold:
        if len(args.tasks) != 1:
            parser.error("--read-threshold needs one task")
        task = args.tasks[0]
        fit = json.loads((args.output / (task + ".json")).read_text())
        print(validate_calibration(fit, task))
        return
    torch.set_num_threads(2)
    scorer = core.USBScorer(core.DEFAULT_MODEL, torch.device("cuda"))
    for task in args.tasks:
        rows = []
        instruction = core.TASK_SPECS[task]["instruction"]
        with core.make_task_env(task, render_size=128) as env:
            for i, reset in enumerate(core.THRESHOLD_SEEDS):
                profile = ("expert", "partial", "random")[i % 3]
                video, label = collect(task, env, reset, profile)
                score, _ = core._score_and_embed(scorer, None, video, instruction, "qwen_visual")
                rows.append(dict(reset=reset, profile=profile, score=score, truth=label))
        fit = select_threshold([r["score"] for r in rows], [r["truth"] for r in rows])
        output = dict(task=task, instruction=instruction, backend="qwen_visual", rows=rows,
                      rule="balanced_accuracy_then_fewer_FP_strict_gt", **fit)
        core._write_json_atomic(args.output / (task + ".json"), output)
        print(task, fit, flush=True)


if __name__ == "__main__":
    main()
