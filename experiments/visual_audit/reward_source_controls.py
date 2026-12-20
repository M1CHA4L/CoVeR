"""Terminal-only reward controls in the paired visual SAC protocol."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
import subprocess
import tempfile
import hashlib
import json
from pathlib import Path

import numpy as np

TASKS = ("usb_insertion", "place_in_bin", "push_cube")
SOURCES = ("separate", "demo")


def demo_examples(images):
    """One known unfinished reset and one terminal per successful demonstration."""
    if images.ndim != 5 or images.shape[1] < 2 or not len(images):
        raise ValueError("Need a reset and terminal per demonstration")
    x = np.concatenate([images[:, 0], images[:, -1]])
    return x, np.repeat(np.array([0, 1], np.int32), len(images))


def verify_data_ids(source, ids, demo_ids, forbidden):
    if len(set(ids)) != len(ids) or set(ids).intersection(forbidden):
        raise ValueError("Duplicate or non-disjoint reward examples")
    if source == "demo" and list(ids) == list(demo_ids):
        return
    if source == "separate" and not set(ids).intersection(demo_ids):
        return
    raise ValueError("Wrong source for reward examples")


def terminal_frame(clip):
    frame = np.asarray(clip)[-1]
    if frame.shape != (128, 256, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected two side-by-side RGB images, uint8")
    return np.ascontiguousarray(frame)


def replay_errors(rows):
    return (sum(int(r["truth"] == 0 and r["reward"] == 1) for r in rows),
            sum(int(r["truth"] == 1 and r["reward"] == 0) for r in rows))


def prepare(task, seed, root):
    from experiments.visual_audit import calibrate_prior as cp
    from experiments.visual_audit import run_bidirectional_online as online

    px = online.px
    forbidden = set(px.visual_schedule(seed + 7701, 100, "legacy"))
    forbidden.update(online.EVAL_SEEDS, online.core.FINAL_SEEDS, online.make_probe_seeds(24))
    h = int(online.TASK_SPECS[task]["horizon"])
    folder = root / "data"
    folder.mkdir(exist_ok=True, parents=True)
    with online.make_task_env(task, render_size=128) as env:
        demos, anchors, demo_ids = px.collect_pixel_demos_and_anchors(
            task, env, seed, demo_count=10, anchor_count=5)
        images = np.concatenate([demos.obs[k].numpy() for k in px.IMAGE_KEYS], axis=-1)
        images = images.transpose(0, 2, 3, 1).reshape(10, h+1, 128, 256, 3)
        for i, clip in enumerate(anchors):
            np.testing.assert_array_equal(images[i, -1], terminal_frame(clip))
        if any(env.reset(seed=s)[1].get("is_success", False) for s in demo_ids):
            raise ValueError("A demonstration started in a successful state")
        extra_ids = list(cp.core.THRESHOLD_SEEDS)
        profiles = ("expert", "partial", "random")
        extra = [cp.collect(task, env, s, profiles[i % 3]) for i, s in enumerate(extra_ids)]
    for source, ids, (x, y) in (
        ("demo", demo_ids, demo_examples(images)),
        ("separate", extra_ids, (np.stack([terminal_frame(c) for c, _ in extra]),
                                 np.array([label for _, label in extra], np.int32))),
    ):
        verify_data_ids(source, ids, demo_ids, forbidden)
        path = folder / f"{task}_{source}.npz"
        np.savez_compressed(path, x=x, y=y, ids=ids)
        meta = dict(task=task, seed=seed, source=source, ids=ids, demo_ids=demo_ids,
                    positive=int(y.sum()), negative=int(len(y)-y.sum()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")
        print(task, source, meta["positive"], "positive", meta["negative"], "negative", flush=True)


def verify_direct(arm):
    if arm["total_queries"] or arm["probe_all_raw_metrics"] != arm["probe_all_ver_metrics"]:
        raise ValueError("Unexpected classifier correction")
    for r in arm["log"]:
        if not (int(r["score"] > 0) == r["raw"] == r["reward"] == r["replay_final"]):
            raise ValueError("An online reward differs from the classifier output")


@contextmanager
def classifier(args, model_file):
    # The original JAX implementation and SAC use different Python environments.
    with tempfile.TemporaryDirectory() as home:
        cache = Path(home, ".serl")
        cache.mkdir()
        (cache / "resnet10_params.pkl").symlink_to(args.serl_params.resolve(strict=True))
        env = dict(os.environ, PYTHONPATH=str(args.serl_launcher.resolve(strict=True)),
                   HOME=home, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
                   XLA_PYTHON_CLIENT_PREALLOCATE="false")
        worker = Path(__file__).with_name("hilserl_reward_worker.py")
        cmd = [str(args.jax_python), "-u", str(worker), "serve", str(model_file)]
        with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as pipe:
            class DirectClassifier:
                @staticmethod
                def score_and_feature(clip, **kwargs):
                    # No task text, state, actions or labels are passed to the worker.
                    pipe.stdin.write(terminal_frame(clip).tobytes())
                    pipe.stdin.flush()
                    response = pipe.stdout.readline()
                    if not response:
                        raise RuntimeError("HIL-SERL reward worker stopped")
                    logit = float(response)
                    if not np.isfinite(logit):
                        raise ValueError("Invalid classifier logit")
                    # The direct arm never fits a head. Supply normalized class
                    # probabilities to satisfy the common scorer interface.
                    p = 1.0 / (1.0 + np.exp(-np.clip(logit, -80, 80)))
                    feat = np.asarray([1-p, p], np.float32)
                    return logit, feat / np.linalg.norm(feat)

            try:
                yield DirectClassifier()
            finally:
                pipe.stdin.close()
            if pipe.wait() != 0:
                raise RuntimeError("HIL-SERL reward worker failed")


def run_control(args, task, source):
    import torch
    from experiments.visual_audit import run_bidirectional_online as online

    checkpoint = args.root / "models" / f"{task}_{source}.npz"
    stats = json.loads(checkpoint.with_suffix(".json").read_text())
    data = stats["data"]
    if (data["source"], data["task"], data["seed"]) != (source, task, args.seed):
        raise ValueError("Wrong model for condition")
    path = args.root / source / task / f"{task}_seed{args.seed}.json"
    if path.exists():
        raise FileExistsError(path)
    with classifier(args, checkpoint) as scorer:
        # raw_vlm is the existing direct-logit route, with no calibration,
        # queries, corrections or replay edits. Use a fixed p > 0.5 cutoff.
        doc = online.run_seed(task, args.seed, torch.device(args.device), scorer,
                              episodes=100, prefix_k=0, online_budget=0, arms=["raw_vlm"],
                              cutoff_override=0.0)
    arm = doc["arms"]["raw_vlm"]
    verify_direct(arm)
    if data["demo_ids"] != doc["demo_ids"]:
        raise ValueError("Demonstration ids changed")
    doc["reward_source"] = "hilserl_resnet_" + source
    doc["classifier"] = stats
    doc["control_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path.parent.mkdir(exist_ok=True, parents=True)
    path.with_suffix(".tmp").write_text(json.dumps(doc, indent=2)+"\n")
    path.with_suffix(".tmp").replace(path)
    print("Finished", task, source, arm["held"]["100"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/reward_source_ablation"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--seed", type=int, default=251)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--jax-python", type=Path)
    parser.add_argument("--serl-launcher", type=Path)
    parser.add_argument("--serl-params", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if not args.prepare and not all((args.jax_python, args.serl_launcher, args.serl_params)):
        parser.error("Please supply --jax-python, --serl-launcher and --serl-params")
    for task in args.tasks:
        if args.prepare:
            prepare(task, args.seed, args.root)
        else:
            for source in args.sources:
                run_control(args, task, source)


if __name__ == "__main__":
    main()
