"""Fixed-review outcome audit on public videos. No actions or critic are inferred from videos."""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ("raw", "current", "random_history", "targeted_history")
BUDGETS = (8, 16)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_rollout(row):
    stem = Path(row["file_name"]).stem
    match = re.match(r"^(.+_originalsplit_[^_]+_index_\d+)", stem)
    if match is None:
        raise ValueError(f"Source rollout ID missing in {stem}")
    return match.group(1)


def grouped_split(rows, indices):
    """Use three independent successes as anchors and hold out source-rollout groups."""
    groups = defaultdict(list)
    for i in indices:
        groups[source_rollout(rows[i])].append(i)
    positive = [g for g, items in sorted(groups.items()) if any(rows[i]["reward"] == 5 for i in items)]
    negative = [g for g in sorted(groups) if g not in positive]
    rng = np.random.default_rng(37)
    rng.shuffle(positive)
    rng.shuffle(negative)
    anchors = [next(i for i in groups[g] if rows[i]["reward"] == 5) for g in positive[:3]]
    if len(anchors) != 3:
        raise ValueError("Three independent positive calibration examples are required")
    n_pos = max(1, round(0.3 * len(positive[3:])))
    n_neg = max(1, round(0.3 * len(negative)))
    held_groups = positive[3:3 + n_pos] + negative[:n_neg]
    train_groups = positive[3 + n_pos:] + negative[n_neg:]
    stream = [i for g in train_groups for i in groups[g]]
    held = [i for g in held_groups for i in groups[g]]
    return anchors, stream, held


def video_frames(path):
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        factor = 224 / max(stream.width, stream.height)
        width = max(2, round(stream.width * factor))
        height = max(2, round(stream.height * factor))
        frames = [
            frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
            for frame in video.decode(stream)
        ]
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    indices = np.linspace(0, len(frames) - 1, num=min(16, len(frames))).round().astype(int)
    return np.stack([frames[i] for i in indices])


def score_clips(root, rows, model_path, output):
    import torch
    import torch.nn.functional as F
    from lerobot.lerobot_types import TransitionKey

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "usb_insertion"))
    from usb_perception import USBScorer, VIDEO_KEY

    torch.set_num_threads(4)
    scorer = USBScorer(model_path, torch.device("cuda"))
    results, features = [], []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            video = video_frames(root / "videos" / row["file_name"])
            frames = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0)
            obs = scorer.encoder({
                TransitionKey.OBSERVATION: {VIDEO_KEY: frames},
                TransitionKey.COMPLEMENTARY_DATA: {"task": row["task"]},
            })[TransitionKey.OBSERVATION]
            scorer._last_pooler_output = None
            results.append(float(scorer.model.compute_reward(obs).item()))
            output_grid = scorer._last_pooler_output
            if output_grid is None:
                raise RuntimeError("Missing visual embeddings")
            t, h, w = obs["observation.topreward.video_grid_thw"][0].tolist()
            last = output_grid.float().reshape(t, h // 2, w // 2, -1)[-1]
            pooled = F.adaptive_avg_pool2d(last.permute(2, 0, 1), (2, 2)).flatten()
            features.append(F.normalize(pooled, dim=0).cpu().numpy())
            if (i + 1) % 20 == 0 or i + 1 == len(rows):
                print(f"Scored {i + 1}/{len(rows)}", flush=True)
    np.savez_compressed(output, scores=np.asarray(results), features=np.stack(features))


class Replay:
    def __init__(self, size):
        self.rewards = np.zeros(size, dtype=np.int8)
        self.dones = np.ones(size, dtype=bool)


def history_random(head, replay, rng):
    eligible = []
    for record in head.terminals.values():
        if record.confirmed_label is not None or not replay.rewards[record.index]:
            continue
        if head.head.alphas is None and head.head.E is not None:
            if 1.0 - float((head.head.E @ record.feature).max()) <= head.radius:
                continue
        eligible.append(record)
    return eligible[rng.integers(len(eligible))] if eligible else None


def run_stream(arm, head, indices, slots, labels, features, scores, threshold, rng):
    replay = Replay(len(indices))
    issued = []
    history_queries = 0
    for t, i in enumerate(indices):
        feature, score = features[i], scores[i]
        vlm_positive = score > threshold
        reward = int(vlm_positive) if arm == "raw" else head.propose(feature, score, threshold)[0]
        confirmed = None
        if t in slots and arm != "raw":
            if arm == "random_history":
                candidate = history_random(head, replay, rng)
            elif arm == "targeted_history":
                candidate = head.history_candidate(replay)
            else:
                candidate = None
            if candidate is None:
                confirmed = int(labels[i])
                head.add_label(feature, confirmed, hard=(reward != confirmed))
                reward = confirmed
            else:
                truth = int(labels[indices[candidate.index]])
                head.confirm_history(candidate, truth)
                history_queries += 1
            head.relabel(replay)
        replay.rewards[t] = reward
        if arm != "raw":
            head.remember(t, feature, vlm_positive, confirmed)
        issued.append(reward)
    return np.array(issued, dtype=bool), replay.rewards.astype(bool), history_queries


def classification(prediction, truth):
    return {
        "fp": int(np.count_nonzero(prediction & ~truth)),
        "positive": int(np.count_nonzero(prediction)),
        "tp": int(np.count_nonzero(prediction & truth)),
        "true_successes": int(np.count_nonzero(truth)),
    }


def evaluate(rows, scores, features, audit_class):
    labels = np.array([r["reward"] == 5 for r in rows])
    combinations, splits = [], {}
    for source in sorted({r["source"] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r["source"] == source]
        anchors, stream, held = grouped_split(rows, indices)
        e = features[anchors]
        distance = np.maximum(0.0, 1.0 - e @ e.T)
        np.fill_diagonal(distance, np.inf)
        radius = float(np.median(distance.min(axis=1)) / 2)
        threshold = float(np.nextafter(scores[anchors].min(), -np.inf))
        splits[source] = {"anchor": anchors, "stream": stream, "holdout": held, "threshold": threshold, "radius": radius}
        for seed in range(19, 29):
            for budget in BUDGETS:
                rng = np.random.default_rng(seed)
                order = rng.permutation(stream)
                slots = set(rng.choice(len(order), budget, replace=False).tolist())
                for arm in ARMS:
                    head = audit_class(radius, 0.1, seed=seed)
                    for anchor in e:
                        head.add_label(anchor, 1)
                    issued, replay, historical = run_stream(
                        arm, head, order, slots, labels, features, scores, threshold,
                        np.random.default_rng(seed + 100),
                    )
                    held_pred = np.array([
                        int(scores[i] > threshold) if arm == "raw" else head.propose(features[i], scores[i], threshold)[0]
                        for i in held
                    ], dtype=bool)
                    row = {"source": source, "seed": seed, "arm": arm, "budget": budget,
                           "queries": budget if arm != "raw" else 0, "history_queries": historical,
                           "stream_size": len(order), "holdout_size": len(held)}
                    for prefix, pred, target in (
                        ("issued", issued, labels[order]), ("replay", replay, labels[order]),
                        ("holdout", held_pred, labels[held]),
                    ):
                        row.update({prefix + "_" + k: v for k, v in classification(pred, target).items()})
                    near = np.array([rows[i]["reward"] == 4 for i in held])
                    row["holdout_near_miss_fp"] = int((held_pred & near).sum())
                    row["holdout_near_misses"] = int(near.sum())
                    combinations.append(row)
    return combinations, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cover-source", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.root / "manifest.json").read_text())["rows"]
    score_path = args.root / "scores.npz"
    if not score_path.exists():
        if args.model_path is None:
            parser.error("--model-path is required to score downloaded videos")
        score_clips(args.root, rows, args.model_path, score_path)
    sys.path.insert(0, str(args.cover_source.resolve()))
    from online_head_verify import DualSpeedCoVeR

    with np.load(score_path, allow_pickle=False) as file:
        scores, features = file["scores"], file["features"]
    if len(rows) != len(scores) or len(rows) != len(features) or not np.isfinite(scores).all():
        raise ValueError("Score file is inconsistent with the manifest")
    labels = [
        {**r, "source_rollout": source_rollout(r), "vlm_score": s}
        for r, s in zip(rows, scores.tolist(), strict=True)
    ]
    results, splits = evaluate(rows, scores, features, DualSpeedCoVeR)
    write_csv(args.root / "scores.csv", labels)
    write_csv(args.root / "pilot_results.csv", results)
    (args.root / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")
    print(f"Evaluated {len(rows)} real videos and {len(results)} fixed streams.")


if __name__ == "__main__":
    main()
