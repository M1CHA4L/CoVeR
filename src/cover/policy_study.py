"""Online finite-action USB insertion study on a cache of executed MuJoCo rollouts.

Each action specifies a socket-relative controller. The learner chooses from the
menu before seeing the chosen clip. It estimates a one-step reward for each action
from the current, possibly corrected, replay and samples a softmax policy. Each
evaluation integrates that policy over a separate table of executed rollouts.
"""

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ARMS = ("raw_vlm", "oracle", "current_only", "random_history", "cover_targeted")
FIXED = {"current_only", "random_history", "cover_targeted"}
TEMPERATURE = 0.16
UNIFORM_MIX = 0.12


@dataclass
class Dataset:
    features: np.ndarray
    scores: np.ndarray
    outcomes: np.ndarray
    splits: np.ndarray
    depth_mm: np.ndarray
    action_parameters: np.ndarray
    anchor_actions: np.ndarray


def load_dataset(path):
    with np.load(path, allow_pickle=False) as file:
        d = Dataset(**{name: file[name] for name in Dataset.__annotations__})
    d.splits = d.splits.astype(str)
    d.outcomes = d.outcomes.astype(str)
    if d.features.ndim != 3 or d.features.dtype.kind != "f":
        raise ValueError("features must be floating point [placements, actions, dimensions]")
    positions, actions, _ = d.features.shape
    if any(a.shape != (positions, actions) for a in (d.outcomes, d.scores, d.depth_mm)):
        raise ValueError("outcomes, scores and depth_mm must match the placement × action grid")
    if d.splits.shape != (positions,) or set(d.splits) != {"cal", "train", "eval"}:
        raise ValueError("each placement must belong to exactly one of cal, train or eval")
    if d.anchor_actions.shape != (positions,) or d.anchor_actions.dtype.kind not in "iu":
        raise ValueError("anchor_actions must give one integer per position")
    if d.action_parameters.shape != (actions, 2) or actions < 2:
        raise ValueError("action_parameters must be [actions, 2] with at least two actions")
    if not set(np.unique(d.outcomes)) <= {"full", "shallow", "other"}:
        raise ValueError("unrecognized outcome")
    if not all(np.isfinite(a).all() for a in (d.scores, d.depth_mm, d.action_parameters)):
        raise ValueError("scores, depths and controller parameters must be finite")
    if not np.allclose(np.linalg.norm(d.features, axis=-1), 1.0, atol=1e-4):
        raise ValueError("expected unit-length frozen features")
    cal = d.splits == "cal"
    if (cal.sum() < 2 or np.any(d.anchor_actions[~cal] != -1)
            or np.any(d.anchor_actions[cal] < 0) or np.any(d.anchor_actions[cal] >= actions)):
        raise ValueError("need at least two independent calibration placements with scripted anchors")
    return d


@dataclass
class Calibration:
    threshold: float
    radius: float
    features: np.ndarray
    scores: np.ndarray


def calibrate(d):
    positions = np.flatnonzero(d.splits == "cal")
    actions = d.anchor_actions[positions]
    if np.any(d.outcomes[positions, actions] != "full"):
        raise ValueError("a prespecified scripted calibration anchor did not fully insert")
    scores = d.scores[positions, actions].astype(np.float64)
    features = d.features[positions, actions]
    threshold = float(np.nextafter(scores.min(), -np.inf))
    distances = np.maximum(0.0, 1.0 - features @ features.T)
    np.fill_diagonal(distances, np.inf)
    radius = float(np.median(distances.min(axis=1)) / 2)
    return Calibration(threshold, radius, features, scores)


def default_source():
    src_cover = Path(__file__).resolve().parent
    if (src_cover / "risk_verify.py").is_file():
        return src_cover
    root = Path(__file__).resolve().parents[2]
    for path in (root / "src/cover", root / "experiments/panda_lift"):
        if (path / "risk_verify.py").is_file():
            return path
    return None


def load_cover(path):
    if path is None:
        from cover import risk_verify

        return risk_verify
    if not all((path / f).is_file() for f in ("risk_verify.py", "verify.py")):
        raise ValueError("--cover-source must point to CoVeR's src/cover directory")
    resolved = path.resolve()
    if resolved == Path(__file__).resolve().parent:
        from cover import risk_verify

        return risk_verify
    sys.path.insert(0, str(resolved))
    import risk_verify
    import verify

    if any(Path(m.__file__).resolve().parent != resolved for m in (risk_verify, verify)):
        raise RuntimeError("loaded unexpected CoVeR source directory")
    return risk_verify


def probabilities(actions, rewards, num_actions):
    # Beta(1,1) posterior mean of the terminal Bernoulli reward per action.
    visits = np.bincount(actions, minlength=num_actions)
    successes = np.bincount(actions, weights=rewards, minlength=num_actions)
    values = (successes + 1.0) / (visits + 2.0)
    weights = np.exp((values - values.max()) / TEMPERATURE)
    policy = (1 - UNIFORM_MIX) * weights / weights.sum() + UNIFORM_MIX / num_actions
    return policy


class Replay:
    def __init__(self, episodes):
        self.actions = np.empty(episodes, dtype=int)
        self.positions = np.empty(episodes, dtype=int)
        self.rewards = np.zeros(episodes, dtype=np.int8)
        self.dones = np.ones(episodes, dtype=bool)

    def policy(self, n, num_actions):
        return probabilities(self.actions[:n], self.rewards[:n], num_actions)


def schedule(seed, train_positions, episodes, warmup, budget):
    # Independent streams keep contexts, policy uniforms and review availability
    # paired across arms even when the selected actions or review targets diverge.
    context, behavior, slots, review = [np.random.default_rng(s)
                                        for s in np.random.SeedSequence(seed).spawn(4)]
    blocks = (episodes + len(train_positions) - 1) // len(train_positions)
    placement_order = np.concatenate([context.permutation(train_positions) for _ in range(blocks)])
    slots = set(slots.choice(np.arange(warmup, episodes), budget, replace=False).tolist())
    return placement_order[:episodes], behavior.random(episodes), slots, review


def random_novel_positive(verifier, replay, rng):
    eligible = []
    for record in verifier.terminals.values():
        if record.confirmed_label is None and replay.rewards[record.index]:
            _, distance = verifier._neighborhood(record.feature)
            if distance > verifier.radius:
                eligible.append(record)
    return eligible[rng.integers(len(eligible))] if eligible else None


def evaluate(d, c, seed, arm, episode, policy):
    pos = np.flatnonzero(d.splits == "eval")
    outcomes, scores = d.outcomes[pos], d.scores[pos].astype(np.float64)
    success = outcomes == "full"
    positive = scores > c.threshold

    def expectation(grid):
        return float((grid @ policy).mean())

    return {
        "seed": seed, "arm": arm, "episode": episode, "placements": len(pos),
        "actions": len(policy), "grid_cells": len(pos) * len(policy),
        "expected_full": expectation(success), "expected_shallow": expectation(outcomes == "shallow"),
        "expected_other": expectation(outcomes == "other"),
        "expected_raw_positive": expectation(positive), "expected_raw_score": expectation(scores),
        "expected_raw_fp_per_rollout": expectation(positive & ~success),
        "expected_depth_mm": expectation(d.depth_mm[pos]),
        "action_probabilities": json.dumps(policy.tolist()),
    }


def run_seed(d, c, source, args, seed, arm):
    n_actions = d.scores.shape[1]
    contexts, uniforms, slots, review_rng = schedule(
        seed, np.flatnonzero(d.splits == "train"), args.episodes, args.warmup, args.query_budget)
    replay = Replay(args.episodes)
    verifier = risk = None
    if arm in FIXED or arm == "adaptive_cover":
        verifier = source.RiskAwareRewards(c.radius, audit_probability=0.10)
        for feature in c.features:
            verifier.add_label(feature, 1)
    if arm == "adaptive_cover":
        risk = source.OnlineFalsePositiveRisk(c.threshold, target=0.05, step=0.1, audit_floor=0.10)

    initial = replay.policy(0, n_actions)
    checkpoints = [evaluate(d, c, seed, arm, 0, initial)]
    rows = []
    # Truth history is for measurement. Training accesses the oracle only through
    # query() and only after the query target has been frozen.
    truth_history = np.zeros(args.episodes, dtype=bool)
    online_queries = issued_positive = issued_fp = shallow_issued_fp = 0

    def query(index):
        return int(d.outcomes[replay.positions[index], replay.actions[index]] == "full")

    for t, (position, uniform) in enumerate(zip(contexts, uniforms, strict=True)):
        behavior = initial if t < args.warmup else replay.policy(t, n_actions)
        action = min(int(np.searchsorted(np.cumsum(behavior), uniform, side="right")), n_actions - 1)
        replay.positions[t], replay.actions[t] = position, action
        feature = d.features[position, action]
        score = float(d.scores[position, action])
        threshold = c.threshold if risk is None else risk.threshold
        vlm_positive = int(score > threshold)
        provisional = vlm_positive
        if verifier is not None:
            provisional, _ = verifier.decision(feature, vlm_positive)
        kind = ""
        target = current_label = label = None
        audit_probability = None
        if arm == "oracle":
            target, kind = t, "oracle"
        elif arm in FIXED and t in slots:
            record = None
            if arm == "random_history":
                record = random_novel_positive(verifier, replay, review_rng)
            elif arm == "cover_targeted":
                record = verifier.history_candidate(replay)
            target, kind = (record.index, "history") if record is not None else (t, "current")
        elif risk is not None:
            provisional, audit_probability, _ = verifier.propose(feature, score, threshold)
            if t < args.warmup:
                audit_probability = 0.0
            if review_rng.random() < audit_probability:
                target, kind = t, "current"
            elif t >= args.warmup and (t - args.warmup) % 10 == 0:
                record = verifier.history_candidate(replay)
                if record is not None:
                    target, kind = record.index, "history"

        revoked = restored = 0
        if target is not None:
            label = query(target)
            online_queries += 1
            if target == t:
                current_label = label
                if verifier is not None:
                    verifier.add_label(feature, label)
            else:
                verifier.confirm_history(verifier.terminals[target], label)
            if verifier is not None:
                revoked, restored = verifier.relabel(replay)
        # Follow upstream timing: reward was proposed before the query. A current
        # label overrides it immediately; historical labels revise existing replay.
        issued = int(current_label if current_label is not None else provisional)
        if risk is not None:
            risk.observe(accepted=provisional, probability=audit_probability, label=current_label, issued=issued)
        replay.rewards[t] = issued
        if verifier is not None:
            verifier.remember(t, feature, vlm_positive, current_label)

        outcome = d.outcomes[position, action]
        truth_history[t] = outcome == "full"
        issued_positive += issued
        false_positive = int(issued and not truth_history[t])
        issued_fp += false_positive
        shallow_issued_fp += int(issued and outcome == "shallow")
        replay_pos = replay.rewards[:t + 1] > 0
        rows.append({
            "seed": seed, "arm": arm, "episode": t + 1, "position": position, "action": action,
            "action_probability": behavior[action], "planned_offset_mm": d.action_parameters[action, 0],
            "planned_depth_mm": d.action_parameters[action, 1], "depth_mm": d.depth_mm[position, action],
            "outcome": outcome, "score": score, "threshold": threshold, "vlm_positive": vlm_positive,
            "provisional_reward": provisional, "issued_reward": issued, "issued_fp": false_positive,
            "issued_positive_count": issued_positive, "issued_fp_count": issued_fp,
            "issued_shallow_fp_count": shallow_issued_fp,
            "replay_positive_count": int(replay_pos.sum()),
            "replay_fp_count": int(np.count_nonzero(replay_pos & ~truth_history[:t + 1])),
            "revoked": revoked, "restored": restored, "fixed_query_slot": int(arm in FIXED and t in slots),
            "query_kind": kind, "queried_episode": target + 1 if target is not None else None,
            "queried_label": label, "online_queries": online_queries,
            "calibration_labels": 0 if arm == "oracle" else len(c.features),
            "adaptive_current_query_probability": audit_probability,
        })
        if (t + 1) % args.eval_every == 0 or t + 1 == args.episodes:
            checkpoints.append(evaluate(d, c, seed, arm, t + 1, replay.policy(t + 1, n_actions)))
    return rows, checkpoints


def divide(num, denom):
    return num / denom if denom else None


def summarize_seed(rows, checkpoints):
    first, final = checkpoints[0], checkpoints[-1]
    last = rows[-1]
    issued = last["issued_positive_count"]
    fp = last["issued_fp_count"]
    memory = last["replay_positive_count"]
    memory_fp = last["replay_fp_count"]
    return {
        "seed": last["seed"], "arm": last["arm"], "episodes": len(rows),
        "unique_train_cells": len({(r["position"], r["action"]) for r in rows}),
        "expected_full": final["expected_full"], "expected_shallow": final["expected_shallow"],
        "expected_raw_positive": final["expected_raw_positive"], "expected_raw_score": final["expected_raw_score"],
        "expected_full_change": final["expected_full"] - first["expected_full"],
        "expected_shallow_change": final["expected_shallow"] - first["expected_shallow"],
        "expected_raw_positive_change": final["expected_raw_positive"] - first["expected_raw_positive"],
        "expected_raw_score_change": final["expected_raw_score"] - first["expected_raw_score"],
        "train_full_fraction": sum(r["outcome"] == "full" for r in rows) / len(rows),
        "train_shallow_fraction": sum(r["outcome"] == "shallow" for r in rows) / len(rows),
        "issued_positive_count": issued, "issued_fp_count": fp, "issued_shallow_fp_count": last["issued_shallow_fp_count"],
        "issued_fp_fraction_of_positive": divide(fp, issued), "issued_fp_fraction_of_rollouts": fp / len(rows),
        "replay_positive_count": memory, "replay_fp_count": memory_fp,
        "replay_fp_fraction_of_positive": divide(memory_fp, memory),
        "replay_fp_fraction_of_rollouts": memory_fp / len(rows),
        "online_queries": last["online_queries"], "calibration_labels": last["calibration_labels"],
        "history_queries": sum(r["query_kind"] == "history" for r in rows),
        "current_queries": sum(r["query_kind"] == "current" for r in rows),
        "history_negative_labels": sum(r["query_kind"] == "history" and r["queried_label"] == 0 for r in rows),
        "revoked": sum(r["revoked"] for r in rows), "restored": sum(r["restored"] for r in rows),
    }


def summarize_arms(summaries, arms):
    output = []
    for arm in arms:
        group = [r for r in summaries if r["arm"] == arm]
        metric_names = [k for k in group[0] if k not in ("seed", "arm")]
        row = {"arm": arm, "seeds": len(group)}
        for metric in metric_names:
            values = [r[metric] for r in group if r[metric] is not None]
            row["mean_" + metric] = float(np.mean(values)) if values else None
        for which in ("issued", "replay"):
            numerator = sum(r[which + "_fp_count"] for r in group)
            denominator = sum(r[which + "_positive_count"] for r in group)
            row.update({which + "_fp_total": numerator, which + "_positive_total": denominator,
                        which + "_fp_fraction_pooled_positive": divide(numerator, denominator),
                        which + "_seeds_with_positive": sum(r[which + "_positive_count"] > 0 for r in group)})
        output.append(row)
    return output


def paired_contrasts(summaries, arms):
    # Bootstrap random training seeds. All contrasts are conditional on this one
    # physical rollout table and frozen model, with shared placements and anchors.
    metrics = ("expected_full", "expected_shallow", "expected_raw_positive", "expected_raw_score",
               "issued_fp_fraction_of_positive", "replay_fp_fraction_of_positive",
               "issued_fp_fraction_of_rollouts", "replay_fp_fraction_of_rollouts", "online_queries")
    by_arm = {arm: {r["seed"]: r for r in summaries if r["arm"] == arm} for arm in arms}
    pairs = [("cover_targeted", other) for other in ("raw_vlm", "current_only", "random_history", "oracle")]
    pairs.extend([("random_history", "current_only"), ("oracle", "raw_vlm")])
    if "adaptive_cover" in arms:
        pairs.extend([("adaptive_cover", "raw_vlm"), ("adaptive_cover", "cover_targeted")])
    output = []
    for arm, other in pairs:
        for metric in metrics:
            differences = [r[metric] - by_arm[other][s][metric] for s, r in by_arm[arm].items()
                           if r[metric] is not None and by_arm[other][s][metric] is not None]
            arr = np.array(differences)
            low = high = None
            if len(arr) >= 2:
                rng = np.random.default_rng(20261017)
                estimates = rng.choice(arr, size=(10000, len(arr)), replace=True).mean(axis=1)
                low, high = np.quantile(estimates, [0.025, 0.975])
            output.append({"arm": arm, "reference": other, "metric": metric, "seeds": len(arr),
                           "mean_paired_difference": float(arr.mean()) if len(arr) else None,
                           "bootstrap_95_low": low, "bootstrap_95_high": high})
    return output


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if args.seeds < 1 or args.episodes < 1 or args.eval_every < 1 or args.start_seed < 0:
        raise ValueError("seeds, episodes, and evaluation interval must be positive, and start seed nonnegative")
    if not 0 <= args.warmup <= args.episodes or not 0 <= args.query_budget <= args.episodes - args.warmup:
        raise ValueError("warmup and fixed query budget must fit in the training horizon")
    d = load_dataset(args.dataset)
    cal = calibrate(d)
    source = load_cover(args.cover_source)
    arms = (*ARMS, "adaptive_cover") if args.adaptive_cover else ARMS
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, evaluations, training = [], [], []
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        for arm in arms:
            rows, checkpoints = run_seed(d, cal, source, args, seed, arm)
            summaries.append(summarize_seed(rows, checkpoints))
            training.extend(rows)
            evaluations.extend(checkpoints)
    for name, records in (("train", training), ("eval", evaluations), ("seed_summary", summaries),
                          ("arm_summary", summarize_arms(summaries, arms)), ("paired", paired_contrasts(summaries, arms))):
        write_csv(args.output / (name + ".csv"), records)
    config = {
        "dataset": str(args.dataset), "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "cover_sha256": {name: hashlib.sha256((args.cover_source / name).read_bytes()).hexdigest()
                         for name in ("risk_verify.py", "verify.py")},
        "numpy": np.__version__, "arms": arms, "episodes": args.episodes, "first_seed": args.start_seed,
        "seeds": args.seeds, "warmup": args.warmup, "fixed_query_budget": args.query_budget,
        "eval_every": args.eval_every, "temperature": TEMPERATURE, "uniform_mix": UNIFORM_MIX,
        "positions_per_split": {key: int(np.sum(d.splits == key)) for key in ("cal", "train", "eval")},
        "action_parameters_mm": d.action_parameters.tolist(),
        "calibration": {"positive_examples": len(cal.features), "anchor_scores": cal.scores.tolist(),
                        "threshold": cal.threshold, "threshold_rule": "strictly above nextafter(min(anchor scores), -inf)",
                        "radius": cal.radius, "radius_rule": "0.5 × median leave-one-anchor-out nearest cosine distance"},
        "statistics": "Evaluation integrates policy probabilities over actions and equally weights held-out placements. "
                      "All training counts include every sequential episode exposure (cells may recur). Means weight "
                      "training seeds equally; pooled positive fractions additionally weight by positive exposure. "
                      "Paired percentile bootstrap uses 10,000 resamples of seed pairs and conditions on this cache. "
                      "Undefined positive-denominator ratios are blank, with valid seed counts in arm_summary.csv.",
        "fixed_review": "Uniform subset of suffix episodes, common across arms. Current-only always queries the current "
                        "episode. Both history arms consider unconfirmed positive replay episodes outside all labeled "
                        "neighborhoods. Random history selects uniformly, CoVeR selects the farthest. With no eligible "
                        "history, both query the current episode. All three share negative veto and conservative relabeling. "
                        "Fixed slots do not supply a propensity-based risk guarantee.",
        "adaptive_review": "Optional upstream soft-risk CoVeR uses novel/random current audits, delayed audit floor 0.10, "
                           "gray width 0.25, target 0.05, threshold step 0.1 and historical interval 10. Its budget varies.",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="NPZ of executed rollout cells")
    parser.add_argument("output", type=Path, help="directory for CSVs and config.json")
    parser.add_argument("--cover-source", type=Path, default=default_source(),
                        help="directory containing upstream verify.py and risk_verify.py")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seeds", type=int, default=10, help="number of independently initialized paired seeds")
    parser.add_argument("--start-seed", type=int, default=19)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--query-budget", type=int, default=16, help="exact online queries per fixed-budget arm")
    parser.add_argument("--eval-every", type=int, default=12)
    parser.add_argument("--adaptive-cover", action="store_true", help="also run upstream adaptive soft-risk review")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
