"""Paired live dual-camera visual SAC forks for localized Correction Head & strong baselines.

Shares a 60-episode prefix per (task, seed) under the localized Correction Head, then forks
into 5 strictly paired arms at episodes 60, 70, 80, 90 (4 budget-matched queries, future-only
rewards on ep 61..100, disjoint 12-start query panels):
  - static    : Localized head, 0 online queries after ep 60
  - orig_risk : Original global head (same initial 5 anchors + 6 prefix labels) + Error Risk
  - risk      : Strong Baseline 1 — Localized head + Error Risk
  - idrl      : Strong Baseline 2 — Localized head + IDRL (GP gap mutual information)
  - fragility : Our Method — Localized head + Smooth Boundary-Weighted Relative Fragility
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from cover import bidirectional_audit as ba
from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from experiments.visual_audit import localized_gain_query as lgq
from experiments.visual_audit import run_bidirectional_online as rb

TIMES: tuple[int, ...] = (60, 70, 80, 90)
EPISODES: int = 100
PROGRESS: tuple[int, ...] = (40, 50, *TIMES, EPISODES)
ARMS: tuple[str, ...] = ("static", "orig_risk", "risk", "idrl", "fragility")


def panels(forbidden: list[int]) -> dict[int, list[int]]:
    starts = {ep: list(range(12001 + 12 * i, 12013 + 12 * i)) for i, ep in enumerate(TIMES)}
    if set(sum(starts.values(), [])).intersection(forbidden):
        raise ValueError("Query starts overlap train/demo/eval/probe")
    return starts


def _fit_head(
    mode: str,
    radius: float,
    seed: int,
    anchor_feats: np.ndarray,
    anchor_scores: list[float],
    cutoff: float,
    history: list[dict[str, Any]],
    indices: list[int],
) -> DualSpeedCoVeR:
    if mode == "localized":
        ver = DualSpeedCoVeR.make_localized(radius, 0.10, seed=seed, hard_weight=2.0)
    elif mode == "calibrated":
        ver = DualSpeedCoVeR.make_calibrated(radius, 0.10, seed=seed, hard_weight=2.0)
    else:
        raise ValueError(f"Unknown head mode: {mode}")
    ap = float(len(indices) / max(1, len(history)))
    for fv, sc in zip(anchor_feats, anchor_scores, strict=True):
        pr = vlm_prior_from_score(float(sc), cutoff, scale=ver.prior_scale)
        ver.add_label(fv, 1, vlm_prior=pr, vlm_positive=(float(sc) > cutoff), is_anchor=True, audit_prob=1.0)
    for pos in indices:
        pm = history[pos]
        pr = vlm_prior_from_score(float(pm["score"]), cutoff, scale=ver.prior_scale)
        ver.add_label(
            pm["feat"],
            int(pm["truth"]),
            hard=(int(pm["raw_rew"]) != int(pm["truth"])),
            vlm_prior=pr,
            vlm_positive=(int(pm["raw_rew"]) > 0),
            is_anchor=False,
            audit_prob=ap,
        )
    return ver


def audit_panel(
    ver: DualSpeedCoVeR,
    cutoff: float,
    old: list[ba.OnlineEpisodeRecord] | None,
    new: list[ba.OnlineEpisodeRecord] | None,
    selector: str,
    seed: int,
    answer_fn,
) -> dict[str, Any]:
    if selector == "static":
        return {"before": None, "after": None}
    assert old is not None and new is not None
    event: dict[str, Any] = {"before": lgq.gain(ver, cutoff, old, new)}
    scores = lgq.rank(ver, cutoff, old, new)
    idx = lgq.select(selector, scores, seed)
    pred = int(ver.predict_online(new[idx].feat, new[idx].score, cutoff)[0])
    y = int(answer_fn(idx))
    if y not in (0, 1):
        raise ValueError("Expected a binary answer")
    ba._add_observation(ver, cutoff, new[idx], y)
    event.update(
        index=int(idx),
        label=y,
        predicted=pred,
        risk=float(scores["risk"][idx]),
        idrl=float(scores["idrl"][idx]),
        fragility=float(scores["fragility"][idx]),
        panel_fragility_anchor=float(scores["panel_fragility_anchor"]),
        panel_fragility_ratio=float(scores["panel_fragility_ratio"]),
        choices={m: int(lgq.select(m, scores, seed)) for m in lgq.METHODS},
        after=lgq.gain(ver, cutoff, old, new),
    )
    return event


def check_trace(prefix: list[dict], log: list[dict], replay: list[int], acquired: int, expected: int) -> None:
    if prefix != log[: len(prefix)] or [x["reward"] for x in log] != replay or acquired != expected:
        raise ValueError("Prefix, replay, or label count changed")


def observe(trial, ev, starts, ver, cutoff, score):
    with torch.random.fork_rng(devices=trial.devices):
        _, obs = rb._eval_and_score(
            trial.task, ev, trial.agent, trial.device, starts, scorer_fn=score, ver=ver, cutoff=cutoff
        )
    return lgq.records(obs["_features"], obs["_scores"], cutoff), obs["truths"]


def score_holdout(trial, ver, cutoff) -> dict[str, Any]:
    before, now = trial.progress_probes[-2:]
    rows_old = lgq.records(before["_features"], before["_scores"], cutoff)
    rows_new = lgq.records(now["_features"], now["_scores"], cutoff)
    po = lgq.predict(ver, cutoff, rows_old)
    pn = lgq.predict(ver, cutoff, rows_new)
    yo = np.asarray(before["truths"], dtype=int)
    yn = np.asarray(now["truths"], dtype=int)
    n = float(len(yn))
    est = float((pn.sum() - po.sum()) / n)
    truth = float((yn.sum() - yo.sum()) / n)
    sat0 = int((int(po.sum()) + int(pn.sum()) == 0) and (int(yo.sum()) + int(yn.sum()) > 0))
    rec_drop = int((int(po.sum()) > int(pn.sum())) and (int(yo.sum()) > int(yn.sum())))
    return {
        "true_gap": truth,
        "est_gap": est,
        "old_pos": int(po.sum()),
        "new_pos": int(pn.sum()),
        "saturated_zero": sat0,
        "recovered_drop": rec_drop,
    }


def advance(trial, env, ev, ver, cutoff, score, until, arm_name, history=None) -> None:
    while len(trial.log) < until:
        roll = trial.rollout(env)
        sc, feat = score(rb.px.clip_from_pixel_obs(roll[0], trial.h))
        raw = int(sc > cutoff)
        reward = raw if ver is None else int(ver.predict_online(feat, sc, cutoff)[0])
        ep, idx = trial.append_rollout(roll, float(reward), raw=raw, score=sc)
        if history is not None:
            history.append(dict(ep=ep, ep_idx=idx, score=sc, feat=feat, raw_rew=raw))
        trial.train_and_eval(ev, arm_name, ep, progress_eps=PROGRESS, scorer_fn=score, ver=ver, cutoff=cutoff)


def prepare(task: str, seed: int, device: torch.device, env, ev, score):
    base = rb.OnlineTrial(task, seed, device, env, ev, EPISODES, demo_count=10, anchor_count=5)
    starts = panels([*base.ids, *base.starts, *base.eval_seeds, *base.final_seeds, *base.probe_seeds])
    pairs = [score(c) for c in base.anchors]
    a_scores = [float(s) for s, _ in pairs]
    cutoff = rb.anchor_cutoff(a_scores)
    a_feats = np.stack([f for _, f in pairs])
    dist = np.maximum(0.0, 1.0 - a_feats @ a_feats.T)
    np.fill_diagonal(dist, np.inf)
    radius = float(max(1e-6, float(np.median(dist.min(axis=1)) / 2.0)))

    history: list[dict[str, Any]] = []
    advance(base, env, ev, None, cutoff, score, 12, "prefix", history)
    indices = sorted(int(i) for i in np.random.default_rng(seed + 909).choice(12, 6, replace=False).tolist())
    for i in indices:
        history[i]["truth"] = base.log[i]["truth"]

    ver_loc = _fit_head("localized", radius, seed, a_feats, a_scores, cutoff, history, indices)
    ver_orig = _fit_head("calibrated", radius, seed, a_feats, a_scores, cutoff, history, indices)

    advance(base, env, ev, ver_loc, cutoff, score, 50, "prefix")
    old_60, _ = observe(base, ev, starts[60], ver_loc, cutoff, score)
    advance(base, env, ev, ver_loc, cutoff, score, 60, "prefix")
    new_60, answers_60 = observe(base, ev, starts[60], ver_loc, cutoff, score)
    return (base, ver_loc, ver_orig, cutoff, radius, starts, [i + 1 for i in indices], old_60, new_60, answers_60)


def fork_arm(prepared, env, ev, score, arm: str) -> dict[str, Any]:
    base, ver_loc, ver_orig, cutoff, _, starts, _, old_60, new_60, answers_60 = prepared
    trial = base.clone_for_fork()
    use_orig = arm == "orig_risk"
    selector = "risk" if use_orig else arm
    base_ver = ver_orig if use_orig else ver_loc
    ver = deepcopy(base_ver)

    events: list[dict[str, Any]] = []
    for ep in TIMES:
        if selector == "static":
            if ep != TIMES[0]:
                advance(trial, env, ev, ver, cutoff, score, ep, arm)
            old_p = new_p = answers_p = None
        elif ep == TIMES[0]:
            old_p, new_p, answers_p = old_60, new_60, answers_60
        else:
            old_p, _ = observe(trial, ev, starts[ep], ver, cutoff, score)
            advance(trial, env, ev, ver, cutoff, score, ep, arm)
            new_p, answers_p = observe(trial, ev, starts[ep], ver, cutoff, score)

        h_before = score_holdout(trial, ver, cutoff)
        ev_rec = audit_panel(
            ver,
            cutoff,
            old_p,
            new_p,
            selector,
            trial.seed * 1000 + ep,
            (answers_p.__getitem__ if answers_p is not None else None),
        )
        h_after = score_holdout(trial, ver, cutoff)
        ev_rec.update(
            ep=int(ep),
            true_gap=h_before["true_gap"],
            eval_before=h_before["est_gap"],
            eval_after=h_after["est_gap"],
            eval_sat0_before=h_before["saturated_zero"],
            eval_sat0_after=h_after["saturated_zero"],
            eval_rec_drop_after=h_after["recovered_drop"],
            eval_old_pos_after=h_after["old_pos"],
            eval_new_pos_after=h_after["new_pos"],
        )
        events.append(ev_rec)

    advance(trial, env, ev, ver, cutoff, score, EPISODES, arm)
    steps = int(trial.agent.pixel_actor_steps)
    replay = [int(round(float(trial.buf.rewards[trial.buf.terminal_index(r["buf_idx"])].item()))) for r in trial.log]
    acquired = len(ver.head.labels) - len(base_ver.head.labels)
    check_trace(base.log, trial.log, replay, acquired, 0 if selector == "static" else len(TIMES))
    if trial.starts != base.starts or not steps or len(trial.log) != EPISODES:
        raise ValueError("Invalid SAC run")

    test = trial.progress_probes[-1]
    tail = trial.log[TIMES[0] :]
    return {
        "head_mode": "orig_global" if use_orig else "localized",
        "selector": selector,
        "held": trial.held["100"],
        "queries": int(acquired),
        "events": events,
        "actor_steps": steps,
        "probe": int(sum(test["truths"])),
        "probe_n": int(len(test["truths"])),
        "final_ver": test["ver_metrics"],
        "last5": int(sum(c["terminal"] for c in trial.curve[-5:])),
        "last5_n": int(sum(c["n"] for c in trial.curve[-5:])),
        "curve": trial.curve,
        "autonomous": int(sum(r["truth"] for r in tail)),
        "autonomous_n": int(len(tail)),
        "fp": int(sum(int(r["reward"] and not r["truth"]) for r in tail)),
        "fn": int(sum(int(not r["reward"] and r["truth"]) for r in tail)),
        "panels": [
            {"ep": int(p["ep"]), "success": int(sum(p["truths"])), "positive": int(sum(p["ver_preds"]))}
            for p in trial.progress_probes
        ],
        "log": trial.log,
    }


def run_seed(task: str, seed: int, device: torch.device, scorer, out: Path, *, resume: bool = False) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{task}_seed{seed}.json"
    runner_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rules_sha = hashlib.sha256(Path(lgq.__file__).read_bytes()).hexdigest()
    source_sha = rb._source_id()
    if resume and path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if (
            cached.get("task") == task
            and int(cached.get("seed", -1)) == int(seed)
            and list(cached.get("arms", {}).keys()) == list(ARMS)
            and cached.get("source") == source_sha
            and cached.get("runner_sha") == runner_sha
            and cached.get("rules_sha") == rules_sha
        ):
            print(f"[resume] Verified & loaded {path}", flush=True)
            return cached
        raise ValueError(f"Cached run mismatch at {path}. Use a fresh --out directory.")

    t0 = time.monotonic()
    score = rb._make_scorer_fn(scorer, task, [device] if device.type == "cuda" else [])
    with rb.make_task_env(task, render_size=128) as env, rb.make_task_env(task, render_size=128) as ev:
        prepared = prepare(task, seed, device, env, ev, score)
        base, _, _, cutoff, radius, starts, audited, *_ = prepared
        doc: dict[str, Any] = {
            "task": task,
            "seed": int(seed),
            "source": source_sha,
            "runner_sha": runner_sha,
            "rules_sha": rules_sha,
            "cutoff": float(cutoff),
            "radius": float(radius),
            "demo_ids": list(base.ids),
            "audit_panels": {str(k): v for k, v in starts.items()},
            "initial_queries": list(audited),
            "probe_starts": list(base.probe_seeds),
            "held_starts": list(base.final_seeds),
            "eval_starts": list(base.eval_seeds),
            "updates": int(base.updates),
            "arms": {},
        }
        for arm in ARMS:
            with torch.random.fork_rng(devices=base.devices):
                arm_res = fork_arm(prepared, env, ev, score, arm)
            doc["arms"][arm] = arm_res
            doc["seconds"] = float(time.monotonic() - t0)
            print(
                f"DONE {task} s={seed} {arm:10s} | held={arm_res['held']['terminal']}/12 "
                f"probe={arm_res['probe']}/24 last5={arm_res['last5']}/45 "
                f"tail_fp={arm_res['fp']} tail_fn={arm_res['fn']}",
                flush=True,
            )
            path.with_suffix(".partial").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

        if len({r["actor_steps"] for r in doc["arms"].values()}) != 1:
            raise ValueError("Actor update counts differ across arms")
        path.with_suffix(".partial").replace(path)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="place_in_bin", choices=sorted(rb.TASK_SPECS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=[251, 257, 263, 269, 271])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("results/localized_gain_audit/live"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested --device {args.device} but CUDA is unavailable.")
    device = torch.device(args.device)
    scorer = None
    out_dir = args.out / args.task

    for s in args.seeds:
        path = out_dir / f"{args.task}_seed{s}.json"
        if args.resume and path.exists():
            run_seed(args.task, s, device, scorer, out_dir, resume=True)
            continue
        if scorer is None:
            from cover.usb_perception import USBScorer

            scorer = USBScorer(rb.MODEL_PATH, device)
        run_seed(args.task, s, device, scorer, out_dir, resume=args.resume)


if __name__ == "__main__":
    main()
