"""Paired, live SAC forks for testing ungated queries in MuJoCo.

Do not use an evaluation trajectory as a training label. Each scheduled
query sees a fresh pair of matched autonomous panels, with its own starts.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from cover import bidirectional_audit as ba
from experiments.visual_audit import gain_query as g
from experiments.visual_audit import run_bidirectional_online as rb

TIMES = (60, 70, 80, 90)
EPISODES = 100
PROGRESS = (40, 50, *TIMES, EPISODES)


def panels(forbidden):
    starts = {ep: list(range(12001+12*i, 12013+12*i)) for i, ep in enumerate(TIMES)}
    if set(sum(starts.values(), [])).intersection(forbidden):
        raise ValueError("Query starts overlap train/demo/eval")
    return starts


def audit(ver, cutoff, old, new, method, seed, answer):
    event = dict(before=g.gain(ver, cutoff, old, new))
    if method != "static":
        scores = g.rank(ver, cutoff, old, new)
        i = g.select(method, scores, seed)
        pred = int(ver.predict_online(new[i].feat, new[i].score, cutoff)[0])
        y = int(answer(i))
        if y not in (0, 1):
            raise ValueError("Expected a binary answer")
        ba._add_observation(ver, cutoff, new[i], y)
        event.update(index=i, label=y, predicted=pred, risk=float(scores["risk"][i]),
                     cf_max=float(max(scores["cf"])), cf=float(scores["cf"][i]),
                     choices={m: g.select(m, scores, seed) for m in g.METHODS})
    event["after"] = g.gain(ver, cutoff, old, new)
    return event


def check_trace(prefix, log, replay, acquired, expected):
    if (prefix != log[:len(prefix)] or [x["reward"] for x in log] != replay
            or acquired != expected):
        raise ValueError("Prefix, replay, or label count changed")


def observe(trial, ev, starts, ver, cutoff, score):
    with torch.random.fork_rng(devices=trial.devices):
        _, obs = rb._eval_and_score(trial.task, ev, trial.agent, trial.device, starts,
                                    scorer_fn=score, ver=ver, cutoff=cutoff)
    return g.records(obs["_features"], obs["_scores"], cutoff), obs["truths"]


def score_holdout(trial, ver, cutoff):
    before, now = trial.progress_probes[-2:]
    rows = [g.records(p["_features"], p["_scores"], cutoff) for p in (before, now)]
    truth = (sum(now["truths"])-sum(before["truths"])) / len(now["truths"])
    return truth, g.gain(ver, cutoff, *rows)


def advance(trial, env, ev, ver, cutoff, score, until, method, history=None):
    while len(trial.log) < until:
        roll = trial.rollout(env)
        sc, feat = score(rb.px.clip_from_pixel_obs(roll[0], trial.h))
        raw = int(sc > cutoff)
        reward = raw if ver is None else int(ver.predict_online(feat, sc, cutoff)[0])
        ep, idx = trial.append_rollout(roll, float(reward), raw=raw, score=sc)
        if history is not None:
            history.append(dict(ep=ep, ep_idx=idx, score=sc, feat=feat, raw_rew=raw))
        trial.train_and_eval(ev, method, ep, progress_eps=PROGRESS, scorer_fn=score,
                             ver=ver, cutoff=cutoff)


def prepare(task, seed, device, env, ev, score):
    base = rb.OnlineTrial(task, seed, device, env, ev, EPISODES, demo_count=10, anchor_count=5)
    starts = panels([*base.ids, *base.starts, *base.eval_seeds, *base.final_seeds, *base.probe_seeds])
    pairs = [score(c) for c in base.anchors]
    scores = [s for s, _ in pairs]
    cutoff = rb.anchor_cutoff(scores)
    features = np.stack([f for _, f in pairs])
    dist = np.maximum(0., 1.-features @ features.T)
    np.fill_diagonal(dist, np.inf)
    radius = float(max(1e-6, np.median(dist.min(axis=1))/2.))
    history = []
    advance(base, env, ev, None, cutoff, score, 12, "prefix", history)
    indices = sorted(np.random.default_rng(seed+909).choice(12, 6, replace=False).tolist())
    for i in indices:
        history[i]["truth"] = base.log[i]["truth"]
    ver = rb.bench._fit_verifier("cover_fixed", radius, seed, features, scores, cutoff, history, indices)
    advance(base, env, ev, ver, cutoff, score, 50, "prefix")
    old, _ = observe(base, ev, starts[60], ver, cutoff, score)
    advance(base, env, ev, ver, cutoff, score, 60, "prefix")
    new, answers = observe(base, ev, starts[60], ver, cutoff, score)
    return (base, ver, cutoff, starts, [i+1 for i in indices], old, new, answers)


def fork(prepared, env, ev, score, method):
    base, verifier, cutoff, starts, _, old, new, answers = prepared
    trial = base.clone_for_fork()
    ver = deepcopy(verifier)
    events = []
    for ep in TIMES:
        if ep != TIMES[0]:
            old, _ = observe(trial, ev, starts[ep], ver, cutoff, score)
            advance(trial, env, ev, ver, cutoff, score, ep, method)
            new, answers = observe(trial, ev, starts[ep], ver, cutoff, score)
        truth, before = score_holdout(trial, ver, cutoff)
        event = audit(ver, cutoff, old, new, method, trial.seed*1000+ep, answers.__getitem__)
        _, after = score_holdout(trial, ver, cutoff)
        event.update(ep=ep, true_gap=truth, eval_before=before, eval_after=after)
        events.append(event)

    advance(trial, env, ev, ver, cutoff, score, EPISODES, method)
    steps = int(trial.agent.pixel_actor_steps)
    replay = [int(trial.buf.rewards[trial.buf.terminal_index(r["buf_idx"])].item()) for r in trial.log]
    acquired = len(ver.head.labels)-len(verifier.head.labels)
    check_trace(base.log, trial.log, replay, acquired, 0 if method == "static" else len(TIMES))
    if trial.starts != base.starts or not steps or len(trial.log) != EPISODES:
        raise ValueError("Invalid SAC run")
    test = trial.progress_probes[-1]
    tail = trial.log[TIMES[0]:]
    return dict(held=trial.held["100"], queries=acquired, events=events, actor_steps=steps,
                probe=sum(test["truths"]), probe_n=len(test["truths"]),
                final_ver=test["ver_metrics"], last5=sum(c["terminal"] for c in trial.curve[-5:]),
                last5_n=sum(c["n"] for c in trial.curve[-5:]), curve=trial.curve,
                autonomous=sum(r["truth"] for r in tail), autonomous_n=len(tail),
                fp=sum(int(r["reward"] and not r["truth"]) for r in tail),
                fn=sum(int(not r["reward"] and r["truth"]) for r in tail),
                panels=[dict(ep=p["ep"], success=sum(p["truths"]), positive=sum(p["ver_preds"]))
                        for p in trial.progress_probes], log=trial.log)


def run(task, seed, device, scorer, out):
    start_time = time.monotonic()
    path = out / f"{task}_seed{seed}.json"
    out.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    score = rb._make_scorer_fn(scorer, task, [device] if device.type == "cuda" else [])
    with rb.make_task_env(task, render_size=128) as env, rb.make_task_env(task, render_size=128) as ev:
        prepared = prepare(task, seed, device, env, ev, score)
        base, _, cutoff, starts, audited, *_ = prepared
        doc = dict(task=task, seed=seed, source=rb._source_id(), cutoff=cutoff,
                   runner_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   rules_sha=hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest(),
                   demo_ids=base.ids, audit_panels=starts, initial_queries=audited,
                   probe_starts=base.probe_seeds, held_starts=base.final_seeds,
                   eval_starts=base.eval_seeds, updates=base.updates, arms={})
        for method in ("static", *g.METHODS):
            with torch.random.fork_rng(devices=base.devices):
                arm = fork(prepared, env, ev, score, method)
            doc["arms"][method] = arm
            doc["seconds"] = time.monotonic()-start_time
            print("DONE", task, seed, method, arm["held"]["terminal"], arm["probe"],
                  arm["last5"], flush=True)
            path.with_suffix(".partial").write_text(json.dumps(doc, indent=2)+"\n")
        if len({r["actor_steps"] for r in doc["arms"].values()}) != 1:
            raise ValueError("Update counts differ")
        path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    from cover.usb_perception import USBScorer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="place_in_bin", choices=rb.TASK_SPECS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[251])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("results/ungated_gain_audit/live"))
    args = parser.parse_args()
    dev = torch.device(args.device)
    model = USBScorer(rb.MODEL_PATH, dev)
    for rng_seed in args.seeds:
        run(args.task, rng_seed, dev, model, args.out)
