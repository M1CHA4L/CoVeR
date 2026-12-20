"""Resume raw SAC at 80 and compare one-answer relabeling, unchanged VLM and all-zero online."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from cover import pixel_sac as px
from cover.envs import TASK_SPECS, make_task_env
from cover.paths import MODEL_PATH
from cover.usb_perception import USBScorer
from experiments.visual_audit import audit_checkpoint_gap as audit
from experiments.visual_audit import probe_policy_gap as gap
from experiments.visual_audit import validate_hil_visual as v
from experiments.visual_audit.collect_gap_checkpoints import read_head


def draw(choices, seed):
    """Common random priorities implement the uniform tie-break in each ranking."""
    indices = choices["indices"]
    order = np.random.default_rng(seed + 80).permutation(len(indices))
    return {name: int(indices[next(i for i in order if p[i] > 0)])
            for name, p in choices["methods"].items()}


def decide(cache, seed):
    a, b = [audit.load_scored(cache, seed, "raw_vlm", ep) for ep in (70, 80)]
    ver, cutoff = read_head(cache, seed, cold=True)
    inputs = audit.paired_inputs(a, b)
    data = audit.simulate(ver, cutoff, *inputs)
    q, ref, _ = next(audit.splits(len(b["starts"])))
    # This secondary stress test takes one answer whenever a candidate exists.
    # A non-positive gain means the ordinary rule would skip the whole trial.
    choices = audit.choose(data, q, ref, force=True)
    selected = draw(choices, seed)
    by_start, arms = {}, {}
    for name, idx in selected.items():
        j = idx - len(b["starts"])
        start = int(b["starts"][j])
        arms[name] = start
        if start not in by_start:
            y = int(b["truth"][j])
            child = deepcopy(ver)
            gap.add(child, cutoff, b["features"][j], float(b["scores"][j]), y)
            by_start[start] = (child, y)
    meta = dict(seed=seed, ref_gap=choices["gap"], gate_open=bool(choices["gap"] > 1e-9 and selected),
                candidates=len(choices["indices"]), selection=arms)
    return meta, by_start, cutoff


def restore(cache, seed, device, env, ev):
    key = f"{seed}_raw_vlm_80"
    state = torch.load(cache / (key + "_resume.pt"), map_location="cpu", weights_only=True)
    t = v.Trial(seed, device, env, ev, episodes=100)
    if t.starts != state["starts"] or t.ids != state["demo_ids"] or len(state["log"]) != 80:
        raise ValueError("Training schedule or demonstration IDs changed")
    t.agent.policy.load_state_dict(torch.load(cache / (key + ".pt"), map_location="cpu", weights_only=True))
    t.agent.load_state_dict(state["sac"], device=device)
    for k, opt in t.agent.optimizers.items():
        opt.load_state_dict(state["optim"][k])
    t.agent.pixel_policy_clock = state["clock"]
    t.agent.pixel_actor_steps = state["steps"]
    t.agent._optimization_step = state["update"]
    t.interventions, t.log = state["interventions"], state["log"]
    t.buf.size = t.n_demo + len(t.log)
    for k, arr in state["obs"].items():
        t.buf.obs[k][:len(arr)].copy_(arr)
    for k in ("actions", "rewards"):
        getattr(t.buf, k)[:t.buf.num_transitions].copy_(state[k])
    t.rng.bit_generator.state = state["replay_rng"]
    torch.random.set_rng_state(state["torch_rng"])
    if (device.type == "cuda") != (state["gpu_rng"] is not None):
        raise ValueError("Resume on the same device type")
    if t.devices:
        torch.cuda.set_rng_state(state["gpu_rng"], device)
    return t


def score(trial, scorer, obs):
    clip = px.clip_from_pixel_obs(obs, trial.h)
    with torch.random.fork_rng(devices=trial.devices):
        value, feat = scorer.score_and_feature(clip, instruction=TASK_SPECS[v.TASK]["instruction"],
                                               feature_mode="visual", two_view=True)
    return float(value), feat


def recover_history(trial, scorer):
    """Recompute features on 80 online clips. Only the original raw scores are used as a check."""
    history = []
    for i, row in enumerate(trial.log, trial.n_demo):
        start = i * (trial.h + 1)
        obs = [{k: arr[start + j] for k, arr in trial.buf.obs.items()} for j in range(trial.h + 1)]
        s, feat = score(trial, scorer, obs)
        if s != row["score"]:
            raise ValueError(f"Replay score mismatch at episode {row['ep']}")
        history.append((s, feat))
    return history


def resume(t, env, ev, scorer, cutoff, name, *, verifier=None, history=None, raw_scores=None):
    if name == "raw":
        labels = [r["raw"] for r in t.log]
    elif name == "zero":
        labels = [0] * len(t.log)
    else:
        labels = [verifier.predict_online(f, s, cutoff)[0] for s, f in history]
    for idx, y in enumerate(labels, t.n_demo):
        t.buf.relabel_terminal(idx, y)
    # Truth is recorded for measurement only. No intervention or additional query is possible.
    for i in range(20):
        episode = t.rollout(env)
        if t.interventions[-1]:
            raise ValueError("Unexpected intervention")
        if name == "zero":
            s, reward = None, 0
        elif name == "raw":
            # Reuse recorded VLM logits only on the identical trajectory. check_raw
            # rejects the entire run unless final weights and evaluations match exactly.
            s = raw_scores[i]
            reward = int(s > cutoff)
        else:
            s, feat = score(t, scorer, episode[0])
            reward = verifier.predict_online(feat, s, cutoff)[0]
        t.update(ev, name, episode, reward, score=s)
    return dict(history_positive=int(sum(labels)),
                history_fp=int(sum(y and not r["truth"] for r, y in zip(t.log[:80], labels, strict=True))),
                history_tp=int(sum(y and r["truth"] for r, y in zip(t.log[:80], labels, strict=True))),
                new_positive=sum(r["reward"] for r in t.log[80:]),
                new_success=sum(r["truth"] for r in t.log[80:]),
                new_fp=sum(r["reward"] and not r["truth"] for r in t.log[80:]),
                eval_curve=[row["terminal"] for row in t.curve], final=t.held["100"])


def check_raw(t, cache):
    ref = json.loads((cache / f"raw_vlm_{t.seed}.json").read_text())
    original = torch.load(cache / f"{t.seed}_raw_vlm_100.pt", weights_only=True, map_location="cpu")
    ok = all(torch.equal(v.cpu(), original[k]) for k, v in t.agent.policy.state_dict().items())
    ok &= all(all(a[k] == b[k] for k in ("ep", "score", "truth", "reward", "start"))
              for a, b in zip(t.log[80:], ref["log"][80:], strict=True))
    ok &= t.held["100"] == ref["held"]["100"] and t.curve == ref["curve"][-4:]
    if not ok:
        raise RuntimeError("Unchanged raw branch did not reproduce the reference training")

def controls(cache, seed, device, env, ev, out):
    raw = json.loads((cache / f"raw_vlm_{seed}.json").read_text())
    scores = [r["score"] for r in raw["log"][80:]]
    result = dict(seed=seed, branches={})
    for name in ("raw", "zero"):
        t = restore(cache, seed, device, env, ev)
        stats = resume(t, env, ev, None, raw["cutoff"], name, raw_scores=scores)
        if name == "raw":
            check_raw(t, cache)
            result["exact_restore"] = True
        result["branches"][name] = stats
        del t
    v.core._write_json_atomic(out / f"controls_{seed}.json", result)


def run(cache, seed, device, scorer, env, ev, out):
    result, children, cutoff = decide(cache, seed)
    print("fixed-query plan", result, flush=True)
    path = out / f"resume_{seed}.json"
    result["branches"] = {}
    history = None
    for start, (ver, answer) in children.items():
        t = restore(cache, seed, device, env, ev)
        if history is None:
            history = recover_history(t, scorer)
        stats = resume(t, env, ev, scorer, cutoff, start, verifier=ver, history=history)
        result["branches"][str(start)] = dict(answer=answer, **stats)
        del t
    v.core._write_json_atomic(path, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[251, 257])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=audit.OUT)
    p.add_argument("--stage", choices=("controls", "audits", "both"), default="both")
    args = p.parse_args()
    device = torch.device(args.device)
    if args.stage != "audits":
        for seed in args.seeds:
            with make_task_env(v.TASK) as env, make_task_env(v.TASK) as ev:
                controls(args.cache, seed, device, env, ev, args.out)
    if args.stage != "controls":
        scorer = USBScorer(MODEL_PATH, device)
        for seed in args.seeds:
            with make_task_env(v.TASK) as env, make_task_env(v.TASK) as ev:
                run(args.cache, seed, device, scorer, env, ev, args.out)


if __name__ == "__main__":
    main()
