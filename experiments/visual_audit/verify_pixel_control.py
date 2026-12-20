"""Fast GPU visual SAC control sanity check (dual-camera RGB + proprioception, zero object coords)."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from cover.envs import TASK_SPECS, make_task_env
from cover import pixel_sac as px
from cover.usb_rollouts import EVAL_SEEDS
from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core


def run_task_sanity(
    task: str,
    seed: int,
    device: torch.device,
    *,
    demo_count: int,
    bc_steps: int,
    online_eps: int,
    demo_pct: int,
) -> dict:
    t0 = time.perf_counter()
    spec = TASK_SPECS[task]
    h = int(spec["horizon"])
    n_upd = int(spec["updates"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with make_task_env(task, render_size=px.IMAGE_SIZE) as ew, make_task_env(task, render_size=px.IMAGE_SIZE) as evw:
        demos, _, demo_ids = px.collect_pixel_demos_and_anchors(
            task, ew, seed, demo_count=demo_count, anchor_count=1
        )
        base_agent = px.new_pixel_sac_learner(task, seed, device)
        bc_stats = px.bc_warmstart(
            base_agent, demos, steps=bc_steps, batch_size=64, lr=3e-4, seed=seed, device=device, use_drq=True
        )
        px.critic_warmstart(
            base_agent, demos, steps=250, batch_size=64, seed=seed, device=device, use_drq=True
        )
        bc_eval = px.evaluate_pixel_policy(task, evw, base_agent, device, seeds=EVAL_SEEDS)

        sched = core.make_schedule(seed + 4101, online_eps)
        arm_out = {}
        for rule in ("oracle", "zero"):
            torch.manual_seed(seed + 100)
            np.random.seed(seed + 100)
            agent = deepcopy(base_agent)
            online = px.PixelReplayBuffer(
                capacity_episodes=online_eps + 4,
                horizon=h,
                proprio_dim=px.proprio_dim_for_task(task),
                action_dim=int(spec["action_dim"]),
            )
            batches = px.make_pixel_batches(
                demos, online, np.random.default_rng(seed + 200), device,
                batch_size=64, demo_pct=demo_pct, use_drq=True,
            )
            curve = []
            train_succ = 0
            for ep_idx, rseed in enumerate(sched, 1):
                obs_seq, acts, info = px.rollout_pixel_episode(
                    task, ew, rseed, agent, device, deterministic=False
                )
                truth = int(info["terminal_success"])
                train_succ += truth
                rew = float(truth) if rule == "oracle" else 0.0
                online.append(obs_seq, acts, rew)
                px.train_pixel_updates(agent, batches, n_upd, critic_only=(online.size <= 2), tuning=px.ONLINE_PROFILES["original"])
                if ep_idx % 5 == 0 or ep_idx == online_eps:
                    ev = px.evaluate_pixel_policy(task, evw, agent, device, seeds=EVAL_SEEDS)
                    curve.append({"ep": ep_idx, "rate": ev["rate"], "terminal": ev["terminal"]})
            hld = px.evaluate_pixel_policy(task, evw, agent, device, seeds=core.FINAL_SEEDS)
            rates = [c["rate"] for c in curve]
            arm_out[rule] = {
                "auc": float(mean(rates)),
                "last2": float(mean(rates[-2:])),
                "heldout": float(hld["rate"]),
                "held3": float(hld["held3"] / hld["n"]),
                "train_succ": int(train_succ),
                "curve": curve,
            }

    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    wall_s = float(time.perf_counter() - t0)
    res = {
        "task": task,
        "seed": seed,
        "demo_count": demo_count,
        "demo_ids": demo_ids,
        "bc_steps": bc_steps,
        "bc_loss": bc_stats["final_loss"],
        "bc_eval_rate": bc_eval["rate"],
        "online_eps": online_eps,
        "demo_pct": demo_pct,
        "peak_vram_mib": peak_mib,
        "wall_s": wall_s,
        "arms": arm_out,
    }
    print(
        f"[{task} seed={seed}] bc={bc_eval['rate']*100:5.1f}% | "
        f"oracle: auc={arm_out['oracle']['auc']*100:5.1f}% last2={arm_out['oracle']['last2']*100:5.1f}% hld={arm_out['oracle']['heldout']*100:5.1f}% (tr={arm_out['oracle']['train_succ']}) | "
        f"zero: auc={arm_out['zero']['auc']*100:5.1f}% hld={arm_out['zero']['heldout']*100:5.1f}% | "
        f"vram={peak_mib:.0f}MiB wall={wall_s:.1f}s",
        flush=True,
    )
    return res


WARM_PROFILES = tuple(p for p in px.ONLINE_PROFILES if p != "rlpd")


def compare_oracle(task, seed, device, *, demo_count=10, bc_steps=None, critic_steps=None,
                   episodes=25, demo_pct=None, schedule="fresh", profiles=WARM_PROFILES,
                   eval_seeds=EVAL_SEEDS, final_seeds=core.FINAL_SEEDS, updates=None, batch_size=64):
    """Fork one warmed agent per seed. Diagnostic evaluation never moves the training RNG."""
    spec = TASK_SPECS[task]
    if not profiles or ("rlpd" in profiles and len(profiles) > 1):
        raise ValueError("Use a separate --profiles rlpd run for the no-warmup control")
    bc_steps, critic_steps, demo_pct = px.visual_setup(profiles[0], bc_steps, critic_steps, demo_pct)
    h = spec["horizon"]
    n = spec["updates"] if updates is None else updates
    starts = px.visual_schedule(seed + 7701, episodes, schedule)
    devices = [device] if device.type == "cuda" else []
    with make_task_env(task) as env, make_task_env(task) as ev:
        demos, _, ids = px.collect_pixel_demos_and_anchors(task, env, seed, demo_count=demo_count, anchor_count=0)
        base = px.new_pixel_sac_learner(task, seed, device)
        px.bc_warmstart(base, demos, steps=bc_steps, batch_size=batch_size, seed=seed, device=device)
        px.critic_warmstart(base, demos, steps=critic_steps, batch_size=batch_size, seed=seed, device=device)
        # Keep the one pre-fork evaluation of the original benchmark.
        bc_eval = px.evaluate_pixel_policy(task, ev, base, device, seeds=eval_seeds)

        def evaluate(agent, seeds):
            with torch.random.fork_rng(devices=devices):
                return px.evaluate_pixel_policy(task, ev, agent, device, seeds=seeds)

        result = dict(task=task, seed=seed, demo_ids=ids, demo_pct=demo_pct, bc_steps=bc_steps,
                      critic_steps=critic_steps, schedule=schedule, resets=starts, batch_size=batch_size,
                      updates=n, eval_seeds=list(eval_seeds), final_seeds=list(final_seeds),
                      initial_eval=bc_eval, arms={})
        result["bc_only" if bc_steps else "initial_only"] = evaluate(base, final_seeds)
        for name in profiles:
            with torch.random.fork_rng(devices=devices):
                tuning = px.ONLINE_PROFILES[name]
                agent = deepcopy(base)
                online = px.PixelReplayBuffer(episodes, h, demos.proprio_dim, demos.action_dim)
                batches = px.make_pixel_batches(demos, online, np.random.default_rng(seed + 50),
                                                device, batch_size=batch_size, demo_pct=demo_pct)
                curve, labels = [], []
                for i, start in enumerate(starts, 1):
                    obs, acts, info = px.rollout_pixel_episode(task, env, start, agent, device)
                    labels.append(int(info["terminal_success"]))
                    online.append(obs, acts, float(labels[-1]))
                    stats = px.train_pixel_updates(agent, batches, n, critic_only=i <= 2, tuning=tuning)
                    if i in (2, 4, 5, episodes) or i % 5 == 0:
                        row = dict(ep=i, **evaluate(agent, eval_seeds), bc_weight=stats.get("bc_weight"))
                        curve.append(row)
                        print(task, seed, name, i, row["terminal"], "/", row["n"], flush=True)
                heldout = evaluate(agent, final_seeds)
                result["arms"][name] = dict(tuning=asdict(tuning), labels=labels, curve=curve,
                                            heldout=heldout, actor_steps=getattr(agent,"pixel_actor_steps",0))
                print(task, seed, name, "heldout", heldout, flush=True)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stability", action="store_true", help="Compare visual SAC variants with Oracle rewards")
    parser.add_argument("--schedule", choices=("fresh", "legacy"), default="fresh")
    parser.add_argument("--profiles", nargs="+", choices=tuple(px.ONLINE_PROFILES), default=list(WARM_PROFILES))
    parser.add_argument("--tasks", nargs="+", default=["pick_cube", "place_in_bin", "usb_insertion"])
    parser.add_argument("--seed", type=int, default=251)
    parser.add_argument("--demo-count", type=int, default=15)
    parser.add_argument("--bc-steps", type=int)
    parser.add_argument("--critic-steps", type=int)
    parser.add_argument("--online-eps", type=int, default=40)
    parser.add_argument("--demo-pct", type=int)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.stability:
        label = "rlpd" if args.profiles == ["rlpd"] else "oracle"
        output = args.output or Path(f"results/visual_stability/{label}_{args.seed}.json")
        if output.exists():
            parser.error(f"{output} already exists. Choose another --output.")
        results = [compare_oracle(task, args.seed, device, demo_count=args.demo_count,
                                  bc_steps=args.bc_steps, critic_steps=args.critic_steps,
                                  episodes=args.online_eps, demo_pct=args.demo_pct,
                                  schedule=args.schedule, profiles=args.profiles) for task in args.tasks]
        core._write_json_atomic(output, {"runs": results})
        return
    if args.profiles != list(WARM_PROFILES) or args.critic_steps is not None:
        parser.error("--profiles and --critic-steps are for --stability only")
    args.demo_pct = 25 if args.demo_pct is None else args.demo_pct
    args.bc_steps = 300 if args.bc_steps is None else args.bc_steps
    args.output = args.output or Path("results/visual_cover_v2/control_sanity.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for task in args.tasks:
        results.append(
            run_task_sanity(
                task,
                args.seed,
                device,
                demo_count=args.demo_count,
                bc_steps=args.bc_steps,
                online_eps=args.online_eps,
                demo_pct=args.demo_pct,
            )
        )
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
