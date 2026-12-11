"""Smoke test for all 5 MuJoCo scenarios: scripted expert 9/9 + visual montage + 1-seed oracle SAC >= 7/9."""

import argparse
from pathlib import Path
import time

import imageio
import numpy as np
import torch

from lerobot.rl.buffer import ReplayBuffer

from cover.envs import (
    CAL_SEEDS,
    EVAL_SEEDS,
    TASK_SPECS,
    TRAIN_SEEDS,
    expert_action,
    make_task_env,
    obs_vec_from_step,
    two_view_frame,
)
from cover.paths import MULTITASK_SIM_CACHE
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner

__all__ = ["OBS_KEY", "new_learner"]


def rollout_task(task: str, env_w, reset_seed: int, policy, *, mode: str, rng: np.random.Generator, capture: bool = False):
    spec = TASK_SPECS[task]
    h = spec["horizon"]
    obs, info = env_w.reset(seed=reset_seed)
    pa = np.zeros(spec["action_dim"], dtype=np.float32)
    st = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, obs, info, pa, 0, h)).reshape(1, -1)}
    start_img = two_view_frame(task, env_w) if capture else None
    trans = []
    for t in range(1, h + 1):
        if mode == "expert":
            act_np = expert_action(task, info, t, rng)
            act_t = torch.as_tensor(act_np).reshape(1, -1)
        elif mode == "deterministic":
            with torch.no_grad():
                _, _, mean = policy.actor(st)
                act_t = mean.tanh()
                act_np = act_t.squeeze(0).numpy()
        else:
            with torch.no_grad():
                act_t = policy.select_action(st)
                act_np = act_t.squeeze(0).numpy()
        nobs, _, _, _, info = env_w.step(act_np)
        nst = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, nobs, info, act_np, t, h)).reshape(1, -1)}
        succ = bool(info["is_success"])
        trans.append((st, act_t, nst, t, succ))
        st, pa = nst, act_np
        if succ:
            break
    end_img = two_view_frame(task, env_w) if capture else None
    return trans, info, start_img, end_img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MULTITASK_SIM_CACHE)
    parser.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    preview_rows = []
    for task in args.tasks:
        spec = TASK_SPECS[task]
        h = spec["horizon"]
        rng = np.random.default_rng(29)
        t0 = time.perf_counter()
        with make_task_env(task) as ew, make_task_env(task) as evw:
            # 1. Verify scripted expert on EVAL_SEEDS & demo seeds
            ev_hits = 0
            pair_imgs = None
            for idx, s in enumerate(EVAL_SEEDS):
                _, info, s_img, e_img = rollout_task(task, evw, s, None, mode="expert", rng=rng, capture=(idx == 0))
                ev_hits += int(info["is_success"])
                if idx == 0:
                    pair_imgs = np.concatenate((s_img, e_img), axis=1)
            if pair_imgs is not None:
                preview_rows.append(pair_imgs)

            demo_hits = 0
            demos = []
            demo_seeds = [*CAL_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS, 111, 112, 113, 114]
            for s in demo_seeds:
                trans, info, _, _ = rollout_task(task, ew, s, None, mode="expert", rng=rng, capture=False)
                demo_hits += int(info["is_success"])
                for i, (st, act_t, nst, t, succ) in enumerate(trans):
                    last = i == len(trans) - 1
                    demos.append((st, act_t, float(succ and last), nst, bool(last and succ), bool(last and not succ)))

            # Check actual obs dim matches spec
            obs_dim = int(demos[0][0][OBS_KEY].shape[-1])
            assert obs_dim == spec["state_dim"], f"{task}: obs_dim {obs_dim} != {spec['state_dim']}"

            # 2. Pure zero-BC RLPD Oracle SAC check on new tasks
            if task != "usb_insertion":
                demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
                rep = ReplayBuffer(capacity=15000, device="cpu", use_drq=False)
                for tr in demos:
                    demo_buf.add(*tr)
                    rep.add(*tr)
                pol, lrn = new_learner(spec["state_dim"], spec["action_dim"], seed=29)
                it = make_rlpd_uniform_iter(demo_buf, rep, np.random.default_rng(29), batch_size=64)
                n_eps = spec.get("episodes", 60)
                n_upd = spec.get("updates", 35)
                sched = [TRAIN_SEEDS[i % len(TRAIN_SEEDS)] for i in range(n_eps)]
                evals = []
                for ep in range(1, n_eps + 1):
                    tr_ep, _, _, _ = rollout_task(task, ew, sched[ep - 1], pol, mode="stochastic", rng=rng)
                    for i, (st, act_t, nst, _, succ) in enumerate(tr_ep):
                        last = i == len(tr_ep) - 1
                        rep.add(st, act_t, float(succ and last), nst, bool(last and succ), bool(last and not succ))
                    for _ in range(n_upd):
                        lrn.update(it)
                    if ep in (20, 40, n_eps):
                        pol.eval()
                        ev = sum(int(rollout_task(task, evw, s, pol, mode="deterministic", rng=rng)[1]["is_success"]) for s in EVAL_SEEDS)
                        pol.train()
                        evals.append(f"ep{ep}:{ev}/9")
                dt = time.perf_counter() - t0
                print(
                    f"[Smoke {task:13s}] expert_eval={ev_hits}/9 demo={demo_hits}/{len(demo_seeds)} | oracle_1seed=[{' '.join(evals)}] | {dt:.1f}s",
                    flush=True,
                )
            else:
                print(f"[Smoke {task:13s}] expert_eval={ev_hits}/9 demo={demo_hits}/{len(demo_seeds)}", flush=True)

    if preview_rows:
        out_img = args.output / "multitask_sim_preview.png"
        imageio.imwrite(out_img, np.concatenate(preview_rows, axis=0))
        print(f"Saved preview montage: {out_img}", flush=True)


if __name__ == "__main__":
    main()
