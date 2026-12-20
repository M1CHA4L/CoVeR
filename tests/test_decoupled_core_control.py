from copy import deepcopy
import sys
from pathlib import Path
import unittest

import numpy as np
import torch
from lerobot.rl.buffer import ReplayBuffer

CORE_DIR = Path(__file__).resolve().parents[1] / "experiments" / "benchmarks" / "decoupled_core_control"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.rl_sac import OBS_KEY, new_sac_learner  # noqa: E402
from cover.transitions import (  # noqa: E402
    assert_done_trunc_unchanged,
    record_decoupled_episode,
    summarize_replay_decoupling,
)
from run_decoupled_core_control import exact_sign_flip_pvalue, summarize_task_runs  # noqa: E402


def _make_raw_steps(n_steps: int, *, success_at_end: bool = False, env_term_end: bool = False, env_trunc_end: bool = False):
    steps = []
    for t in range(1, n_steps + 1):
        last = t == n_steps
        st = {OBS_KEY: torch.full((1, 4), float(t - 1))}
        act = torch.full((1, 2), 0.1 * t)
        nst = {OBS_KEY: torch.full((1, 4), float(t))}
        is_succ = bool(last and success_at_end)
        steps.append((st, act, nst, t, bool(last and env_term_end), bool(last and env_trunc_end), is_succ))
    return steps


class TestDecoupledCoreControl(unittest.TestCase):
    def test_record_decoupled_episode_reward_invariance(self):
        raw_horizon = _make_raw_steps(5, success_at_end=False)
        tr_r0 = record_decoupled_episode(raw_horizon, episode_reward=0.0, horizon=5, terminate_on_success=False)
        tr_r1 = record_decoupled_episode(raw_horizon, episode_reward=1.0, horizon=5, terminate_on_success=False)

        self.assertEqual([(x[4], x[5]) for x in tr_r0], [(x[4], x[5]) for x in tr_r1])
        self.assertEqual([x[4] for x in tr_r0], [False] * 5)
        self.assertEqual([x[5] for x in tr_r0], [False, False, False, False, True])
        self.assertEqual([x[2] for x in tr_r0], [0.0] * 5)
        self.assertEqual([x[2] for x in tr_r1], [0.0, 0.0, 0.0, 0.0, 1.0])

        # goal_terminated honors physical success stop regardless of predicted reward (FP/FN)
        raw_goal = _make_raw_steps(3, success_at_end=True)
        tr_g0 = record_decoupled_episode(raw_goal, episode_reward=0.0, horizon=5, terminate_on_success=True)
        tr_g1 = record_decoupled_episode(raw_goal, episode_reward=1.0, horizon=5, terminate_on_success=True)
        self.assertEqual([(x[4], x[5]) for x in tr_g0], [(x[4], x[5]) for x in tr_g1])
        self.assertEqual(tr_g0[-1][4], True)
        self.assertEqual(tr_g0[-1][5], False)

        # env_terminated / env_truncated respected directly
        raw_env_term = _make_raw_steps(3, env_term_end=True)
        tr_et = record_decoupled_episode(raw_env_term, episode_reward=0.0, horizon=5, terminate_on_success=False)
        self.assertEqual((tr_et[-1][4], tr_et[-1][5]), (True, False))

        raw_env_trunc = _make_raw_steps(3, env_trunc_end=True)
        tr_etr = record_decoupled_episode(raw_env_trunc, episode_reward=1.0, horizon=5, terminate_on_success=False)
        self.assertEqual((tr_etr[-1][4], tr_etr[-1][5]), (False, True))

    def test_record_decoupled_episode_validation(self):
        with self.assertRaises(ValueError):
            record_decoupled_episode([], episode_reward=0.0, horizon=5, terminate_on_success=False)

        # Premature end without env_terminated, env_truncated, or horizon
        bad_short = _make_raw_steps(3, success_at_end=False)
        with self.assertRaises(ValueError):
            record_decoupled_episode(bad_short, episode_reward=1.0, horizon=5, terminate_on_success=False)

        # Mid-episode done/trunc flag
        bad_mid = [
            ({OBS_KEY: torch.zeros(1, 4)}, torch.zeros(1, 2), {OBS_KEY: torch.ones(1, 4)}, 1, True, False, False),
            ({OBS_KEY: torch.ones(1, 4)}, torch.zeros(1, 2), {OBS_KEY: torch.ones(1, 4)}, 2, False, True, False),
        ]
        with self.assertRaises(ValueError):
            record_decoupled_episode(bad_mid, episode_reward=0.0, horizon=2, terminate_on_success=False)

    def test_purify_preserves_done_trunc_and_decoupling_summary(self):
        replay = ReplayBuffer(capacity=128, device="cpu", use_drq=False)
        ver = DualSpeedCoVeR(0.15, 0.1, seed=0)
        ver.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1)
        ver.add_label(np.array([0.0, 1.0, 0.0, 0.0]), 0)
        ver.add_label(np.array([0.0, 0.9, 0.1, 0.0]), 0)
        ver.add_label(np.array([0.1, 0.9, 0.0, 0.0]), 0)
        pur = ConformalPurifier(ver, replay_capacity=128, alpha=0.05, unlearn_passes=0, seed=1)

        # Trajectory 1: VLM FP (raw_rew=1.0, truth=0) under env_horizon (done=False, trunc=True)
        trs1 = record_decoupled_episode(_make_raw_steps(3, success_at_end=False), episode_reward=1.0, horizon=3, terminate_on_success=False)
        s1 = replay.position
        for tr in trs1:
            replay.add(*tr)
        e1 = replay.position - 1
        pur.remember_trajectory(1, s1, e1, np.array([0.0, 0.0, 1.0, 0.0]), True, 0, 1.0)

        # Trajectory 2: VLM FN (raw_rew=0.0, truth=1) with env_term_end=True (done=True, trunc=False)
        trs2 = record_decoupled_episode(_make_raw_steps(3, env_term_end=True, success_at_end=True), episode_reward=0.0, horizon=5, terminate_on_success=False)
        s2 = replay.position
        for tr in trs2:
            replay.add(*tr)
        e2 = replay.position - 1
        pur.remember_trajectory(2, s2, e2, np.array([1.0, 0.0, 0.0, 0.0]), False, None, 0.0)

        pre_sum = summarize_replay_decoupling(replay, [e1, e2], [0, 1])
        self.assertEqual(pre_sum["done_count"], 1)
        self.assertEqual(pre_sum["truncated_count"], 1)
        self.assertEqual(pre_sum["both_done_and_trunc_count"], 0)
        self.assertEqual(pre_sum["neither_done_nor_trunc_count"], 0)
        self.assertEqual(pre_sum["fn_with_done_count"], 1)
        self.assertEqual(pre_sum["reward_done_mismatch_count"], 2)

        n_pre = replay.position
        saved_dones = replay.dones[:n_pre].clone()
        saved_truncs = replay.truncateds[:n_pre].clone()

        rev, _, q_steps = pur.purify_replay(replay, allow_soft_restore=False, queue_mode="uniform")
        self.assertEqual(rev, 1)
        self.assertEqual(q_steps, 0)
        assert_done_trunc_unchanged(replay, saved_dones, saved_truncs, n_pre)
        self.assertAlmostEqual(float(replay.rewards[e1].item()), 0.0)

        post_sum = summarize_replay_decoupling(replay, [e1, e2], [0, 1])
        self.assertEqual(post_sum["done_count"], 1)
        self.assertEqual(post_sum["truncated_count"], 1)
        self.assertEqual(post_sum["pos_reward_count"], 0)

        replay.dones[e1] = True
        with self.assertRaises(AssertionError):
            assert_done_trunc_unchanged(replay, saved_dones, saved_truncs, n_pre)

    def test_paired_summary_and_exact_sign_flip_pvalue(self):
        self.assertAlmostEqual(exact_sign_flip_pvalue([1.0, 1.0, 1.0, 1.0]), 0.125)
        self.assertAlmostEqual(exact_sign_flip_pvalue([0.0, 0.0]), 1.0)

        def _arm_stub(eval_val: int, rfp: int, fp1: int, fp2: int, new_fn: int) -> dict:
            eval_recs = [
                {"episode": 25 + ep, "rec_ep": ep, "updates": ep * 10, "train_wall_s": 0.1 * ep, "eval": eval_val, "eval_rate": eval_val / 9.0}
                for ep in range(1, 5)
            ]
            hit8 = {"updates": 10, "wall_s": 0.1, "episode": 26} if eval_val >= 8 else None
            hit7 = {"updates": 10, "wall_s": 0.1, "episode": 26} if eval_val >= 7 else None
            ret_hit = {"post_mean_eval": float(eval_val), "post_min_eval": eval_val, "post_hold_rate": 1.0, "post_drop_below7_count": 0}
            ret_miss = {"post_mean_eval": None, "post_min_eval": None, "post_hold_rate": None, "post_drop_below7_count": None}
            return {
                "pre_eval_rate": 0.2,
                "last10_eval_mean": float(eval_val),
                "last10_eval_rate": float(eval_val / 9.0),
                "final_eval": eval_val,
                "final_eval_rate": float(eval_val / 9.0),
                "recovery_auc": float(eval_val / 9.0),
                "first_8of9": hit8,
                "stable_8of9": hit8,
                "first_7of9": hit7,
                "stable_7of9": hit7,
                "first_8of9_retention": ret_hit if hit8 else ret_miss,
                "stable_8of9_retention": ret_hit if hit8 else ret_miss,
                "first_7of9_retention": ret_hit if hit7 else ret_miss,
                "stable_7of9_retention": ret_hit if hit7 else ret_miss,
                "hist_revoked_fp": 0,
                "hist_revoked_tp": 0,
                "hist_restored_fp": 0,
                "hist_restored_tp": 0,
                "hist_retained_fp": fp1,
                "hist_retained_tp": 1,
                "hist_tp_retention_rate": 1.0,
                "new_train_success": 4,
                "new_train_ever_success": 4,
                "new_success_lost_before_end": 0,
                "new_issued_fp": fp2,
                "new_issued_tp": 4 - new_fn,
                "new_issued_fn": new_fn,
                "new_tp_recall": (4 - new_fn) / 4.0,
                "final_replay_fp": rfp,
                "final_replay_fp_from_phase1": fp1,
                "final_replay_fp_from_phase2": fp2,
                "final_replay_tp": 5 - new_fn,
                "final_replay_fn": new_fn,
                "final_replay_tp_recall": (5 - new_fn) / 5.0,
                "max_abs_q": 1.5,
                "critic_updates_total": 40,
                "actor_updates_total": 40,
                "train_wall_s": 0.4,
                "decoupling_check": {
                    "n_trajs": 8,
                    "done_count": 0,
                    "truncated_count": 8,
                    "both_done_and_trunc_count": 0,
                    "neither_done_nor_trunc_count": 0,
                    "fp_with_done_count": 0,
                },
                "done_trunc_unchanged_after_purify": True,
                "eval_records": eval_recs,
            }

        runs = [
            {"seed": 1, "arms": {"future_only": _arm_stub(3, 12, 10, 2, 0), "relabel_uniform": _arm_stub(9, 1, 0, 1, 1)}},
            {"seed": 2, "arms": {"future_only": _arm_stub(4, 10, 8, 2, 0), "relabel_uniform": _arm_stub(8, 2, 1, 1, 0)}},
        ]
        s = summarize_task_runs(runs, max_updates=40, recovery_episodes=4)
        self.assertEqual(s["arms"]["relabel_uniform"]["solved_stable_8of9"], 2)
        self.assertEqual(s["arms"]["future_only"]["solved_stable_8of9"], 0)
        paired_l10 = s["paired_relabel_minus_future"]["last10_eval_rate"]
        self.assertEqual(paired_l10["wins_pos"], 2)
        self.assertEqual(paired_l10["losses_neg"], 0)
        self.assertAlmostEqual(paired_l10["exact_sign_flip_p"], 0.5)

    def test_bootstrap_on_trunc_masking_and_deepcopy(self):
        _, lrn_no = new_sac_learner(4, 2, seed=7, discount=0.96, bootstrap_on_trunc=False)
        _, lrn_yes = new_sac_learner(4, 2, seed=7, discount=0.96, bootstrap_on_trunc=True)
        self.assertFalse(deepcopy(lrn_no).bootstrap_on_trunc)
        self.assertTrue(deepcopy(lrn_yes).bootstrap_on_trunc)

        for lrn in (lrn_no, lrn_yes):
            for module in (lrn.critic_ensemble, lrn.critic_target):
                for critic in module.critics:
                    last_linear = [m for m in critic.modules() if isinstance(m, torch.nn.Linear)][-1]
                    with torch.no_grad():
                        last_linear.bias.fill_(2.0)

        batch = {
            "state": {OBS_KEY: torch.zeros((4, 4), dtype=torch.float32)},
            "action": torch.zeros((4, 2), dtype=torch.float32),
            "reward": torch.zeros(4, dtype=torch.float32),
            "next_state": {OBS_KEY: torch.ones((4, 4), dtype=torch.float32)},
            "done": torch.zeros(4, dtype=torch.float32),
            "truncated": torch.ones(4, dtype=torch.float32),
        }

        fb_no = lrn_no._prepare_forward_batch(batch)
        fb_yes = lrn_yes._prepare_forward_batch(batch)
        self.assertIn("truncated", fb_no)

        with torch.no_grad():
            torch.manual_seed(99)
            next_act, _, _ = lrn_no.policy.actor(fb_no["next_state"], fb_no.get("next_observation_feature"))
            min_q = lrn_no._critic_forward(fb_no["next_state"], next_act, use_target=True).min(dim=0).values
            self.assertGreater(float(min_q.mean().item()), 1.0)
            q_preds = lrn_no._critic_forward(fb_no["state"], fb_no["action"], use_target=False)
            exp_no_boot = torch.nn.functional.mse_loss(
                q_preds, torch.zeros_like(q_preds), reduction="none"
            ).mean(dim=1).sum().item()
            td_yes = (0.96 * min_q).unsqueeze(0).expand_as(q_preds)
            exp_boot = torch.nn.functional.mse_loss(q_preds, td_yes, reduction="none").mean(dim=1).sum().item()

        torch.manual_seed(99)
        loss_no = float(lrn_no._compute_loss_critic(fb_no).item())
        torch.manual_seed(99)
        loss_yes = float(lrn_yes._compute_loss_critic(fb_yes).item())
        self.assertAlmostEqual(loss_no, exp_no_boot, places=4)
        self.assertAlmostEqual(loss_yes, exp_boot, places=4)
        self.assertGreater(abs(loss_yes - loss_no), 0.1)

        fb_missing = dict(fb_no)
        fb_missing.pop("truncated")
        with self.assertRaises(KeyError):
            lrn_no._compute_loss_critic(fb_missing)

    def test_push_cube_expert_retracts_after_success(self):
        from cover.envs.tabletop_envs import expert_action

        info_succ = {
            "is_success": True,
            "tcp": np.array([0.52, 0.0, 0.025], dtype=np.float64),
            "block": np.array([0.54, 0.0, 0.022], dtype=np.float64),
            "goal": np.array([0.54, 0.0, 0.0], dtype=np.float64),
            "target_pos": np.array([0.52, 0.0, 0.025], dtype=np.float64),
        }
        act = expert_action("push_cube", info_succ, 15, np.random.default_rng(0))
        self.assertEqual(act.shape, (3,))
        self.assertGreater(float(act[2]), 0.5)
