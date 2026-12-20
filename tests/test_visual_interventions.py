import unittest

import numpy as np
import torch

from cover import pixel_sac as px
from cover.envs import make_task_env
from experiments.visual_audit import validate_hil_visual as v


class HILVisualTests(unittest.TestCase):
    def test_evaluation_rejects_assistance_and_only_executed_actions_are_logged(self):
        with make_task_env("pick_cube") as env:
            agent = px.new_pixel_sac_learner("pick_cube", 251, "cpu")
            with self.assertRaises(ValueError):
                px.rollout_pixel_episode(
                    "pick_cube", env, 401, agent, "cpu", deterministic=True,
                    intervene=lambda t, info: np.zeros(4),
                )
            action = np.array([.22, .47, -.11, 1.], dtype=np.float32)
            obs, acts, info = px.rollout_pixel_episode(
                "pick_cube", env, 401, agent, "cpu", intervene=lambda t, info: action if t == 3 else None,
            )
            self.assertEqual(info["interventions"], [2])
            np.testing.assert_equal(acts[2], action)
            np.testing.assert_equal(obs[3][px.STATE_KEY][-5:-1].numpy(), action)

    def test_terminal_correction_shared_across_both_pools_and_isolated_in_fork(self):
        buf = px.PixelReplayBuffer(2, 2, 2, 1)
        frame = {px.STATE_KEY: torch.zeros(2), **{k: torch.zeros(3, 128, 128, dtype=torch.uint8)
                                                  for k in px.IMAGE_KEYS}}
        buf.append([frame] * 3, np.zeros((2, 1)), 1.)
        buf.append([frame] * 3, np.ones((2, 1)), 1.)
        de, on = v.pools(buf, 1, [[1]])
        self.assertEqual((de.size, on.size), (3, 2))
        self.assertEqual(de.fetch(np.array([2]))["action"].item(), 1.)
        branch = buf.clone()
        branch.relabel_terminal(1, 0.)
        bd, bo = v.pools(branch, 1, [[1]])
        self.assertEqual(bd.fetch(np.array([2]))["reward"].item(), 0.)
        self.assertEqual(bo.fetch(np.array([1]))["reward"].item(), 0.)
        self.assertEqual(on.fetch(np.array([1]))["reward"].item(), 1.)
        self.assertEqual(de.fetch(np.array([1]))["reward"].item(), 1.)

    def test_history_fork_never_modifies_parent_or_sees_unaudited_labels(self):
        class Verifier:
            def predict_online(self, feat, score, cutoff):
                return int(score > cutoff), {}

        trial = v.Trial.__new__(v.Trial)
        trial.buf = px.PixelReplayBuffer(3, 1, 2, 1)
        frame = {px.STATE_KEY: torch.zeros(2), **{k: torch.zeros(3, 128, 128, dtype=torch.uint8)
                                                 for k in px.IMAGE_KEYS}}
        for _ in range(3):
            trial.buf.append([frame, frame], np.zeros((1, 1)), 1.)
        history = [dict(ep_idx=i, raw_rew=1, feat=None, score=1.) for i in [1, 2]]
        for mode, labels in [("keep", [1, 1]), ("purge", [0, 0]), ("relabel", [0, 1])]:
            child, rewards = trial.fork(mode, history, {1: 0}, Verifier(), .5)
            self.assertEqual(rewards, labels)
            self.assertEqual(child.buf.rewards.tolist(), [1] + labels)
            self.assertEqual(trial.buf.rewards.tolist(), [1, 1, 1])

    def test_subset_keeps_history_modes_and_rejects_duplicates(self):
        self.assertEqual(v.visual_modes(["raw_vlm", "cover_relabel"]),
                         [("raw_vlm", "keep"), ("cover_relabel", "relabel")])
        self.assertEqual(len(v.visual_modes(None)), 4)
        with self.assertRaises(ValueError):
            v.visual_modes(["raw_vlm", "raw_vlm"])
        with self.assertRaises(ValueError):
            v.visual_modes(["oracle"])

    def test_takeover_budget_and_no_expert_at_eval(self):
        self.assertEqual(sum(v.assisted(i) for i in range(1, 26)), 13)
        self.assertEqual(sum(v.assisted(i) for i in range(1, 51)), 19)
        self.assertFalse(v.assisted(51))
