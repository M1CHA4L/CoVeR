import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/benchmarks/decoupled_core_control"))
import run_decoupled_core_control as runner


class RecoveryAttributionTest(unittest.TestCase):
    def test_four_paired_arms_are_available(self):
        names = {"raw_vlm", "confirmed_only", "linear_full", "relabel_guarded_insample"}
        self.assertTrue(names <= runner.ARM_VERIFIER_SPECS.keys())

    def test_history_changes_only_terminal_rewards_and_confirmations_override_head(self):
        pos = np.array([1., 0.])
        neg = np.array([0., 1.])
        head = runner.SimpleLinearReward([pos, neg], [1, 0])
        history = [{"end_idx": i, "feat": f} for i, f in zip([1, 3, 5, 7], [neg, pos, pos, neg])]
        confirmed = {1: 1, 3: 0}
        for verifier, expected in [(None, [1, 0, 0, 1]), (head, [1, 0, 1, 0])]:
            rewards = torch.tensor([0., 0., 0., 1., 0., 0., 0., 1.])
            runner.repair_baseline_history(rewards, history, confirmed, verifier)
            self.assertEqual(rewards[1::2].tolist(), expected)
            self.assertEqual(rewards[::2].tolist(), [0.] * 4)
        self.assertEqual(head.predict(2 * pos), 1)
        self.assertEqual(head.predict(2 * neg), 0)
