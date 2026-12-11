import unittest

import numpy as np
import torch

from lerobot.rl.buffer import ReplayBuffer

from cover.verify import VerifiedRewards


class VerifiedRewardsTest(unittest.TestCase):
    def test_negative_feedback_relabels_previous_terminal_reward(self):
        replay = ReplayBuffer(capacity=8, device="cpu", use_drq=False)
        observation = {"observation.state": torch.ones(1, 2)}
        action = torch.zeros(1, 2)
        replay.add(observation, action, 0.0, observation, False, False)
        replay.add(observation, action, 1.0, observation, True, False)
        replay.add(observation, action, 1.0, observation, True, False)

        verifier = VerifiedRewards(radius=0.03)
        near = np.array([1.0, 0.0])
        far = np.array([0.0, 1.0])
        verifier.remember(1, near, True, None)
        verifier.remember(2, far, True, 1)
        verifier.add_label(near, 0)

        self.assertEqual(verifier.relabel(replay), (1, 0))
        self.assertEqual(replay.rewards[:3].tolist(), [0.0, 0.0, 1.0])
        self.assertEqual(replay.dones[:3].tolist(), [False, True, True])

    def test_positive_anchor_can_recover_a_low_scoring_success(self):
        verifier = VerifiedRewards(radius=0.03)
        anchor = np.array([1.0, 0.0])
        verifier.add_label(anchor, 1)
        reward, probability = verifier.decision(anchor, False)
        self.assertEqual(reward, 1)
        self.assertGreater(probability, 0)


if __name__ == "__main__":
    unittest.main()
