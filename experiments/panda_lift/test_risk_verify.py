import math
import unittest

import numpy as np
import torch

from lerobot.rl.buffer import ReplayBuffer

from risk_verify import OnlineFalsePositiveRisk, RiskAwareRewards


class OnlineRiskTest(unittest.TestCase):
    def test_threshold_uses_pre_review_acceptance_and_inverse_propensity(self):
        risk = OnlineFalsePositiveRisk(-15.0, target=0.1, step=0.2, audit_floor=0.25)
        risk.observe(accepted=1, probability=0.25, label=0, issued=0)
        self.assertAlmostEqual(risk.threshold, -15.0 + 0.2 * (4 - 0.1))
        self.assertEqual(risk.detected, 1)
        self.assertIsNone(risk.issued_upper())
        risk.observe(accepted=0, probability=1, label=1, issued=1)
        self.assertEqual(risk.issued_upper(), 0)

    def test_unsupported_acceptance_remains_in_worst_case_bound(self):
        risk = OnlineFalsePositiveRisk(-15.0, target=0.1, step=0.2, audit_floor=0.25)
        risk.observe(accepted=1, probability=0, label=None, issued=1)
        self.assertEqual(risk.threshold, -15.0)
        self.assertEqual(risk.issued_upper(), 1.0)

    def test_conservative_gate_uses_verified_positives_as_credits(self):
        risk = OnlineFalsePositiveRisk(-15.0, target=0.25, step=0.2, audit_floor=0.25)
        self.assertEqual(risk.safe_release(1, None), 0)
        for _ in range(3):
            reward = risk.safe_release(0, 1)
            self.assertEqual(reward, 1)
            risk.observe(accepted=0, probability=1, label=1, issued=reward)
        self.assertEqual(risk.safe_release(1, None), 1)
        risk.observe(accepted=1, probability=0.25, label=None, issued=1)
        self.assertEqual(risk.safe_release(1, None), 0)


class CoveredQueryTest(unittest.TestCase):
    def test_nearby_candidates_switch_to_random_audit(self):
        verifier = RiskAwareRewards(radius=0.03, audit_probability=0.1)
        first = np.array([1.0, 0.0])
        near = np.array([math.cos(0.1), math.sin(0.1)])
        self.assertEqual(verifier.propose(first, -14.9, -15.0), (1, 1, "novel"))
        verifier.add_label(first, 0)
        self.assertEqual(verifier.propose(near, -14.9, -15.0), (0, 0.1, "random"))

    def test_history_query_marks_exact_label_and_revokes_old_reward(self):
        verifier = RiskAwareRewards(radius=0.03, audit_probability=0.1)
        replay = ReplayBuffer(capacity=8, device="cpu", use_drq=False)
        observation = {"observation.state": torch.ones(1, 2)}
        action = torch.zeros(1, 2)
        feature = np.array([1.0, 0.0])
        replay.add(observation, action, 1.0, observation, True, False)
        verifier.remember(0, feature, True, None)
        record = verifier.history_candidate(replay)
        self.assertEqual(record.index, 0)
        verifier.confirm_history(record, 0)
        self.assertEqual(verifier.relabel(replay), (1, 0))
        self.assertIsNone(verifier.history_candidate(replay))

    def test_relabel_only_restores_an_old_zero_after_exact_confirmation(self):
        verifier = RiskAwareRewards(radius=0.03, audit_probability=0.1)
        replay = ReplayBuffer(capacity=8, device="cpu", use_drq=False)
        observation = {"observation.state": torch.ones(1, 2)}
        action = torch.zeros(1, 2)
        feature = np.array([1.0, 0.0])
        replay.add(observation, action, 0.0, observation, True, False)
        verifier.remember(0, feature, False, None)
        verifier.add_label(feature, 1)
        self.assertEqual(verifier.relabel(replay), (0, 0))
        self.assertEqual(replay.rewards[0].item(), 0.0)
        verifier.confirm_history(verifier.terminals[0], 1)
        self.assertEqual(verifier.relabel(replay), (0, 1))
        self.assertEqual(replay.rewards[0].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
