"""Separation of training labels and held starts for the checkpoint bandit."""
import unittest
import numpy as np

from experiments.visual_audit import checkpoint_bandit as bandit


class BanditTest(unittest.TestCase):
    def test_reinforce_uses_only_the_issued_binary_reward(self):
        logits = np.zeros(3)
        update = bandit.step(logits, 1, 1, 0.0)
        self.assertGreater(update[1], update[0])
        np.testing.assert_allclose(bandit.step(logits, 1, 0, 0.0), logits)

    def test_folds_are_disjoint_and_cover_the_bank(self):
        splits = [bandit.partition(i) for i in range(3)]
        held = []
        for train, test in splits:
            self.assertEqual(len(train),16)
            self.assertFalse(set(train).intersection(test))
            held.extend(test)
        self.assertEqual(sorted(held),list(range(24)))

    def test_hidden_truth_is_not_used_unless_queried(self):
        rng = np.random.default_rng(12)
        def random_features(*shape):
            x = rng.normal(size=(*shape, 8)).astype(np.float32)
            return x / np.linalg.norm(x, axis=-1, keepdims=True)

        train, test = bandit.partition(0)
        data = dict(scores=rng.normal(size=(7, 24)), features=random_features(7,24),
                    anchor_scores=np.ones(5), anchor_features=random_features(5),
                    radius=0.2, cutoff=0.0)
        for mode in ("raw", "static", "online"):
            queries = []
            def respond(a, s):
                self.assertIn(s, train)
                queries.append((a,s))
                return int(a%2)
            result = bandit.learn(data, mode, train, 81, respond)
            self.assertEqual(len(queries),result["queries"])
            if mode == "online":
                self.assertGreaterEqual(len(queries), 6)
                self.assertLessEqual(len(queries), 14)
            else:
                self.assertEqual(len(queries), 0 if mode == "raw" else 6)
            self.assertAlmostEqual(sum(result["policy"]),1.0)
