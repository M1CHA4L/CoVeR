import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


class PairedCheckpointTest(unittest.TestCase):
    def test_paired_start_hash_detects_camera_mismatch_and_reordering(self):
        from experiments.visual_audit.rollout_gap_checkpoints import assert_paired
        a = dict(starts=np.array([11, 12]), initial=np.array(["img1", "img2"]))
        assert_paired(a, a)
        with self.assertRaises(ValueError):
            assert_paired(a, dict(a, initial=np.array(["img1", "img3"])))
        with self.assertRaises(ValueError):
            assert_paired(a, dict(a, starts=np.array([12, 11])))

    def test_cross_fitting_never_splits_matched_starts(self):
        from experiments.visual_audit.audit_checkpoint_gap import splits
        folds = list(splits(24))
        self.assertEqual(len(folds), 4)
        for q, r, t in folds:
            self.assertEqual((len(q), len(r), len(t)), (6, 6, 12))
            np.testing.assert_array_equal(np.sort(np.r_[q, r, t]), np.arange(24))
        np.testing.assert_array_equal(np.sort(np.hstack([f[0] for f in folds])), np.arange(24))

    def test_rank_skips_flat_gaps_and_ignores_holdout(self):
        from experiments.visual_audit.audit_checkpoint_gap import choose, METHODS
        data = dict(before=np.zeros(12), novelty=np.arange(12), kernel=np.eye(12), p_no=np.ones(12),
                    no=np.zeros((12, 12)), yes=np.zeros((12, 12)))
        data["before"][[6, 7]] = 1
        q, ref = np.array([0, 1]), np.array([2, 3])
        self.assertFalse(choose(data, q, ref)["methods"])
        data["before"][8] = 1
        data["kernel"][6, 8] = 1
        data["no"][6, 8] = 1
        ranks = choose(data, q, ref)
        self.assertEqual(set(ranks["methods"]), set(METHODS))
        self.assertEqual(ranks["gap"], .5)
        for name, prob in dict(random=[.5, .5], novelty=[0, 1], shift=[1, 0],
                               counterfactual=[0, 1], hybrid=[1, 0]).items():
            np.testing.assert_allclose(ranks["methods"][name], prob)
        data["before"][[4, 5, 10, 11]] = 1
        data["no"][:, [4, 5, 10, 11]] = 1
        for name, p in choose(data, q, ref)["methods"].items():
            np.testing.assert_array_equal(p, ranks["methods"][name])
        with self.assertRaises(ValueError):
            choose(data, q, q)

    def test_true_gain_and_fake_gain_scored_separately(self):
        from experiments.visual_audit.audit_checkpoint_gap import measure
        before = np.array([0, 0, 1, 1])
        answers = np.array([0, 1])
        corrected = np.stack([np.zeros(4), before])
        p = np.array([.75, .25])
        bad = measure(before, np.zeros(4), corrected, p, answers)
        self.assertAlmostEqual(bad["after_mae"], .25)
        self.assertAlmostEqual(bad["fake_reversed"], .75)
        self.assertIsNone(bad["real_reversed"])
        good = measure(before, before, corrected, p, answers)
        self.assertAlmostEqual(good["after_mae"], .75)
        self.assertAlmostEqual(good["real_reversed"], .75)
        self.assertIsNone(good["fake_reversed"])
        self.assertAlmostEqual(good["lost_tp"], 1.5)

    def test_audit_draw_is_blind_and_uses_common_tie_break(self):
        from experiments.visual_audit.continue_checkpoint_gap import draw
        p = np.array([.5, 0., .5])
        choices = dict(methods={"x": p, "y": p.copy(), "z": np.array([0., 1., 0.])},
                       indices=np.array([4, 5, 7]))
        picked = draw(choices, 251)
        self.assertEqual(picked["x"], picked["y"])
        self.assertEqual(picked["z"], 5)
        self.assertIn(picked["x"], [4, 7])
        self.assertEqual(picked, draw(choices, 251))

    def test_virtual_updates_leave_original_head_unchanged(self):
        from cover.online_head_verify import DualSpeedCoVeR
        from experiments.visual_audit.audit_checkpoint_gap import simulate
        ver = DualSpeedCoVeR.make_calibrated(.04, .1, seed=252)
        for f in np.eye(6)[:3]:
            ver.add_label(f, 1, is_anchor=True)
        x = np.eye(6)
        scores = np.array([-1., 1., -1., 1., 1., -1.])
        state = ver.head.rng.bit_generator.state
        simulated = simulate(ver, 0., x, scores)
        self.assertEqual(ver.head.rng.bit_generator.state, state)
        self.assertEqual(len(ver.head.features), 3)
        np.testing.assert_array_equal(simulated["before"], scores > 0)
        np.testing.assert_array_equal(simulated["yes"][3], simulated["before"])

    def test_hindsight_range_only_uses_available_candidate_outcomes(self):
        from experiments.visual_audit.audit_checkpoint_gap import evaluate, summarize
        before = np.r_[np.zeros(8), np.ones(8)].astype(int)
        repeated = np.tile(before, (16, 1))
        forks = repeated.copy()
        forks[8] = 0
        data = dict(before=before, no=forks, yes=repeated, p_no=np.ones(16),
                    kernel=np.eye(16), novelty=np.ones(16))
        folds = evaluate(data, np.zeros(16))
        result = summarize([dict(folds=folds)])
        self.assertEqual(result["n_queries"], 4)
        self.assertEqual(result["distinct_errors"], 1)
        self.assertEqual(result["mixed_labels"], 0)
        self.assertEqual(result["hindsight_min_mae"], .75)
        self.assertEqual(result["methods"]["random"]["eligible_mae"], .875)

    def test_no_queries_keeps_errors_and_undefined_metrics(self):
        from experiments.visual_audit.audit_checkpoint_gap import evaluate, summarize, METHODS
        folds = evaluate(dict(before=np.zeros(16)), np.r_[np.zeros(8), np.ones(8)])
        result = summarize([dict(folds=folds)])
        self.assertEqual(result["n_queries"], 0)
        self.assertEqual(result["initial_mae"], 1.)
        for name in METHODS:
            self.assertEqual(result["methods"][name]["mae"], 1.)
            self.assertIsNone(result["methods"][name]["selected_fp"])
            self.assertIsNone(result["methods"][name]["real_reversed"])

    def test_blocked_probe_excludes_accepted_and_raw_negatives(self):
        from experiments.visual_audit.check_blocked_positives import eligible, rank_blocked
        accepted = np.array([0, 0, 0, 0, 0, 1, 0, 0])
        scores = np.array([1, 1, 1, 1, 1, 1, 0, -1])
        mask = eligible(accepted, scores, 0.)
        np.testing.assert_array_equal(np.flatnonzero(mask), [4])
        data = dict(before=accepted, kernel=np.eye(8), p_no=np.ones(8),
                    no=np.zeros((8, 8)), yes=np.zeros((8, 8)))
        idx, choices = rank_blocked(data, mask, np.array([0, 1]), np.array([2, 3]))
        np.testing.assert_array_equal(idx, [4])
        for p in choices.values():
            np.testing.assert_array_equal(p, [1.])

    def test_snapshot_keeps_actor_and_frozen_verifier(self):
        from experiments.visual_audit.collect_gap_checkpoints import save_step, read_head
        from cover.online_head_verify import DualSpeedCoVeR
        ver = DualSpeedCoVeR.make_calibrated(.05, .1, seed=251, hard_weight=2.)
        for j in range(6):
            ver.add_label(np.eye(6)[j], j % 2, hard=j == 3, is_anchor=j == 1)
        policy = torch.nn.Linear(2, 1)
        t = SimpleNamespace(seed=251, log=[{}] * 12, agent=SimpleNamespace(policy=policy))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            save_step(dest, t, "prefix", ver, -.25)
            reread = torch.load(dest / "251_prefix_12.pt", weights_only=True)
            self.assertTrue(torch.equal(reread["weight"], policy.weight))
            duplicate, cutoff = read_head(dest, 251)
            self.assertEqual(cutoff, -.25)
            for x in np.eye(6):
                self.assertEqual(duplicate.predict_online(x, .3, cutoff),
                                 ver.predict_online(x, .3, cutoff))
