import time
import unittest

import numpy as np
import torch
from lerobot.rl.buffer import ReplayBuffer

from cover.online_head_verify import DualSpeedCoVeR
from cover.risk_verify import OnlineFalsePositiveRisk


def _unit(vec):
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


class DualSpeedCoVeRTest(unittest.TestCase):
    def test_hard_negative_update_flips_fake_true_without_collapsing_positives(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=0)
        pos1 = _unit([1.0, 0.2, 0.0, 0.0])
        pos2 = _unit([1.0, -0.2, 0.0, 0.0])
        easy_neg = _unit([0.0, 0.0, 1.0, 0.0])
        fake_true = _unit([0.85, 0.0, 0.0, 0.5])

        verifier.add_label(pos1, 1)
        verifier.add_label(pos2, 1)
        verifier.add_label(easy_neg, 0)
        verifier.add_label(_unit([0.0, 0.0, 0.8, 0.6]), 0)

        # Before Hard Negative correction on fake_true, positive similarity makes it look ambiguous/positive.
        verifier.add_label(fake_true, 0, hard=True)
        self.assertEqual(verifier.hard_negatives, 1)

        reward_ft, _ = verifier.decision(fake_true, vlm_positive=True)
        reward_p1, _ = verifier.decision(pos1, vlm_positive=True)
        reward_p2, _ = verifier.decision(pos2, vlm_positive=True)
        self.assertEqual(reward_ft, 0)
        self.assertEqual(reward_p1, 1)
        self.assertEqual(reward_p2, 1)

    def test_hard_positive_update_recovers_fake_false(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=1)
        pos = _unit([1.0, 0.0, 0.0, 0.0])
        neg1 = _unit([0.0, 1.0, 0.0, 0.0])
        neg2 = _unit([0.0, 0.0, 1.0, 0.0])
        fake_false = _unit([0.4, 0.0, 0.0, 0.9])

        verifier.add_label(pos, 1)
        verifier.add_label(neg1, 0)
        verifier.add_label(neg2, 0)
        verifier.add_label(fake_false, 1, hard=True)
        self.assertEqual(verifier.hard_positives, 1)

        reward_ff, _ = verifier.decision(fake_false, vlm_positive=False)
        self.assertEqual(reward_ff, 1)

    def test_agreement_uses_audit_floor_while_disagreement_and_novelty_trigger_full_audit(self):
        verifier = DualSpeedCoVeR(
            radius=0.05,
            audit_probability=0.1,
            pos_margin=0.25,
            neg_margin=0.25,
            novelty_threshold=0.12,
            min_neg=2,
            seed=2,
        )
        pos_cluster = [_unit([1.0, d, 0.0, 0.0, 0.0, 0.0]) for d in (-0.05, 0.0, 0.05, 0.02)]
        neg_cluster = [_unit([0.0, 0.0, 1.0, d, 0.0, 0.0]) for d in (-0.05, 0.0, 0.05, 0.02)]
        for p in pos_cluster:
            verifier.add_label(p, 1)
        for n in neg_cluster:
            verifier.add_label(n, 0)

        # Confident head=1 & VLM=1 -> low audit_probability
        r_ok, p_ok, kind_ok = verifier.propose(pos_cluster[0], score=-13.0, threshold=-14.0)
        self.assertEqual((r_ok, p_ok, kind_ok), (1, 0.1, "random"))

        # Confident head=1 & VLM=0 -> disagreement full audit
        r_dis, p_dis, kind_dis = verifier.propose(pos_cluster[0], score=-15.0, threshold=-14.0)
        self.assertEqual((r_dis, p_dis, kind_dis), (1, 1.0, "disagree_vlm_neg"))

        # Confident head=0 & critic_high -> critic disagreement query
        r_cri, p_cri, kind_cri = verifier.propose(neg_cluster[0], score=-16.0, threshold=-14.0, critic_high=True)
        self.assertEqual((r_cri, p_cri, kind_cri), (0, 1.0, "critic_disagree"))

        # Orthogonal / lighting-shifted feature triggers high novelty_var -> audit query
        shifted = _unit([0.65, 0.0, 0.0, 0.0, 0.76, 0.0])
        _, _, novelty = verifier.head.predict(shifted)
        self.assertGreater(novelty, 0.12)
        _, p_nov, kind_nov = verifier.propose(shifted, score=-13.0, threshold=-14.0)
        self.assertEqual(p_nov, 1.0)
        self.assertIn(kind_nov, ("novel_pos", "novel_neg", "uncertain_pos", "margin_gray"))

    def test_retroactive_relabel_revokes_unverified_fake_true_without_unverified_promotion(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=3)
        replay = ReplayBuffer(capacity=8, device="cpu", use_drq=False)
        obs = {"observation.state": torch.ones(1, 2)}
        act = torch.zeros(1, 2)

        pos = _unit([1.0, 0.0, 0.0, 0.0])
        neg = _unit([0.0, 1.0, 0.0, 0.0])
        fake_true = _unit([0.5, 0.5, 0.0, 0.0])
        missed_pos = _unit([0.9, 0.1, 0.0, 0.0])

        verifier.add_label(pos, 1)
        verifier.add_label(neg, 0)

        # Episode 0: unverified provisional=1 on fake_true
        replay.add(obs, act, 1.0, obs, True, False)
        verifier.remember(0, fake_true, True, None)
        # Episode 1: unverified provisional=0 on missed_pos
        replay.add(obs, act, 0.0, obs, True, False)
        verifier.remember(1, missed_pos, False, None)

        # Now confirm fake_true as 0 via hard negative (or history candidate)
        cand = verifier.history_candidate(replay)
        self.assertEqual(cand.index, 0)
        verifier.confirm_history(cand, 0)
        revoked, restored = verifier.relabel(replay)
        self.assertEqual((revoked, restored), (1, 0))
        self.assertEqual(replay.rewards[0].item(), 0.0)
        # Unverified 0 must NOT be promoted automatically
        self.assertEqual(replay.rewards[1].item(), 0.0)

        # Confirm episode 1 as 1 -> restores reward
        verifier.confirm_history(verifier.terminals[1], 1)
        revoked2, restored2 = verifier.relabel(replay)
        self.assertEqual((revoked2, restored2), (0, 1))
        self.assertEqual(replay.rewards[1].item(), 1.0)

    def test_vlm_disagreement_fn_lowers_threshold_in_risk_tracker(self):
        risk = OnlineFalsePositiveRisk(-14.0, target=0.1, step=0.2, audit_floor=0.1, fn_step=0.1)
        risk.observe(accepted=1, probability=1.0, label=1, issued=1, vlm_positive=False)
        self.assertEqual(risk.fn_detected, 1)
        # -0.1 (fn_step) + 0.2 * (0 - 0.1) = -0.12
        self.assertAlmostEqual(risk.threshold, -14.12)

    def test_latency_16384d_40_samples(self):
        rng = np.random.default_rng(7)
        verifier = DualSpeedCoVeR(radius=0.02, audit_probability=0.1, min_neg=2, seed=7)
        feats = rng.normal(size=(40, 16384)).astype(np.float32)
        feats /= np.linalg.norm(feats, axis=1, keepdims=True)
        for i in range(39):
            verifier.add_label(feats[i], i % 2)
        t_upd0 = time.perf_counter()
        verifier.add_label(feats[39], 0, hard=True)
        upd_ms = (time.perf_counter() - t_upd0) * 1000.0
        t_pred0 = time.perf_counter()
        verifier.head.predict(feats[0])
        pred_ms = (time.perf_counter() - t_pred0) * 1000.0
        self.assertLess(pred_ms, 5.0)
        self.assertLess(upd_ms, 20.0)

    def test_loo_novelty_variances_exact_and_adaptive_threshold_scales(self):
        rng = np.random.default_rng(11)
        diverse = rng.normal(size=(10, 64)).astype(np.float32)
        diverse /= np.linalg.norm(diverse, axis=1, keepdims=True)

        cov_div = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, novelty_threshold=0.12, seed=11)
        cov_fixed = DualSpeedCoVeR(
            radius=0.05, audit_probability=0.1, novelty_threshold=0.12, adaptive_novelty=False, seed=11
        )
        for i, v in enumerate(diverse):
            cov_div.add_label(v, i % 2)
            cov_fixed.add_label(v, i % 2)

        loo_fast = cov_div.head.loo_novelty_variances()
        self.assertEqual(loo_fast.shape, (10,))

        # Compare closed-form Schur-complement LOO variance against brute-force leave-one-out solve.
        lam = cov_div.head.novelty_lam
        E = cov_div.head.E
        K = (E @ E.T).astype(np.float64) + 1.0
        for i in range(10):
            mask = np.arange(10) != i
            K_sub = K[np.ix_(mask, mask)] + lam * np.eye(9, dtype=np.float64)
            k_col = K[mask, i]
            v_exact = float(K[i, i] - k_col @ np.linalg.solve(K_sub, k_col))
            self.assertAlmostEqual(float(loo_fast[i]), v_exact, places=10)

        self.assertGreater(cov_div.effective_novelty_threshold(), 0.25)
        self.assertAlmostEqual(cov_fixed.effective_novelty_threshold(), 0.12)

        # Tightly clustered features keep the adaptive threshold compact.
        cov_tight = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, novelty_threshold=0.12, seed=12)
        base_pos = np.eye(1, 64, 0, dtype=np.float32)[0]
        base_neg = np.eye(1, 64, 1, dtype=np.float32)[0]
        for i in range(5):
            p = _unit(base_pos + rng.normal(0.0, 0.02, size=64))
            n = _unit(base_neg + rng.normal(0.0, 0.02, size=64))
            cov_tight.add_label(p, 1)
            cov_tight.add_label(n, 0)
        self.assertLessEqual(cov_tight.effective_novelty_threshold(), 0.12)


if __name__ == "__main__":
    unittest.main()
