"""Unit tests for CoVeR reward head fixes (LOO conformal, VLM veto, OnlineAuditTrigger)."""
import unittest

import numpy as np

from cover.online_head_verify import DualSpeedCoVeR, OnlineAuditTrigger, vlm_prior_from_score


class CoVeRHeadFixesTests(unittest.TestCase):
    def test_loo_conformal_prevents_insample_zero_collapse_on_hard_negatives(self):
        rng = np.random.default_rng(17)
        d = 64
        # Build realistic overlapping near-miss failures on a shared visual cluster (e.g., cube near bin rim)
        pos_center = np.zeros(d, dtype=np.float32)
        pos_center[0] = 1.0
        neg_near = pos_center.copy()
        neg_near[1] = 0.02

        legacy = DualSpeedCoVeR(0.15, 0.10, conformal_mode="insample", lcb_beta=0.5, seed=7)
        fixed = DualSpeedCoVeR.make_calibrated(0.15, 0.10, lcb_beta=0.5, seed=7)

        for i in range(6):
            v = pos_center + 0.04 * rng.standard_normal(d).astype(np.float32)
            pr = vlm_prior_from_score(0.8, 0.0, scale=fixed.prior_scale)
            legacy.add_label(v, 1, vlm_prior=pr, vlm_positive=True, is_anchor=(i < 5))
            fixed.add_label(v, 1, vlm_prior=pr, vlm_positive=True, is_anchor=(i < 5))
        for i in range(3):
            v = neg_near + 0.04 * rng.standard_normal(d).astype(np.float32)
            pr = vlm_prior_from_score(0.4, 0.0, scale=fixed.prior_scale)
            legacy.add_label(v, 0, hard=False, vlm_prior=pr, vlm_positive=True, is_anchor=False)
            fixed.add_label(v, 0, hard=False, vlm_prior=pr, vlm_positive=True, is_anchor=False)

        q_legacy = legacy.conformal_threshold(alpha=0.05)
        q_fixed = fixed.conformal_threshold(alpha=0.05)
        self.assertLess(q_legacy, q_fixed)
        self.assertGreater(q_fixed, 0.05)

        # Unseen near-miss failure should be rejected by fixed LOO head
        test_fp = neg_near + 0.03 * rng.standard_normal(d).astype(np.float32)
        issued_fixed, info_fixed = fixed.predict_online(test_fp, score=0.25, threshold=0.0)
        self.assertEqual(issued_fixed, 0)
        self.assertIn(info_fixed["reason"], ("blocked_conformal", "blocked_novel"))

    def test_require_vlm_pos_eliminates_invented_false_positives(self):
        d = 16
        pos_vec = np.zeros(d, dtype=np.float32)
        pos_vec[0] = 1.0
        neg_vec = np.zeros(d, dtype=np.float32)
        neg_vec[1] = 1.0

        ver = DualSpeedCoVeR.make_calibrated(0.15, 0.10, seed=5, require_vlm_pos=True)
        for _ in range(5):
            ver.add_label(pos_vec, 1, vlm_prior=0.8, vlm_positive=True, is_anchor=True)
        for _ in range(3):
            ver.add_label(neg_vec, 0, vlm_prior=-0.8, vlm_positive=False, is_anchor=False)

        # Even on a feature identical to positive anchors, VLM negative (score <= threshold) is vetoed
        issued, info = ver.predict_online(pos_vec, score=-0.5, threshold=0.0)
        self.assertEqual(issued, 0)
        self.assertEqual(info["reason"], "vlm_neg_veto")
        rew_v, _, reason_v = ver.predict_verified(pos_vec, score=-0.5, threshold=0.0)
        self.assertEqual(rew_v, 0)
        self.assertEqual(reason_v, "vlm_neg_veto")

    def test_online_audit_trigger_rescues_ood_shifted_region_recall(self):
        d = 32
        old_pos = np.zeros(d, dtype=np.float32)
        old_pos[0] = 1.0
        old_neg = np.zeros(d, dtype=np.float32)
        old_neg[1] = 1.0
        new_pos = np.zeros(d, dtype=np.float32)
        new_pos[2] = 1.0  # orthogonal shifted visual region

        ver = DualSpeedCoVeR.make_calibrated(0.15, 0.10, seed=9)
        rng = np.random.default_rng(9)
        for _ in range(5):
            ver.add_label(old_pos + 0.01 * rng.standard_normal(d).astype(np.float32), 1, vlm_prior=0.8, vlm_positive=True, is_anchor=True)
        for _ in range(4):
            ver.add_label(old_neg + 0.01 * rng.standard_normal(d).astype(np.float32), 0, vlm_prior=0.4, vlm_positive=True, is_anchor=False)

        # Before online adaptation, OOD new_pos is blocked by novelty
        issued0, info0 = ver.predict_online(new_pos, score=0.9, threshold=0.0)
        self.assertEqual(issued0, 0)
        self.assertEqual(info0["reason"], "blocked_novel")

        trig = OnlineAuditTrigger(max_queries=4, min_gap=2)
        # VLM negative must NEVER consume a query
        self.assertFalse(trig.should_query(1, vlm_pos=False, issued=0, reason="vlm_neg_veto"))
        # VLM positive blocked by novelty triggers confirmation
        self.assertTrue(trig.should_query(1, vlm_pos=True, issued=issued0, reason=info0["reason"]))
        trig.confirm(ver, 1, new_pos, 1, score=0.9, threshold=0.0, reason=info0["reason"])
        # Cooldown enforced
        self.assertFalse(trig.should_query(2, vlm_pos=True, issued=0, reason="blocked_novel"))
        # Confirm a second nearby new_pos point after cooldown -> recall unlocks to 100%
        p2 = new_pos + 0.01 * rng.standard_normal(d).astype(np.float32)
        trig.confirm(ver, 3, p2, 1, score=0.9, threshold=0.0, reason="blocked_novel")

        hits = 0
        for _ in range(5):
            q = new_pos + 0.01 * rng.standard_normal(d).astype(np.float32)
            iss, _ = ver.predict_online(q, score=0.9, threshold=0.0)
            hits += iss
        self.assertEqual(hits, 5)
        self.assertEqual(trig.used, 2)


if __name__ == "__main__":
    unittest.main()
