import math
import unittest

import numpy as np
import torch

from cover.conformal_purify import ConformalPurifier
from cover.online_head_verify import DualSpeedCoVeR
from cover.usb_perception import combine_qwen_features, pool_qwen_single_view


class VLMRigorUpgradesTest(unittest.TestCase):
    def test_ipw_gate_corrects_selection_bias_and_checks_ess(self):
        # High-propensity (1.0) cluster where VLM fails (2/2 wrong, head separates well).
        # Low-propensity (0.1) cluster where VLM succeeds (6/6 right on a single cluster).
        # Unweighted mean thinks VLM accuracy is 6/8 = 75% (err=25%) and opens the gate,
        # while IPW with w_high=1, w_low=10 gives VLM acc = 60/62 = 96.77% (err=3.23% <= 5%) -> gate stays closed!
        kw = dict(
            kernel="linear",
            residual_prior_weight=0.0,
            do_no_harm_gate=True,
            gate_min_audited=6,
            gate_max_vlm_err_passthrough=0.05,
            gate_propensity_floor=0.10,
            seed=7,
        )
        cov_unw = DualSpeedCoVeR(0.15, 0.1, gate_use_ipw=False, **kw)
        cov_ipw = DualSpeedCoVeR(0.15, 0.1, gate_use_ipw=True, **kw)

        samples = [
            # 3 low-propensity VLM-correct positives (p=0.10)
            (np.array([1.0, 0.00, 0.0, 0.0]), 1, 0.85, True, 0.10),
            (np.array([1.0, 0.02, 0.0, 0.0]), 1, 0.80, True, 0.10),
            (np.array([1.0, 0.04, 0.0, 0.0]), 1, 0.82, True, 0.10),
            # 3 low-propensity VLM-correct negatives (p=0.10)
            (np.array([0.0, 1.0, 0.00, 0.0]), 0, -0.85, False, 0.10),
            (np.array([0.0, 1.0, 0.02, 0.0]), 0, -0.80, False, 0.10),
            (np.array([0.0, 1.0, 0.04, 0.0]), 0, -0.82, False, 0.10),
            # 2 high-propensity VLM-wrong negatives (p=1.00) on a distinct separable subspace
            (np.array([0.0, 0.0, 1.0, 0.00]), 0, 0.90, True, 1.00),
            (np.array([0.0, 0.0, 1.0, 0.05]), 0, 0.85, True, 1.00),
        ]
        for feat, lbl, pr, vp, ap in samples:
            cov_unw.add_label(feat, lbl, vlm_prior=pr, vlm_positive=vp, is_anchor=False, audit_prob=ap)
            cov_ipw.add_label(feat, lbl, vlm_prior=pr, vlm_positive=vp, is_anchor=False, audit_prob=ap)

        act_unw, info_unw = cov_unw.is_override_active()
        act_ipw, info_ipw = cov_ipw.is_override_active()

        self.assertTrue(act_unw)
        self.assertAlmostEqual(info_unw["vlm_acc"], 6.0 / 8.0, places=9)
        self.assertAlmostEqual(info_unw["ess"], 8.0, places=9)

        self.assertFalse(act_ipw)
        w = np.array([10.0] * 6 + [1.0] * 2, dtype=np.float64)
        wn = w / w.sum()
        exp_ess = float((w.sum() ** 2) / (w ** 2).sum())
        y_pm1 = np.array([1, 1, 1, -1, -1, -1, -1, -1], dtype=np.float64)
        priors = np.array([0.85, 0.80, 0.82, -0.85, -0.80, -0.82, 0.90, 0.85], dtype=np.float64)
        vlm_ok = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float64)
        loo_m = cov_ipw.head.loo_means
        self.assertIsNotNone(loo_m)
        head_ok = ((loo_m > 0.0) == np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)).astype(np.float64)

        self.assertAlmostEqual(info_ipw["ess"], exp_ess, places=9)
        self.assertAlmostEqual(info_ipw["vlm_acc"], float(np.sum(wn * vlm_ok)), places=9)
        self.assertAlmostEqual(info_ipw["head_loo_acc"], float(np.sum(wn * head_ok)), places=9)
        self.assertAlmostEqual(info_ipw["vlm_brier"], float(np.sum(wn * ((y_pm1 - priors) ** 2))), places=9)
        self.assertAlmostEqual(
            info_ipw["head_loo_brier"],
            float(np.sum(wn * ((y_pm1 - np.clip(loo_m, -1.0, 1.0)) ** 2))),
            places=9,
        )

        # ESS check: 6 audited items where 1 item has floor-clamped weight 10 and 5 items have weight 1 -> ESS < 6
        cov_low_ess = DualSpeedCoVeR(
            0.15, 0.1, kernel="linear", do_no_harm_gate=True, gate_min_audited=6,
            gate_use_ipw=True, gate_propensity_floor=0.10, seed=3,
        )
        # propensity 0.01 clamps to 0.10 -> weight 10
        cov_low_ess.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1, vlm_prior=-0.8, vlm_positive=False, is_anchor=False, audit_prob=0.01)
        cov_low_ess.add_label(np.array([1.0, 0.1, 0.0, 0.0]), 1, vlm_prior=0.8, vlm_positive=True, is_anchor=False, audit_prob=1.0)
        cov_low_ess.add_label(np.array([1.0, 0.2, 0.0, 0.0]), 1, vlm_prior=0.8, vlm_positive=True, is_anchor=False, audit_prob=1.0)
        cov_low_ess.add_label(np.array([0.0, 1.0, 0.0, 0.0]), 0, vlm_prior=0.8, vlm_positive=True, is_anchor=False, audit_prob=1.0)
        cov_low_ess.add_label(np.array([0.0, 1.0, 0.1, 0.0]), 0, vlm_prior=0.8, vlm_positive=True, is_anchor=False, audit_prob=1.0)
        cov_low_ess.add_label(np.array([0.0, 1.0, 0.2, 0.0]), 0, vlm_prior=0.8, vlm_positive=True, is_anchor=False, audit_prob=1.0)

        self.assertAlmostEqual(cov_low_ess.head.audit_probs[0], 0.10 if False else 0.01)
        act_ess, info_ess = cov_low_ess.is_override_active()
        # w = [10, 1, 1, 1, 1, 1], sum=15, sum_sq=105 -> ESS = 225/105 = 2.1428 < 6
        self.assertFalse(act_ess)
        self.assertEqual(info_ess["reason"], "insufficient_ess")
        self.assertAlmostEqual(info_ess["ess"], 225.0 / 105.0, places=9)

        with self.assertRaises(ValueError):
            cov_low_ess.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1, audit_prob=0.0)
        with self.assertRaises(ValueError):
            cov_low_ess.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1, audit_prob=float("nan"))

    def test_conformal_mode_loo_exactness_and_nondegeneracy(self):
        # Overlapping cluster (same visual feature with 4 positives and 3 negatives -> Ridge pushes in-sample
        # negative score < 0 or near-miss overlapping cluster pushes LOO negative score higher than in-sample).
        cov_ins = DualSpeedCoVeR(0.15, 0.1, conformal_mode="insample", lcb_beta=0.5, seed=11)
        cov_loo = DualSpeedCoVeR(0.15, 0.1, conformal_mode="loo", lcb_beta=0.5, seed=11)

        # With < 3 negatives, both return 0.15 fallback
        for k in range(3):
            v = np.array([1.0, 0.05 * k, 0.0, 0.0])
            cov_ins.add_label(v, 1)
            cov_loo.add_label(v, 1)
        cov_ins.add_label(np.array([0.0, 1.0, 0.0, 0.0]), 0)
        cov_loo.add_label(np.array([0.0, 1.0, 0.0, 0.0]), 0)
        self.assertAlmostEqual(cov_loo.conformal_threshold(), 0.15, places=9)

        # Construct near-miss overlapping positives and negatives on one shared cluster:
        # 5 positives and 3 negatives at very close vectors so LOO removing a negative raises its LOO score > 0,
        # while in-sample fits all points cleanly or stays strictly <= LOO.
        shared = np.array([1.0, 0.0, 0.0, 0.0])
        for i in range(4):
            cov_ins.add_label(shared + np.array([0.0, 0.0, 0.02 * i, 0.0]), 1)
            cov_loo.add_label(shared + np.array([0.0, 0.0, 0.02 * i, 0.0]), 1)
        for j in range(3):
            nv = shared + np.array([0.0, 0.0, 0.0, 0.02 * (j + 1)])
            cov_ins.add_label(nv, 0)
            cov_loo.add_label(nv, 0)

        q_ins = cov_ins.conformal_threshold(alpha=0.05)
        q_loo = cov_loo.conformal_threshold(alpha=0.05)

        neg_loo = sorted(
            float(cov_loo.head.loo_means[i] - cov_loo.lcb_beta * cov_loo.head.loo_stds[i])
            for i, lbl in enumerate(cov_loo.head.labels)
            if lbl == 0
        )
        idx_k = min(len(neg_loo), math.ceil(0.95 * (len(neg_loo) + 1)))
        self.assertAlmostEqual(q_loo, max(0.0, neg_loo[idx_k - 1]), places=9)
        self.assertGreater(q_loo, 0.0)
        self.assertGreaterEqual(q_loo, q_ins)
        self.assertAlmostEqual(cov_ins.conformal_threshold(mode="loo"), q_loo, places=9)
        with self.assertRaises(ValueError):
            cov_ins.conformal_threshold(mode="bad_mode")

    def test_audit_prob_propagation_across_verifier_and_purifier(self):
        cov = DualSpeedCoVeR(0.15, 0.1, gate_use_ipw=True, seed=0)
        pur = ConformalPurifier(cov, replay_capacity=16, seed=0)

        feat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        feat1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        pur.remember_trajectory(1, 0, 3, feat0, True, 1, 1.0, vlm_prior=0.7, audit_prob=0.32)
        self.assertAlmostEqual(pur.trajectories[3].audit_prob, 0.32, places=6)
        self.assertAlmostEqual(cov.terminals[3].audit_prob, 0.32, places=6)

        pur.remember_trajectory(2, 4, 7, feat1, True, None, 1.0, vlm_prior=0.6, audit_prob=0.15)
        rec = pur.trajectories[7]
        pur.confirm_history_trajectory(rec, 0, audit_prob=0.25)
        self.assertAlmostEqual(rec.audit_prob, 0.25, places=6)
        self.assertAlmostEqual(cov.terminals[7].audit_prob, 0.25, places=6)
        self.assertAlmostEqual(cov.head.audit_probs[-1], 0.25, places=6)

        cov.remember(9, feat1, False, None, vlm_prior=-0.5, audit_prob=0.40)
        cov.confirm_history(cov.terminals[9], 1)
        self.assertAlmostEqual(cov.head.audit_probs[-1], 0.40, places=6)

    def test_qwen_single_view_and_feature_modes(self):
        # Single-view pooling: grid_thw=(1, 4, 6) -> t=1, h_dim=2, w_dim=3, C=16 -> 4*16 = 64 dims, unit norm
        pooler = torch.randn(6, 16)
        grid = torch.tensor([[1, 4, 6]], dtype=torch.long)
        sv = pool_qwen_single_view(pooler, grid)
        self.assertEqual(sv.shape, (64,))
        self.assertEqual(sv.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(sv)), 1.0, places=5)

        vis = np.random.default_rng(1).normal(size=(8192,)).astype(np.float32) * 5.0
        hid_t = torch.randn(1, 2048) * 0.2
        out_v = combine_qwen_features(vis, None, "visual")
        out_h = combine_qwen_features(None, hid_t, "llm_hidden")
        out_b = combine_qwen_features(vis, hid_t, "visual_llm")

        self.assertEqual(out_v.shape, (8192,))
        self.assertEqual(out_h.shape, (2048,))
        self.assertEqual(out_b.shape, (10240,))
        self.assertAlmostEqual(float(np.linalg.norm(out_b)), 1.0, places=5)
        # Equal L2 balance before final normalization: each half carries ~0.5 squared norm
        self.assertAlmostEqual(float(np.sum(out_b[:8192] ** 2)), 0.5, places=5)
        self.assertAlmostEqual(float(np.sum(out_b[8192:] ** 2)), 0.5, places=5)

        with self.assertRaises(ValueError):
            combine_qwen_features(vis, hid_t, "invalid_mode")


if __name__ == "__main__":
    unittest.main()
