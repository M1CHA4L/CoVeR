import unittest

import numpy as np
import torch
from lerobot.rl.buffer import ReplayBuffer

from cover.conformal_purify import ConformalPurifier
from cover.online_head_verify import DualSpeedCoVeR, FastDualKernelEnsemble, vlm_prior_from_score
from cover.rl_sac import OBS_KEY


def _make_unit_vecs(rng: np.random.Generator, n: int, dim: int = 8) -> np.ndarray:
    x = rng.normal(size=(n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


class GuardedResidualVerifyTest(unittest.TestCase):
    def _brute_force_loo_means(self, head: FastDualKernelEnsemble) -> np.ndarray:
        E = np.stack(head.features)
        K = head._kernel_matrix(E)
        n = len(head.features)
        y = np.asarray(head.labels, dtype=np.float64)
        pos = y == 1
        w_base = np.asarray(head.weights, dtype=np.float64)
        w_bal = np.where(pos, w_base * (0.5 * n / w_base[pos].sum()), w_base * (0.5 * n / w_base[~pos].sum()))
        boot = np.stack(head.boot_weights)
        y_pm1 = y * 2.0 - 1.0
        targets = y_pm1 - head.residual_prior_weight * np.asarray(head.priors, dtype=np.float64)

        loo = np.empty((head.k, n), dtype=np.float64)
        for j in range(head.k):
            wj = np.maximum(1e-3, w_bal * boot[:, j])
            reg = head.lambdas[j] / wj
            for i in range(n):
                mask = np.arange(n) != i
                K_sub = K[np.ix_(mask, mask)]
                A_sub = K_sub + np.diag(reg[mask])
                alpha_sub = np.linalg.solve(A_sub, targets[mask])
                res_i = float(K[i, mask] @ alpha_sub)
                loo[j, i] = head.residual_prior_weight * head.priors[i] + res_i
        return loo.mean(axis=0)

    def test_closed_form_loo_matches_brute_force_for_linear_and_rbf(self):
        rng = np.random.default_rng(42)
        feats = _make_unit_vecs(rng, 10, dim=12)
        labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        priors = rng.uniform(-0.9, 0.9, size=10).tolist()
        weights = [1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.5, 2.0, 1.0]

        for kernel, gamma in (("linear", None), ("rbf", 1.25)):
            head = FastDualKernelEnsemble(kernel=kernel, rbf_gamma=gamma, residual_prior_weight=1.0, seed=5)
            for feat, lbl, w, pr in zip(feats, labels, weights, priors, strict=True):
                head.add_label(feat, lbl, weight=w, vlm_prior=pr, vlm_positive=(pr > 0.0), is_audited=True)
            bf = self._brute_force_loo_means(head)
            np.testing.assert_allclose(head.loo_means, bf, atol=1e-9, rtol=1e-9)

    def test_rbf_residual_reverts_to_prior_far_from_labeled_points(self):
        head = FastDualKernelEnsemble(kernel="rbf", rbf_gamma=4.0, residual_prior_weight=1.0, seed=0)
        head.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1, vlm_prior=0.8, vlm_positive=True)
        head.add_label(np.array([0.8, 0.6, 0.0, 0.0]), 1, vlm_prior=0.7, vlm_positive=True)
        head.add_label(np.array([0.0, 1.0, 0.0, 0.0]), 0, vlm_prior=-0.6, vlm_positive=False)
        head.add_label(np.array([0.0, 0.9, 0.436, 0.0]), 0, vlm_prior=-0.7, vlm_positive=False)

        far = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        mean_pos, _, _ = head.predict(far, prior=0.9)
        mean_neg, _, _ = head.predict(far, prior=-0.9)
        self.assertAlmostEqual(mean_pos, 0.9, delta=0.05)
        self.assertAlmostEqual(mean_neg, -0.9, delta=0.05)

    def test_do_no_harm_loo_gate_behavior(self):
        # 1. Fewer than gate_min_audited (anchors excluded from n_audited) -> inactive
        cov = DualSpeedCoVeR(0.15, 0.1, kernel="rbf", residual_prior_weight=1.0, do_no_harm_gate=True, gate_min_audited=6, seed=1)
        for _ in range(5):
            cov.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1, vlm_prior=0.9, vlm_positive=True, is_anchor=True)
        cov.add_label(np.array([0.0, 1.0, 0.0, 0.0]), 0, vlm_prior=0.8, vlm_positive=True, is_anchor=False)
        cov.add_label(np.array([0.0, 0.9, 0.4, 0.0]), 0, vlm_prior=0.8, vlm_positive=True, is_anchor=False)
        active, info = cov.is_override_active()
        self.assertFalse(active)
        self.assertEqual(info["n_audited"], 2)
        rew, prob, reason = cov.propose(np.array([0.0, 1.0, 0.0, 0.0]), 2.0, 1.0)
        self.assertEqual(rew, 1)
        self.assertEqual(reason, "gated")
        rew_ood, prob_ood, reason_ood = cov.propose(np.array([0.0, 0.0, 1.0, 0.0]), 2.0, 1.0)
        self.assertEqual(rew_ood, 1)
        self.assertGreater(prob_ood, 0.0)
        self.assertTrue(reason_ood.endswith("gated"))

        # 2. VLM error <= gate_max_vlm_err_passthrough (all 8 audited agree with VLM) -> inactive
        cov_strong = DualSpeedCoVeR(0.15, 0.1, kernel="rbf", residual_prior_weight=1.0, do_no_harm_gate=True, gate_min_audited=6, seed=2)
        pos_cluster = np.array([1.0, 0.0, 0.0, 0.0])
        neg_cluster = np.array([0.0, 1.0, 0.0, 0.0])
        for _ in range(4):
            cov_strong.add_label(pos_cluster, 1, vlm_prior=0.8, vlm_positive=True, is_anchor=False)
            cov_strong.add_label(neg_cluster, 0, vlm_prior=-0.8, vlm_positive=False, is_anchor=False)
        self.assertFalse(cov_strong.is_override_active()[0])

        # 3. Moderate VLM error (25%) on indistinguishable/overlapping features -> head LOO cannot beat VLM -> inactive
        cov_insep = DualSpeedCoVeR(0.15, 0.1, kernel="rbf", residual_prior_weight=1.0, do_no_harm_gate=True, gate_min_audited=6, seed=3)
        same_feat = np.array([1.0, 0.0, 0.0, 0.0])
        # 6 correct VLM predictions + 2 wrong VLM predictions all on the exact same feature
        for i in range(6):
            lbl = 1 if i < 3 else 0
            pr = 0.8 if lbl == 1 else -0.8
            cov_insep.add_label(same_feat, lbl, vlm_prior=pr, vlm_positive=(lbl == 1), is_anchor=False)
        cov_insep.add_label(same_feat, 0, vlm_prior=0.8, vlm_positive=True, is_anchor=False)
        cov_insep.add_label(same_feat, 1, vlm_prior=-0.8, vlm_positive=False, is_anchor=False)
        active_insep, info_insep = cov_insep.is_override_active()
        self.assertFalse(active_insep)
        self.assertLessEqual(info_insep["head_loo_acc"], info_insep["vlm_acc"] + 1e-12)

        # 4. High VLM error (>50% FPs) on separable features -> active
        cov_sep = DualSpeedCoVeR(0.15, 0.1, kernel="rbf", residual_prior_weight=1.0, do_no_harm_gate=True, gate_min_audited=6, seed=4)
        for j in range(4):
            p_v = np.array([1.0, 0.05 * j, 0.0, 0.0])
            n_v = np.array([0.0, 1.0, 0.05 * j, 0.0])
            cov_sep.add_label(p_v, 1, vlm_prior=0.8, vlm_positive=True, is_anchor=False)
            cov_sep.add_label(n_v, 0, vlm_prior=0.9, vlm_positive=True, is_anchor=False)
        active_sep, info_sep = cov_sep.is_override_active()
        self.assertTrue(active_sep)
        self.assertGreater(info_sep["head_loo_acc"], info_sep["vlm_acc"])

    def test_neg_proximity_revoke_and_conformal_purifier_preserve_ood_positives(self):
        cov = DualSpeedCoVeR(
            0.15,
            0.1,
            kernel="rbf",
            residual_prior_weight=1.0,
            do_no_harm_gate=True,
            gate_min_audited=6,
            neg_proximity_revoke=True,
            seed=9,
        )
        # Separable cluster where VLM wrongly predicted positive on negatives (high VLM error -> gate active)
        for j in range(4):
            cov.add_label(np.array([1.0, 0.02 * j, 0.0, 0.0, 0.0, 0.0]), 1, vlm_prior=0.8, vlm_positive=True, is_anchor=False)
            cov.add_label(np.array([0.0, 1.0, 0.02 * j, 0.0, 0.0, 0.0]), 0, vlm_prior=0.9, vlm_positive=True, is_anchor=False)
        self.assertTrue(cov.is_override_active()[0])

        near_neg_feat = np.array([0.0, 0.99, 0.05, 0.0, 0.0, 0.0], dtype=np.float32)
        ood_pos_feat = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        r_neg, w_neg, reason_neg = cov.predict_verified(near_neg_feat, 2.0, 1.0)
        self.assertEqual(r_neg, 0)
        self.assertEqual(w_neg, 1.0)
        self.assertEqual(reason_neg, "neg_prox_revoke")

        r_ood, w_ood, reason_ood = cov.predict_verified(ood_pos_feat, 2.0, 1.0)
        self.assertEqual(r_ood, 1)
        self.assertLess(w_ood, 1.0)
        self.assertGreaterEqual(w_ood, 0.15)
        self.assertEqual(reason_ood, "ood_vlm_keep_soft")

        # Integration through ConformalPurifier keeps dones/truncateds untouched & propagates vlm_prior
        replay = ReplayBuffer(capacity=32, device="cpu", use_drq=False)
        pur = ConformalPurifier(cov, replay_capacity=32, alpha=0.05, unlearn_passes=0, seed=11)

        s_t = {OBS_KEY: torch.zeros((1, 4), dtype=torch.float32)}
        a_t = torch.zeros((1, 2), dtype=torch.float32)
        ns_t = {OBS_KEY: torch.ones((1, 4), dtype=torch.float32)}

        replay.add(s_t, a_t, 1.0, ns_t, False, True)
        pur.remember_trajectory(1, 0, 0, near_neg_feat, True, None, 1.0, vlm_prior=vlm_prior_from_score(2.0, 1.0))

        replay.add(s_t, a_t, 1.0, ns_t, False, True)
        pur.remember_trajectory(2, 1, 1, ood_pos_feat, True, None, 1.0, vlm_prior=vlm_prior_from_score(2.0, 1.0))

        saved_dones = replay.dones[:2].clone()
        saved_truncs = replay.truncateds[:2].clone()
        rev, _, _ = pur.purify_replay(replay, allow_soft_restore=False, queue_mode="uniform")
        self.assertEqual(rev, 1)
        self.assertEqual(float(replay.rewards[0].item()), 0.0)
        self.assertEqual(float(replay.rewards[1].item()), 1.0)
        self.assertLess(float(pur.td_weights[1]), 1.0)
        self.assertTrue(torch.equal(replay.dones[:2], saved_dones))
        self.assertTrue(torch.equal(replay.truncateds[:2], saved_truncs))

        # confirm_history_trajectory propagates vlm_prior to head.priors
        n_before = len(cov.head.priors)
        pur.confirm_history_trajectory(pur.trajectories[1], 1)
        self.assertEqual(len(cov.head.priors), n_before + 1)
        self.assertAlmostEqual(cov.head.priors[-1], vlm_prior_from_score(2.0, 1.0))

    def test_conformal_threshold_accounts_for_residual_priors_and_legacy_defaults(self):
        legacy = DualSpeedCoVeR(0.15, 0.1, seed=0)
        self.assertFalse(legacy.uses_guarded_mode())
        self.assertEqual(legacy.kernel, "linear")
        self.assertEqual(legacy.residual_prior_weight, 0.0)

        guarded = DualSpeedCoVeR(0.15, 0.1, kernel="rbf", residual_prior_weight=1.0, seed=0)
        self.assertTrue(guarded.uses_guarded_mode())
        # Add 3 negative labels with strong positive VLM prior -> mean - std shifts upward with prior
        guarded.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1, vlm_prior=0.9, vlm_positive=True)
        for k in range(3):
            guarded.add_label(np.array([0.0, 1.0, 0.05 * k, 0.0]), 0, vlm_prior=0.95, vlm_positive=True)
        q_with_prior = guarded.conformal_threshold(alpha=0.05)

        expected = []
        for feat, lbl, pr in zip(guarded.head.features, guarded.head.labels, guarded.head.priors, strict=True):
            if lbl == 0:
                m, s, _ = guarded.head.predict(feat, prior=pr)
                expected.append(m - guarded.lcb_beta * s)
        expected.sort()
        self.assertAlmostEqual(q_with_prior, max(0.0, expected[-1]))

    def test_gate_allows_restore_only_when_override_active(self):
        cov = DualSpeedCoVeR(
            0.15,
            0.1,
            kernel="linear",
            residual_prior_weight=1.0,
            do_no_harm_gate=True,
            gate_min_audited=6,
            gate_allows_restore=True,
            seed=12,
        )
        pos_f = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        neg_f = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        # Gate inactive before gate_min_audited -> strictly passthrough VLM negative
        cov.add_label(pos_f, 1, vlm_prior=0.8, vlm_positive=True, is_anchor=True)
        cov.add_label(neg_f, 0, vlm_prior=0.9, vlm_positive=True, is_anchor=False)
        cov.add_label(np.array([0.0, 0.99, 0.1, 0.0]), 0, vlm_prior=0.9, vlm_positive=True, is_anchor=False)
        r_pre, w_pre, reason_pre = cov.predict_verified(pos_f, vlm_prior=-0.8, vlm_positive=False)
        self.assertEqual((r_pre, w_pre, reason_pre), (0, 1.0, "gate_passthrough_vlm"))

        # Add separable audited points where VLM frequently errs -> gate becomes active
        for j in range(1, 5):
            cov.add_label(np.array([1.0, 0.02 * j, 0.0, 0.0]), 1, vlm_prior=-0.2, vlm_positive=False, is_anchor=False)
            cov.add_label(np.array([0.0, 1.0, 0.02 * j, 0.0]), 0, vlm_prior=0.9, vlm_positive=True, is_anchor=False)
        self.assertTrue(cov.is_override_active()[0])

        # Default allow_restore=None uses gate_allows_restore -> restores confident positive
        r_rest, w_rest, reason_rest = cov.predict_verified(pos_f, vlm_prior=-0.2, vlm_positive=False)
        self.assertEqual((r_rest, w_rest, reason_rest), (1, 1.0, "gated_restore_pos"))

        # Explicit allow_restore=False still blocks restoration (replay purification invariant)
        r_blk, w_blk, reason_blk = cov.predict_verified(pos_f, vlm_prior=-0.2, vlm_positive=False, allow_restore=False)
        self.assertEqual((r_blk, w_blk, reason_blk), (0, 1.0, "keep_vlm_neg"))
