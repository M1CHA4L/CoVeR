"""Unit tests for the localized Correction Head, exact multiscale LOO, IDRL conditioning, and fragility ranking."""
from copy import deepcopy
import unittest

import numpy as np

from cover import bidirectional_audit as ba
from cover.online_head_verify import DualSpeedCoVeR, FastDualKernelEnsemble, vlm_prior_from_score
from experiments.visual_audit import localized_gain_query as lgq


def _unit(v):
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


class LocalizedHeadAndFragilityTests(unittest.TestCase):
    def test_localized_head_prevents_single_negative_global_collapse(self):
        """Adding 1 negative in a false-positive cluster must veto that cluster without collapsing historical successes."""
        # Narrow visual cone mimicking Qwen3-VL embeddings (pairwise cosines ~0.85..0.97)
        rng = np.random.default_rng(42)
        base_dir = _unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        c_anchor = _unit(base_dir + np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
        c_hist_pos = _unit(base_dir + np.array([0.0, 0.20, 0.16, 0.0, 0.0, 0.0], dtype=np.float32))
        c_hack = _unit(base_dir + np.array([0.0, 0.0, 0.0, 0.30, 0.0, 0.0], dtype=np.float32))
        c_old_neg = _unit(base_dir + np.array([0.0, 0.0, 0.0, 0.0, 0.55, 0.0], dtype=np.float32))

        anchors = [_unit(c_anchor + rng.normal(0.0, 0.015, size=6)) for _ in range(5)]
        hist_pos = [_unit(c_hist_pos + rng.normal(0.0, 0.015, size=6)) for _ in range(4)]
        old_negs = [_unit(c_old_neg + rng.normal(0.0, 0.02, size=6)) for _ in range(3)]
        hack_pts = [_unit(c_hack + rng.normal(0.0, 0.015, size=6)) for _ in range(4)]

        dmat = np.maximum(0.0, 1.0 - np.stack(anchors) @ np.stack(anchors).T)
        np.fill_diagonal(dmat, np.inf)
        radius = float(max(0.01, np.median(dmat.min(axis=1)) / 2.0))

        ver_old = DualSpeedCoVeR.make_calibrated(radius, 0.10, seed=7, hard_weight=2.0)
        ver_loc = DualSpeedCoVeR.make_localized(radius, 0.10, seed=7, hard_weight=2.0)

        for v in (ver_old, ver_loc):
            for a in anchors:
                v.add_label(a, 1, is_anchor=True, vlm_positive=True)
            for hp in hist_pos[:2]:
                v.add_label(hp, 1, is_anchor=False, vlm_positive=True)
            for n in old_negs:
                v.add_label(n, 0, hard=False, is_anchor=False, vlm_positive=False)

        # Add ONE isolated hard negative in the reward-hacking cluster
        for v in (ver_old, ver_loc):
            v.add_label(hack_pts[0], 0, hard=True, is_anchor=False, vlm_positive=True)

        # Original global LOO spikes q_conf and wipes out historical true successes!
        old_hist_acc = sum(ver_old.predict_online(hp, 1.0, 0.0)[0] for hp in hist_pos[2:])
        loc_hist_acc = sum(ver_loc.predict_online(hp, 1.0, 0.0)[0] for hp in hist_pos[2:])
        loc_hack_fp = sum(ver_loc.predict_online(hk, 1.0, 0.0)[0] for hk in hack_pts[1:])

        self.assertGreater(ver_old.conformal_threshold(), ver_loc.conformal_threshold())
        self.assertEqual(loc_hist_acc, 2, "Localized head must preserve historical true successes")
        self.assertEqual(loc_hack_fp, 0, "Localized head must veto the reward-hacking cluster")
        self.assertGreaterEqual(loc_hist_acc, old_hist_acc)
        # Check ranking reversal preserved: old (hist_pos) > new (hack_pts)
        self.assertGreater(loc_hist_acc - loc_hack_fp, 0)

    def test_multiscale_loo_identity_and_idrl_kernel_conditioning(self):
        """Verify closed-form LOO equals brute-force refit and IDRL covariance is PSD & exact for multiscale."""
        rng = np.random.default_rng(19)
        ens = FastDualKernelEnsemble(
            k=3,
            lambdas=(0.03, 0.06, 0.10),
            novelty_lam=0.05,
            seed=19,
            kernel="multiscale",
            rbf_gamma=12.0,
            multiscale_eta=3.0,
            max_class_weight_ratio=3.0,
        )
        feats = [_unit(rng.normal(size=8)) for _ in range(7)]
        labels = [1, 1, 1, 1, 0, 0, 0]
        for f, y in zip(feats, labels, strict=True):
            ens.add_label(f, y, weight=1.5 if y == 0 else 1.0)

        # Brute-force leave-one-out check using the exact same weights wj = w_bal * boot
        E = np.stack(ens.features)
        K = ens._kernel_matrix(E)
        n = len(labels)
        y_arr = np.asarray(labels, dtype=np.float64)
        pos, neg = y_arr == 1, y_arr == 0
        w_base = np.asarray(ens.weights, dtype=np.float64)
        ps = min(3.0, 0.5 * n / w_base[pos].sum())
        ns = min(3.0, 0.5 * n / w_base[neg].sum())
        w_bal = np.where(pos, w_base * ps, w_base * ns)
        boot = np.stack(ens.boot_weights)
        y_pm1 = y_arr * 2.0 - 1.0

        for idx in range(n):
            keep = [i for i in range(n) if i != idx]
            preds_j = []
            for j in range(ens.k):
                wj = np.maximum(1e-3, w_bal * boot[:, j])
                A_sub = K[np.ix_(keep, keep)] + np.diag(ens.lambdas[j] / wj[keep])
                alpha_sub = np.linalg.solve(A_sub, y_pm1[keep])
                preds_j.append(float(alpha_sub @ K[keep, idx]))
            self.assertAlmostEqual(float(np.mean(preds_j)), float(ens.loo_means[idx]), places=10)
            self.assertAlmostEqual(float(np.std(preds_j)), float(ens.loo_stds[idx]), places=10)

        # Verify IDRL posterior covariance conditioning on DualSpeedCoVeR.make_localized
        ver = DualSpeedCoVeR.make_localized(0.05, seed=7)
        for f, y in zip(feats, labels, strict=True):
            ver.add_label(f, y, is_anchor=bool(y), vlm_positive=bool(y))
        old = lgq.records(np.stack(feats[:3]), [1.0, 1.0, -1.0], 0.0)
        new = lgq.records(np.stack(feats[3:6]), [1.0, -1.0, 1.0], 0.0)
        cov = lgq.kernel_posterior_cov(ver, [*old, *new])
        eigvals = np.linalg.eigvalsh(cov)
        self.assertGreaterEqual(float(eigvals.min()), -1e-9)
        info = lgq.information(cov, float(ver.head.novelty_lam))
        self.assertEqual(info.shape, (3,))
        self.assertTrue(np.all(np.isfinite(info)) and np.all(info >= 0.0))

    def test_fragility_penalizes_old_collapse_and_is_leak_free_order_invariant(self):
        rng = np.random.default_rng(7)
        ver = DualSpeedCoVeR.make_localized(0.05, seed=7)
        e0 = _unit([1.0, 0.0, 0.0, 0.0, 0.0])
        e1 = _unit([0.0, 1.0, 0.0, 0.0, 0.0])
        e2 = _unit([0.7, 0.0, 0.7, 0.0, 0.0])
        for _ in range(4):
            ver.add_label(_unit(e0 + rng.normal(0.0, 0.01, 5)), 1, is_anchor=True, vlm_positive=True)
        for _ in range(3):
            ver.add_label(_unit(e1 + rng.normal(0.0, 0.01, 5)), 0, is_anchor=False, vlm_positive=False)

        old = lgq.records(np.stack([e0, e1, e1]), [1.0, -1.0, -1.0], 0.0)
        new = lgq.records(np.stack([e0, e2, e2]), [1.0, 1.0, 1.0], 0.0)

        rng_before = deepcopy(ver.head.rng.bit_generator.state)
        n_before = len(ver.head.labels)
        sc = lgq.rank(ver, 0.0, old, new)
        self.assertEqual(ver.head.rng.bit_generator.state, rng_before)
        self.assertEqual(len(ver.head.labels), n_before)

        # Permutation invariance across shuffling `old` and `new`
        perm_old = [old[2], old[0], old[1]]
        perm_new = [new[1], new[2], new[0]]
        sc_p = lgq.rank(ver, 0.0, perm_old, perm_new)
        for key in ("risk", "idrl", "cf", "fragility", "anchor_safe_fragility"):
            np.testing.assert_allclose(sc_p[key], np.array([sc[key][1], sc[key][2], sc[key][0]]), atol=1e-10)

        # Confirming e2 (index 1 or 2) should be preferred over e0 (index 0, which matches old's positive!)
        pick = lgq.select("fragility", sc, seed=11)
        self.assertIn(pick, (1, 2))
        self.assertGreaterEqual(sc["collateral_old_loss"][0], sc["collateral_old_loss"][1])


if __name__ == "__main__":
    unittest.main()
