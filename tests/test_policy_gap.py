import unittest

import numpy as np

from experiments.visual_audit import probe_policy_gap as p


class TestPolicyGap(unittest.TestCase):
    def test_mixture_and_splits(self):
        ids = np.repeat(np.arange(6), 3)
        kinds = np.tile(["earlier", "near", "end"], 6)
        y = (kinds == "end").astype(float)
        pred = (kinds != "earlier").astype(float)
        splits = list(p.partitions(ids))
        self.assertEqual(len(splits), 90)
        for a, b, c in splits:
            self.assertEqual(sum(map(len, (set(ids[a]), set(ids[b]), set(ids[c])))), 6)
            self.assertFalse(set(ids[a]) & set(ids[b]))
            self.assertFalse(set(ids[c]) & set(ids[a]) | set(ids[c]) & set(ids[b]))
            for target in ("near", "end"):
                w = p.weights(kinds[b], target)
                self.assertAlmostEqual(w.sum(), 0.)
                self.assertAlmostEqual(w @ pred[b], .29)
                self.assertAlmostEqual(w @ y[b], .29 if target == "end" else 0.)

    def test_equal_effect_on_both_policies_cancels(self):
        before = np.array([0., 1., 1.])
        # The second candidate changes two values without changing the policy gap.
        no = np.array([[0., 0., 1.], [0., 1., 0.]])
        yes = np.stack([before, before])
        w = np.array([-.29, .29, 0.])
        res = p.impacts(before, no, yes, w, np.array([.2, .7]))
        np.testing.assert_allclose(res["drop_no"], [.29, 0.])
        np.testing.assert_allclose(res["expected_drop"], [.058, 0.])
        self.assertEqual(p.best(np.zeros(2)).tolist(), [.5, .5])

    def test_recording_confirmed_positives_does_not_change_the_global_model(self):
        prob = np.array([.5, .5])
        # The first selection is a true positive. The second is a false positive.
        got = p.outcomes(prob, np.array([1, 0]), np.array([False, True]),
                         np.array([0., .1]), np.array([.25, .75]),
                         np.array([.5, .5]), .29, .29)
        self.assertAlmostEqual(got["selected_fp"], .5)
        self.assertAlmostEqual(got["after_mae"], .24)
        self.assertAlmostEqual(got["negative_only_mae"], .095)
        self.assertAlmostEqual(got["positive_worsens"], .5)

    def test_held_out_predictions_cannot_affect_rank(self):
        ref = np.array([False, False, True, True, True, False])
        candidate = np.array([True, True, False, False, False, False])
        w = np.array([-.29, .29, 0.])
        rng = np.random.default_rng(17)
        data = dict(before=np.array([1, 1, 0, 1, 1, 0]), novelty=rng.random(6),
                    p_no=rng.random(6), kernel=rng.random((6, 6)),
                    no=rng.integers(2, size=(6, 6)), yes=rng.integers(2, size=(6, 6)))
        original = p.rank(data, candidate, ref, w)
        for k in ["kernel", "no", "yes"]:
            data[k][:, ~ref] = 1 - data[k][:, ~ref]
        data["before"][5] = 1
        changed = p.rank(data, candidate, ref, w)
        for method, prob in original.items():
            self.assertAlmostEqual(prob.sum(), 1.)
            np.testing.assert_equal(changed[method], prob)
        with self.assertRaises(ValueError):
            p.rank(data, candidate, candidate, w)

    def test_virtual_updates_are_repeatable_and_do_not_mutate_parent(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 6))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        scores = np.tile([-1., 1.], 15)
        rows = [dict(init_id=i // 2, kind=("earlier", "end")[i % 2], truth=i % 2,
                     feat=x[i], score=scores[i]) for i in range(12)]
        base = p.fit(rows)
        f = x[12:]
        with self.assertRaises(ValueError):
            next(p.partitions(np.repeat(np.arange(5), 3)))
        old_n = len(base[0].head.labels)
        a = p.counterfactuals(base, f, scores[12:])
        self.assertEqual(old_n, len(base[0].head.labels))
        b = p.counterfactuals(base, f, scores[12:])
        for k in ("before", "no", "yes", "p_no"):
            np.testing.assert_allclose(a[k], b[k])
        self.assertEqual(a["no"].shape, (18, 18))
