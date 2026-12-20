"""Behavioral tests for the ungated, equal-cost audit experiment."""
from copy import deepcopy
import unittest

import numpy as np

from cover.online_head_verify import DualSpeedCoVeR
from experiments.visual_audit import gain_query as g


def head():
    ver = DualSpeedCoVeR.make_calibrated(.15, seed=7, hard_weight=2.)
    for y in [1, 0]*4:
        ver.add_label(np.eye(3)[1-y], y, is_anchor=bool(y), vlm_positive=bool(y))
    return ver


def batch(ids):
    return g.records(np.eye(3)[ids], [1. if i == 0 else -1. for i in ids], 0.)


class QueryRules(unittest.TestCase):
    def test_all_candidates_including_high_confidence_and_double_negative(self):
        ver = head()
        before = deepcopy(ver.head.rng.bit_generator.state)
        new = batch([0, 1, 2])
        scores = g.rank(ver, 0., batch([1, 1, 1]), new)
        self.assertLess(scores["risk"][0], .35)
        self.assertEqual(len(scores["risk"]), 3)
        self.assertEqual(g.select("vice", scores, 12), 0)
        self.assertEqual(g.select("shift", scores, 12), 0)
        self.assertEqual(set(g.select("random", scores, s) for s in range(60)), {0, 1, 2})
        self.assertEqual(ver.head.rng.bit_generator.state, before)
        self.assertEqual(len(ver.head.labels), 8)

    def test_idrl_ignores_common_mode_and_ranks_by_information(self):
        # Independent latent values with variances 1 and 4, gap = new - old.
        cov = np.diag([1., 4.])
        self.assertAlmostEqual(g.information(cov, 1.)[0], -.5*np.log(1-16/25))
        np.testing.assert_equal(g.information(np.ones((4,4)), .1), [0., 0.])

    def test_no_distribution_change_means_zero_shift(self):
        x = np.array([[1., 0.], [0., 1.]])
        np.testing.assert_allclose(g.positive_shift(np.vstack((x, x)), [1,0,1,0]), 0, atol=1e-10)

    def test_binary_gain_and_virtual_updates_use_both_y_and_n(self):
        ver = head()
        old, new = batch([1,1,1]), batch([0,0,1])
        self.assertAlmostEqual(g.gain(ver, 0., old, new), 2/3)
        actual = g.rank(ver, 0., old, new)
        from cover.bidirectional_audit import counterfactual_gain
        for i, r in enumerate(new):
            expected = counterfactual_gain(ver, 0., old, new, r)["expected_gain_loss"]
            self.assertAlmostEqual(actual["cf"][i], expected)
        with self.assertRaises(ValueError):
            g.rank(ver, 0., old, new[1:])

    def test_cf_breaks_zero_gain_ties_by_risk(self):
        scores = dict(risk=np.array([.01,.7,.3]), cf=np.zeros(3))
        self.assertEqual(g.select("cf", scores, 10), 1)
        scores["cf"][0] = .001
        self.assertEqual(g.select("cf", scores, 10), 0)

class LiveAuditContract(unittest.TestCase):
    def test_each_live_decision_gets_one_fresh_answer_and_no_held_start(self):
        from experiments.visual_audit import run_gain_query_online as runner
        panels = runner.panels([101, 102])
        self.assertEqual(len(set(sum(panels.values(), []))), 48)
        with self.assertRaises(ValueError):
            runner.panels([panels[60][0]])
        old, new = batch([1,1,1]), batch([0,1,0])
        for method in ("static", *g.METHODS):
            seen = []
            def answer(i):
                seen.append(i)
                return 0
            ver = head()
            event = runner.audit(ver, 0., old, new, method, 18, answer)
            if method == "static":
                self.assertEqual(seen, [])
                self.assertEqual(len(ver.head.labels), 8)
            else:
                self.assertEqual(seen, [event["index"]])
                self.assertEqual(len(ver.head.labels), 9)
                self.assertEqual(ver.head.labels[-1], 0)
            self.assertEqual(event["after"], g.gain(ver, 0., old, new))

    def test_live_arms_cannot_silently_modify_history_or_prefix(self):
        from experiments.visual_audit import run_gain_query_online as runner
        base = [dict(ep=1, start=10, interventions=0, truth=1, score=1.0, reward=1)]
        runner.check_trace(base, base, [1], 3, 3)
        with self.assertRaises(ValueError):
            runner.check_trace(base, base, [0], 3, 3)
        with self.assertRaises(ValueError):
            runner.check_trace(base, [dict(base[0], score=.4)], [1], 3, 3)
        with self.assertRaises(ValueError):
            runner.check_trace(base, base, [1], 1, 3)

class AuditComparison(unittest.TestCase):
    def test_no_label_can_change_the_selection_or_leak_between_copies(self):
        from experiments.visual_audit import compare_gain_queries as c
        ver = head()
        old, new = batch([1,1,0,0]), batch([0,2,0,1])
        y = np.array([[0,0,1,1],[0,1,1,0]])
        x = c.evaluate(ver, 0., old, new, y, [0,1], [2,3], 112)
        flip = c.evaluate(ver, 0., old, new, 1-y, [0,1], [2,3], 112)
        self.assertEqual(x["picks"], flip["picks"])
        self.assertEqual(x["true"], -.5)
        self.assertEqual(x["before"], -.5)
        self.assertEqual(len(x["alternatives"]), 2)
        self.assertEqual(len(ver.head.labels), 8)
        for picked in x["picks"].values():
            self.assertIn(picked, (0,1))
        with self.assertRaises(ValueError):
            c.evaluate(ver, 0., old, new, y, [0,1], [1,3], 112)

    def test_single_query_replay_does_not_accumulate_labels(self):
        from experiments.visual_audit import compare_gain_queries as c
        old, new = batch([1,1,1,1]), batch([0,0,0,0])
        y = np.array([[0,0,0,0],[0,1,0,1]])
        ver = head()
        x = c.evaluate(ver, 0., old, new, y, [0,1], [2,3], 10)
        self.assertEqual(x["alternatives"][0]["miss"], 1)
        self.assertEqual(x["alternatives"][1]["miss"], 0)
        self.assertEqual(c.result(x, "uniform")["miss"], .5)
        self.assertEqual(c.result(x, "unchanged")["mae_pp"], 50.)
        self.assertEqual(len(ver.head.labels), 8)

    def test_false_claim_and_reversal_are_distinct(self):
        from experiments.visual_audit import compare_gain_queries as c
        self.assertEqual(c.metrics(.25,0.)["false"], 1)
        self.assertEqual(c.metrics(.25,0.)["opposite"], 0)
        self.assertEqual(c.metrics(.25,-.25)["opposite"], 1)
        self.assertEqual(c.metrics(0.,.25)["missed"], 1)
        self.assertEqual(c.metrics(0.,.25)["mae_pp"], 25.)

    def test_bootstrap_resamples_whole_training_runs(self):
        from experiments.visual_audit import compare_gain_queries as c
        rows = [dict(task="bin",seed=s,delta=d) for s in [1,2] for d in [2.,-2.]]
        self.assertEqual(c.paired_ci(rows, [row["delta"] for row in rows]), [0.,0.])

    def test_a_tie_from_rejecting_all_successes_is_not_a_correct_reversal(self):
        from experiments.visual_audit import compare_gain_queries as c
        y0, y1 = [1,1,0], [0,0,0]
        # A collapsed head can eliminate a false improvement without detecting a drop.
        stats = c.panel_counts([0,0,0], [0,0,0], y0, y1)
        self.assertEqual(stats["saturated_zero"], 1)
        self.assertEqual(stats["recovered_drop"], 0)
        self.assertEqual(stats["fn"], 2)
        stats = c.panel_counts([1,1,0], [0,0,0], y0, y1)
        self.assertEqual(stats["recovered_drop"], 1)
        self.assertEqual(stats["saturated_zero"], 0)
        self.assertEqual(c.panel_counts([0], [0], [0], [0])["saturated_zero"], 0)

    def test_cost_control_preserves_original_abstention(self):
        from experiments.visual_audit import compare_gain_queries as c
        old, new = batch([1,1,1,1]), batch([0,0,0,0])
        y = np.array([[0,0,0,0],[0,1,0,1]])
        x = c.evaluate(head(),0.,old,new,y,[0,1],[2,3],10)
        x.update(task="usb",seed=1,to_ep=50,fold=0)
        ref = dict(task="usb",seed=1,to_ep=50,rank_half=0,true_gain=x["true"],
                   gain_before=x["before"],cf_gain_gated={"selection":None})
        s = c.cost_control([x],[ref])
        self.assertEqual(s["cf"]["queries"],0)
        self.assertEqual(s["cf"]["mae_pp"],50.)
        ref["rank_half"]=1
        with self.assertRaises(ValueError):
            c.cost_control([x],[ref])

    def test_repeat_splits_list_all_starts_once_and_swap_without_leakage(self):
        from experiments.visual_audit import compare_gain_queries as c
        splits = c.splits(10)
        self.assertEqual(splits[0], (list(range(12)), list(range(12,24))))
        self.assertEqual(len({tuple(sorted(a)) for a, b in splits}),11)
        for a, b in splits:
            self.assertEqual(len(a),12)
            self.assertEqual(sorted(a+b), list(range(24)))
        self.assertEqual(splits, c.splits(10))

    def test_repeated_split_summary_is_per_split_not_pooled_as_extra_seeds(self):
        from experiments.visual_audit import compare_gain_queries as c
        samples = []
        for i, y in enumerate([0,1,1,1]):
            x = c.evaluate(head(), 0., batch([1,1]), batch([0,0]),
                           np.array([[0,0],[0,y]]), [0], [1], 97)
            samples.append(dict(split=i//2, task="place_in_bin", seed=i%2, **x))
        rep = c.repeat_summary(samples)
        self.assertEqual(rep["mean_per_split"]["unchanged"]["false"],0.5)
        self.assertEqual(rep["mean_per_split"]["cf"]["queries"],2)
