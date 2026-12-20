"""Data integrity checks for paired, mutable training forks."""
import unittest
from experiments.visual_audit import summarize_ungated_audit as s


class SummaryTest(unittest.TestCase):
    def test_paired_rollouts_may_diverge_after_but_not_before_first_audit(self):
        base = [dict(ep=i, start=10+i, interventions=0, truth=1, reward=1, score=0.) for i in range(1,101)]
        alternative = [dict(r) for r in base]
        alternative[60]["reward"] = 0
        s.check_schedules(base, alternative)
        alternative[65]["start"] = 1
        with self.assertRaises(ValueError):
            s.check_schedules(base, alternative)
        alternative[65] = dict(base[65])
        alternative[59]["truth"] = 0
        with self.assertRaises(ValueError):
            s.check_schedules(base, alternative)

    def test_no_overlaps_in_held_labels_or_repeat_queries(self):
        starts = {"60":[9,10],"70":[11,12]}
        s.check_panels(starts,[1,2,3])
        with self.assertRaises(ValueError):
            s.check_panels(starts,[1,10])
        starts["70"] = [9,11]
        with self.assertRaises(ValueError):
            s.check_panels(starts,[1,2])

    def test_equal_rates_do_not_count_as_opposite_directions(self):
        row = s.tracking([dict(true_gap=-.5, eval_before=.2, eval_after=.0),
                          dict(true_gap=0., eval_before=.2, eval_after=.1)])
        self.assertEqual(row["before_false"],2)
        self.assertEqual(row["before_opposite"],1)
        self.assertEqual(row["after_false"],1)
        self.assertEqual(row["after_opposite"],0)
        self.assertAlmostEqual(row["after_mae_pp"],30.)

    def test_mixed_exploration_is_a_mixture_of_single_query_outcomes(self):
        self.assertAlmostEqual(s.mixed(dict(queries=10, false=4, mae_pp=8.),
                                       dict(queries=10, false=6, mae_pp=10.))["false"],4.2)

    def test_warning_score_looks_only_at_claims_and_uses_independent_truth(self):
        def row(seed, gain, actual, cf):
            return dict(seed=seed, task="a", rank_before=gain, true=actual,
                        before=-1, cf_max=cf, alternatives=[dict(shift=.5, risk=.2)])
        # The held panel prediction is irrelevant. A tie in true success is
        # unconfirmed progress, but does not count as a strict regression.
        rows = [row(1,.5,-.5,.5), row(2,.25,.0,.25), row(3,.25,.25,.25),
                row(4,-.5,.0,0.), row(5,.0,.5,0.)]
        stats = s.warning_scores(rows, "test")
        by_key = {(r["criterion"], r["signal"]):r for r in stats}
        est = by_key["nonpositive","cf"]
        self.assertEqual((est["claims"],est["warnings"]), (3,2))
        self.assertAlmostEqual(est["auc"], .75)
        self.assertAlmostEqual(by_key["nonpositive","risk"]["auc"], .5)
        self.assertAlmostEqual(by_key["nonpositive","cf_fraction"]["auc"], .5)
        self.assertAlmostEqual(by_key["strict_drop","cf"]["auc"], 1.)
        self.assertEqual(by_key["strict_drop","cf"]["claims"], 2)
        self.assertEqual(s.warning_scores(rows[:2],"empty"), [])

    def test_paired_auc_resamples_runs_within_task_and_handles_ties(self):
        rows = [dict(task=task, seed=j, true=y)
                for task in ("a","b") for j in (0,1) for y in (-.1,.2)]
        auc, lo, hi = s.clustered_auc(rows, [1.,0.,.5,.5]*2)
        self.assertAlmostEqual(auc, .875)
        self.assertAlmostEqual(lo, .5)
        self.assertAlmostEqual(hi, 1.)
