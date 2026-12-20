"""Sanity checks for the six paired SAC conditions."""
import unittest

from experiments.visual_audit import summarize_reward_sources as summary


class SummaryTest(unittest.TestCase):
    def test_pairing_checks_intervention_schedule_not_outcomes(self):
        row = dict(ep=1, start=4, interventions=2, raw=1, truth=0, score=-0.4)
        other = dict(row, score=-0.5, truth=1)
        summary.check_trajectories([row], [other], shared_prefix=0)
        with self.assertRaises(ValueError):
            summary.check_trajectories([row], [other], shared_prefix=1)
        for field in ("ep","start","interventions"):
            with self.assertRaises(ValueError):
                summary.check_trajectories([row], [dict(row, **{field:7})], shared_prefix=0)

    def test_pooled_confusion_is_computed_from_counts(self):
        items = [dict(tp=3,fn=1,tn=1,fp=0),dict(tp=1,fn=0,tn=1,fp=2)]
        self.assertEqual(summary.pool_metrics(items),dict(tp=4,fn=1,tn=2,fp=2,fpr=0.5,recall=0.8))
        self.assertIsNone(summary.pool_metrics([dict(tp=0,fn=0,tn=1,fp=2)])["recall"])
