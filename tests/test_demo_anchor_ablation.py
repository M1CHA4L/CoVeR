"""Regression checks for the no-extra-calibration paired comparison."""
import copy
import unittest

import numpy as np

from experiments.visual_audit import compare_demo_anchors as comp


class ComparisonTest(unittest.TestCase):
    def pair(self):
        cfg = dict(strategy=comp.ARM, include_intervened=False, relabel_mode="directional")
        p = dict(task="test", seed=251, source_sha256="abc", demo_count=3,
                 anchor_count=2, arms=[comp.ARM], arm_settings={comp.ARM: cfg},
                 prefix_relabel_settings={comp.ARM: "relabel"},
                 cutoff_source="task_calibration", cutoff=0.2, calibration_sha256="hash",
                 risk_threshold=0.35, episodes=2)
        arm = dict(settings=cfg, prefix_relabel_mode="relabel",
                   log=[dict(start=12, score=0.25), dict(start=13, score=0.6)])
        a = dict(task="test", seed=251, protocol=p, demo_ids=[1, 2, 3],
                 prefix_audit_episodes=[1], arms={comp.ARM: arm})
        b = copy.deepcopy(a)
        b["protocol"].update(cutoff_source="demo_anchors", cutoff=None, calibration_sha256="demo_anchors")
        return a, b

    def test_allow_policy_divergence_after_first_reward(self):
        a, b = self.pair()
        b["arms"][comp.ARM]["log"][1]["score"] = -0.1
        a["protocol"]["arms"].append("other_control")
        comp.check_pair(a, b)

    def test_reject_unpaired_runs_and_extra_demo_collection(self):
        for field, value in (("seed", 257), ("source_sha256", "abc2"), ("risk_threshold", .2),
                             ("cutoff", 0.1), ("calibration_sha256", "hash")):
            a, b = self.pair()
            b["protocol"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                comp.check_pair(a, b)
        a, b = self.pair()
        a["protocol"]["anchor_count"] = b["protocol"]["anchor_count"] = 4
        with self.assertRaises(ValueError):
            comp.check_pair(a, b)

    def test_reject_demo_or_reset_mismatch(self):
        a, b = self.pair()
        b["demo_ids"].reverse()
        with self.assertRaises(ValueError):
            comp.check_pair(a, b)
        a, b = self.pair()
        b["arms"][comp.ARM]["log"][1]["start"] = 99
        with self.assertRaises(ValueError):
            comp.check_pair(a, b)

    def test_float32_threshold_recomputed_in_double_precision(self):
        scores = np.array([-16.25, -17.25, -16.625, -17.375, -15.625], dtype=np.float32)
        comp.check_threshold(scores, -17.325)
        for bad in [-17.4, float("nan")]:
            with self.assertRaises(ValueError):
                comp.check_threshold(scores, bad)

    def test_sign_flip_exact_and_symmetric(self):
        self.assertEqual(comp.sign_flip([0, 0, 0]), 1.0)
        self.assertEqual(comp.sign_flip([1] * 5), 2 / 32)
        self.assertEqual(comp.sign_flip([1, -1, 1]), comp.sign_flip([-1, 1, -1]))

    def test_effect_is_demo_minus_calibrated_and_groups_by_training_seed(self):
        def run(success):
            counts = dict(probe_tp=1, probe_fp=1, probe_fn=1, probe_tn=3)
            for k in ("held", "probe", "last5", "autonomous"):
                counts[k] = success
                counts[k + "_n"] = 10
            return counts
        rows = [dict(seed=s, task_calibration=run(5), demo_anchors=run(value))
                for s, value in [(1, 7), (1, 5), (2, 4), (2, 4)]]
        stats = comp.aggregate(rows)
        self.assertEqual(stats["paired_delta"]["held"]["seed_means_pp"], {1: 10, 2: -10})
        self.assertEqual(stats["paired_delta"]["held"]["p_by_seed"], 1)
        self.assertEqual(stats["demo_anchors"]["probe_fpr_pct"], 25)

    def test_mismatched_eval_and_audit_counts_are_rejected(self):
        a, _ = self.pair()
        r = a["arms"][comp.ARM]
        a["protocol"].update(final_seeds=[7], probe_seeds=[8], online_budget=1,
                             prefix_k=1, eval_seeds=[9])
        r.update(held={"2": {"terminal": 1, "n": 1}},
                 probe_final_success={"terminal": 1, "n": 1},
                 curve=[{"terminal": 1, "n": 1}] * 5,
                 eval_last5_sum=5, eval_last5_n=5, online_queries=1, query_events=[{}],
                 prefix_queries=1, total_queries=1)
        for step in r["log"]:
            step.update(replay_final=1, truth=1)
        r.update(final_replay_all_metrics=dict(fp=0, fn=0), autonomous_train_succ=1,
                 autonomous_train_n=2, probe_all_ver_metrics=dict(tp=1, fp=0, tn=3, fn=0))
        a.update(cutoff=.2, prefix_before_metrics=dict(fp=0, fn=0))
        with self.assertRaises(ValueError):
            comp.metrics(a)
        r["total_queries"] = 2
        self.assertEqual(comp.metrics(a)["queries"], 2)
