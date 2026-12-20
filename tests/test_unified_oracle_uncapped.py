import sys
from pathlib import Path
import unittest

PPL_DIR = Path(__file__).resolve().parents[1] / "experiments" / "benchmarks" / "ppl_ablation"
if str(PPL_DIR) not in sys.path:
    sys.path.insert(0, str(PPL_DIR))

from run_unified_oracle_uncapped import (  # noqa: E402
    aggregate_uncapped_summary,
    build_uncapped_gate,
    compute_query_decay,
    make_uncapped_spec,
)


class UnifiedOracleUncappedTest(unittest.TestCase):
    def test_compute_query_decay_empty_frontloaded_and_uniform(self):
        empty = compute_query_decay([], 65, n_bins=5)
        self.assertEqual(empty["q_rate_t1"], 0.0)
        self.assertEqual(empty["q_rate_t2"], 0.0)
        self.assertEqual(empty["q_rate_t3"], 0.0)
        self.assertEqual(empty["query_rate_bins"], [0.0] * 5)

        for n_eps in (65, 75, 85, 100):
            all_eps = list(range(1, n_eps + 1))
            unif = compute_query_decay(all_eps, n_eps, n_bins=5)
            self.assertAlmostEqual(unif["q_rate_t1"], 1.0)
            self.assertAlmostEqual(unif["q_rate_t2"], 1.0)
            self.assertAlmostEqual(unif["q_rate_t3"], 1.0)
            self.assertEqual(unif["query_rate_bins"], [1.0] * 5)

        front = compute_query_decay([1, 2, 3, 4, 5, 10, 45, 80], 100, n_bins=5)
        self.assertGreater(front["q_rate_t1"], front["q_rate_t2"])
        self.assertEqual(front["q_rate_t2"], front["q_rate_t3"])
        self.assertEqual(len(front["query_rate_bins"]), 5)
        # Every bin has 20 episodes when n_eps=100 -> sum(rates) * 20 == 8
        self.assertAlmostEqual(sum(front["query_rate_bins"]) * 20.0, 8.0)

    def test_make_uncapped_spec_and_fixed_theta_gates(self):
        sp_free = make_uncapped_spec("cover_v3_free")
        self.assertEqual(sp_free["kind"], "cover_v3_free")
        self.assertIsNone(build_uncapped_gate("cover_v3_free"))

        g_nf = build_uncapped_gate("ood_ppl_nofuse_th045")
        g_25 = build_uncapped_gate("ood_ppl_fused_th025")
        g_45 = build_uncapped_gate("ood_ppl_fused_th045")
        self.assertFalse(g_nf.dynamic_tau)
        self.assertFalse(g_nf.fuse_head)
        self.assertAlmostEqual(g_nf.theta, 0.45)

        self.assertFalse(g_25.dynamic_tau)
        self.assertTrue(g_25.fuse_head)
        self.assertAlmostEqual(g_25.theta, 0.25)

        self.assertFalse(g_45.dynamic_tau)
        self.assertTrue(g_45.fuse_head)
        self.assertAlmostEqual(g_45.theta, 0.45)
        self.assertLess(g_45.tau, g_25.tau)

        with self.assertRaises(ValueError):
            make_uncapped_spec("nonexistent_arm")

    def test_aggregate_uncapped_summary_shapes(self):
        arms = ("oracle", "raw_vlm", "ood_ppl_fused_th025")
        records = {"usb_insertion": {}, "pick_cube": {}}
        for t_idx, task in enumerate(records):
            for s_idx, seed in enumerate((19, 23)):
                records[task][str(seed)] = {}
                for a_i, arm in enumerate(arms):
                    records[task][str(seed)][arm] = {
                        "final_eval_rate": 0.5 + 0.1 * a_i,
                        "judge_acc": 0.8 + 0.05 * a_i,
                        "auto_judge_acc": None if arm == "oracle" else 0.75,
                        "issued_fp": float(a_i),
                        "final_replay_fp": float(a_i),
                        "tp_recall": 0.9,
                        "fn": 1.0,
                        "revoked_total": 0.0,
                        "queries": 0 if arm in ("oracle", "raw_vlm") else 15 + s_idx,
                        "live_queries": 0 if arm in ("oracle", "raw_vlm") else 12 + s_idx,
                        "hist_queries": 0 if arm in ("oracle", "raw_vlm") else 3,
                        "query_rate": 0.0 if arm in ("oracle", "raw_vlm") else 0.2 + 0.05 * t_idx,
                        "live_query_rate": 0.0 if arm in ("oracle", "raw_vlm") else 0.16,
                        "hist_query_rate": 0.0 if arm in ("oracle", "raw_vlm") else 0.04,
                        "human_label_rate": 1.0 if arm == "oracle" else (0.0 if arm == "raw_vlm" else 0.2 + 0.05 * t_idx),
                        "query_ep_mean": None if arm in ("oracle", "raw_vlm") else 22.0,
                        "query_ep_p90": None if arm in ("oracle", "raw_vlm") else 45.0,
                        "last_query_ep": None if arm in ("oracle", "raw_vlm") else 55.0,
                        "q_rate_t1": 0.4,
                        "q_rate_t2": 0.2,
                        "q_rate_t3": 0.1,
                        "live_q_rate_t1": 0.35,
                        "live_q_rate_t2": 0.15,
                        "live_q_rate_t3": 0.05,
                        "query_rate_bins": [0.5, 0.3, 0.2, 0.1, 0.05],
                        "live_query_rate_bins": [0.4, 0.25, 0.15, 0.05, 0.0],
                        "train_full": 10.0,
                    }

        agg = aggregate_uncapped_summary(["usb_insertion", "pick_cube"], [19, 23], records, arms=arms)
        ov = agg["overall_across_tasks"]
        self.assertEqual(ov["oracle"]["runs"], 4)
        self.assertAlmostEqual(ov["oracle"]["human_label_rate_mean"], 1.0)
        self.assertAlmostEqual(ov["raw_vlm"]["human_label_rate_mean"], 0.0)
        self.assertAlmostEqual(ov["ood_ppl_fused_th025"]["human_label_rate_mean"], 0.225)
        self.assertAlmostEqual(ov["ood_ppl_fused_th025"]["q_rate_t1_mean"], 0.4)
        self.assertEqual(len(ov["ood_ppl_fused_th025"]["query_rate_bins_mean"]), 5)


if __name__ == "__main__":
    unittest.main()
