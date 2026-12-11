import sys
from pathlib import Path
import unittest

import numpy as np

RANK_DIR = Path(__file__).resolve().parents[1] / "experiments" / "ranking_ablation"
if str(RANK_DIR) not in sys.path:
    sys.path.insert(0, str(RANK_DIR))

from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from run_phase2_budget_split import select_phase2_candidate, summarize_phase2_split  # noqa: E402


class TestPhase2BudgetSplit(unittest.TestCase):
    def _make_verifier(self) -> DualSpeedCoVeR:
        v = DualSpeedCoVeR(0.15, 0.1, seed=0)
        v.add_label(np.array([1.0, 0.0, 0.0, 0.0]), 1)
        v.add_label(np.array([0.0, 1.0, 0.0, 0.0]), 0)
        return v

    def test_select_phase2_candidate_modes_and_fallbacks(self):
        v = self._make_verifier()
        c_confirmed = {
            "id": 26,
            "feat": np.array([0.0, 0.0, 0.0, 1.0]),
            "score": 0.9,
            "z_diff": 0.0,
            "raw_rew": 1,
            "issued": 1,
            "confirmed": True,
        }
        c_raw_only_novel = {
            "id": 27,
            "feat": np.array([0.0, 0.0, 1.0, 0.0]),
            "score": 0.8,
            "z_diff": 0.0,
            "raw_rew": 1,
            "issued": 0,
            "confirmed": False,
        }
        c_issued_pos = {
            "id": 28,
            "feat": np.array([0.95, 0.31, 0.0, 0.0]),
            "score": 0.6,
            "z_diff": 0.0,
            "raw_rew": 0,
            "issued": 1,
            "confirmed": False,
        }
        c_neither = {
            "id": 29,
            "feat": np.array([0.0, 0.0, 0.5, 0.86]),
            "score": 0.1,
            "z_diff": 0.0,
            "raw_rew": 0,
            "issued": 0,
            "confirmed": False,
        }

        chosen_nov = select_phase2_candidate(
            "nov", v, [c_confirmed, c_raw_only_novel, c_issued_pos, c_neither], threshold=0.5
        )
        self.assertEqual(chosen_nov["id"], 27)

        chosen_pos = select_phase2_candidate(
            "pos_first", v, [c_confirmed, c_raw_only_novel, c_issued_pos, c_neither], threshold=0.5
        )
        self.assertEqual(chosen_pos["id"], 28)

        # Fallback when no issued==1 exists: pos_first uses raw_rew==1 before c_neither
        c_issued_pos["confirmed"] = True
        chosen_pos_fb1 = select_phase2_candidate(
            "pos_first", v, [c_confirmed, c_raw_only_novel, c_issued_pos, c_neither], threshold=0.5
        )
        self.assertEqual(chosen_pos_fb1["id"], 27)

        # Fallback when neither raw_rew==1 nor issued==1 exists: picks remaining unconfirmed
        c_raw_only_novel["confirmed"] = True
        chosen_pos_fb2 = select_phase2_candidate(
            "pos_first", v, [c_confirmed, c_raw_only_novel, c_issued_pos, c_neither], threshold=0.5
        )
        self.assertEqual(chosen_pos_fb2["id"], 29)

        c_neither["confirmed"] = True
        with self.assertRaises(ValueError):
            select_phase2_candidate("nov", v, [c_confirmed, c_raw_only_novel, c_issued_pos, c_neither], threshold=0.5)

    def test_summarize_phase2_split_aggregation(self):
        arms = ("b2_0", "b6_0", "b2_4_nov", "b2_4_pos_first")
        runs = {}
        for idx, s in enumerate((19, 23)):
            runs[str(s)] = {}
            for a_i, arm in enumerate(arms):
                runs[str(s)][arm] = {
                    "n_p1": 6 if arm == "b6_0" else 2,
                    "n_p2": 4 if "b2_4" in arm else 0,
                    "p2_mode": "none" if "_" not in arm[2:] else arm[5:],
                    "head_activated": 1,
                    "hist_fp_elim_rate": 1.0,
                    "hist_tp_retention_rate": 0.2 + 0.1 * a_i,
                    "init_probe_acc": 0.9,
                    "final_probe_acc": 0.92,
                    "extra4_fp_hits": 0 if arm == "b2_0" else 2 + idx,
                    "extra4_tp_hits": 0 if arm == "b2_0" else 2 - idx,
                    "extra4_head_error_hits": 0 if arm == "b2_0" else 1 + a_i,
                    "extra4_head_fp_caught": 0 if arm == "b2_0" else 1,
                    "extra4_head_fn_caught": 0 if arm == "b2_0" else a_i,
                    "extra4_already_correct": 0 if arm == "b2_0" else 3 - a_i,
                    "extra4_mean_novelty": None if arm == "b2_0" else 0.25,
                    "new_issued_fp": float(a_i),
                    "new_tp_recall": 0.5 + 0.05 * a_i,
                    "final_replay_fp": float(a_i),
                    "final_replay_tp_recall": 0.5,
                    "last3_eval_rate": 0.6 + 0.05 * a_i,
                    "last5_eval_rate": 0.55 + 0.05 * a_i,
                    "solved_stable_7of9": float(a_i >= 2),
                    "solved_stable_8of9": float(a_i >= 3),
                    "post_first7_mean_eval_rate": 0.65,
                    "eval_curve": [
                        {"episode": 25, "rec_episode": 0, "eval_rate": 0.1},
                        {"episode": 70, "rec_episode": 45, "eval_rate": 0.6 + 0.05 * idx},
                    ],
                }
        agg = summarize_phase2_split(runs, [19, 23])
        self.assertEqual(set(agg.keys()), set(arms))
        self.assertEqual(agg["b6_0"]["runs"], 2)
        self.assertIsNone(agg["b2_0"]["extra4_mean_novelty_mean"])
        self.assertAlmostEqual(agg["b2_4_nov"]["extra4_fp_hits_mean"], 2.5)
        self.assertAlmostEqual(agg["b2_4_pos_first"]["eval_curve"][-1]["eval_rate_mean"], 0.625)


if __name__ == "__main__":
    unittest.main()
