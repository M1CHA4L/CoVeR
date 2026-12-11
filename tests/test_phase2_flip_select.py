import sys
from pathlib import Path
import unittest

import numpy as np

RANK_DIR = Path(__file__).resolve().parents[1] / "experiments" / "ranking_ablation"
if str(RANK_DIR) not in sys.path:
    sys.path.insert(0, str(RANK_DIR))

from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from run_phase2_flip_select import select_phase2_flip_candidate, summarize_phase2_flip  # noqa: E402


class TestPhase2FlipSelect(unittest.TestCase):
    def _make_verifier(self) -> DualSpeedCoVeR:
        v = DualSpeedCoVeR(0.15, 0.1, seed=0)
        # Three positives around e0 and three negatives around e1 so LOO quantile is valid
        for eps in (0.0, 0.04, -0.04):
            vec = np.array([1.0, eps, 0.0, 0.0], dtype=np.float32)
            v.add_label(vec / np.linalg.norm(vec), 1)
        for eps in (0.0, 0.04, -0.04):
            vec = np.array([0.0, 1.0, eps, 0.0], dtype=np.float32)
            v.add_label(vec / np.linalg.norm(vec), 0)
        return v

    def _unit(self, vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float32)
        return arr / np.linalg.norm(arr)

    def test_fn_first_filters_wild_ood_and_ranks_boundary_band_by_novelty(self):
        v = self._make_verifier()
        nov_thr = v.effective_novelty_threshold()

        # Near-anchor feature slightly beyond nov_thr -> high mean/lcb, nov inside (nov_thr, 2*nov_thr]
        f_fn_low_nov = self._unit([0.97, 0.0, 0.24, 0.0])
        f_fn_hi_nov = self._unit([0.94, 0.0, 0.34, 0.0])
        # Wild negative far from positives -> highest novelty overall, negative mean
        f_wild_neg = self._unit([0.0, 0.6, 0.0, 0.8])

        p1 = v.head.predict(f_fn_low_nov)
        p2 = v.head.predict(f_fn_hi_nov)
        pw = v.head.predict(f_wild_neg)
        self.assertGreater(p2[2], p1[2])
        self.assertLessEqual(p2[2], 2.0 * nov_thr)
        self.assertGreater(p2[0] - v.lcb_beta * p2[1], 0.30)
        self.assertGreater(pw[2], 2.0 * nov_thr)
        self.assertLess(pw[0], 0.0)

        c_confirmed = {"id": 26, "feat": f_fn_hi_nov, "score": 0.9, "z_diff": 0.0, "raw_rew": 1, "issued": 0, "cur_replay_pos": 0, "q_term": 0.9, "confirmed": True}
        c_wild = {"id": 27, "feat": f_wild_neg, "score": 0.9, "z_diff": 0.0, "raw_rew": 1, "issued": 0, "cur_replay_pos": 0, "q_term": 0.9, "confirmed": False}
        c_fn_lo = {"id": 28, "feat": f_fn_low_nov, "score": 0.7, "z_diff": 0.0, "raw_rew": 1, "issued": 0, "cur_replay_pos": 0, "q_term": 0.4, "confirmed": False}
        c_fn_hi = {"id": 29, "feat": f_fn_hi_nov, "score": 0.7, "z_diff": 0.0, "raw_rew": 1, "issued": 0, "cur_replay_pos": 0, "q_term": 0.7, "confirmed": False}
        cands = [c_confirmed, c_wild, c_fn_lo, c_fn_hi]

        chosen, tier = select_phase2_flip_candidate(
            "fn_first", v, cands, q_conf=0.15, nov_thr=nov_thr, threshold=0.5, step_idx=0
        )
        self.assertEqual(tier, "susp_fn")
        self.assertEqual(chosen["id"], 29)

        # Even slot of flip_alt picks the same suspected FN
        chosen_alt, tier_alt = select_phase2_flip_candidate(
            "flip_alt", v, cands, q_conf=0.15, nov_thr=nov_thr, threshold=0.5, step_idx=2
        )
        self.assertEqual(tier_alt, "susp_fn")
        self.assertEqual(chosen_alt["id"], 29)

    def test_flip_alt_and_flip_critic_alternate_slots_and_q_refinement(self):
        v = self._make_verifier()
        nov_thr = v.effective_novelty_threshold()
        f_fn_q_low = self._unit([0.94, 0.0, 0.34, 0.0])  # higher novelty inside band
        f_fn_q_hi = self._unit([0.955, 0.0, 0.296, 0.0])  # lower novelty inside (nov_thr, 2*nov_thr], higher q_term
        f_fp = self._unit([0.995, 0.0, 0.09, 0.0])        # near positive -> cur_pos=1, raw_rew=0 -> susp_fp_strict

        c_fn_lo_q = {"id": 30, "feat": f_fn_q_low, "score": 0.7, "z_diff": 0.0, "raw_rew": 1, "issued": 0, "cur_replay_pos": 0, "q_term": 0.20, "confirmed": False}
        c_fn_hi_q = {"id": 31, "feat": f_fn_q_hi, "score": 0.7, "z_diff": 0.0, "raw_rew": 1, "issued": 0, "cur_replay_pos": 0, "q_term": 0.85, "confirmed": False}
        c_fp = {"id": 32, "feat": f_fp, "score": 0.4, "z_diff": 0.0, "raw_rew": 0, "issued": 1, "cur_replay_pos": 1, "q_term": 0.75, "confirmed": False}
        cands = [c_fn_lo_q, c_fn_hi_q, c_fp]

        # flip_critic on step_idx=0 prioritizes susp_fn_q (c_fn_hi_q) even though c_fn_lo_q has slightly higher novelty
        ch_fc0, t_fc0 = select_phase2_flip_candidate(
            "flip_critic", v, cands, q_conf=0.15, nov_thr=nov_thr, threshold=0.5, step_idx=0
        )
        self.assertEqual(t_fc0, "susp_fn_q")
        self.assertEqual(ch_fc0["id"], 31)

        # Odd slot (step_idx=1) prioritizes susp_fp_strict
        ch_alt1, t_alt1 = select_phase2_flip_candidate(
            "flip_alt", v, cands, q_conf=0.15, nov_thr=nov_thr, threshold=0.5, step_idx=1
        )
        self.assertEqual(t_alt1, "susp_fp_strict")
        self.assertEqual(ch_alt1["id"], 32)

        # Fallback when susp_fp pool is empty on odd slot
        ch_fb, t_fb = select_phase2_flip_candidate(
            "flip_critic", v, [c_fn_lo_q], q_conf=0.15, nov_thr=nov_thr, threshold=0.5, step_idx=3
        )
        self.assertEqual(t_fb, "susp_fn")
        self.assertEqual(ch_fb["id"], 30)

        with self.assertRaises(ValueError):
            select_phase2_flip_candidate(
                "flip_critic", v, [{**c_fp, "confirmed": True}], q_conf=0.15, nov_thr=nov_thr, threshold=0.5, step_idx=0
            )

    def test_summarize_phase2_flip_adds_restored_tp(self):
        runs = {}
        for s in (19, 23):
            runs[str(s)] = {
                "b2_4_pos_first": {
                    "n_p1": 2,
                    "n_p2": 4,
                    "p2_mode": "pos_first",
                    "p2_restored_tp": 0,
                    "eval_curve": [{"episode": 25, "rec_episode": 0, "eval_rate": 0.1}],
                },
                "b2_4_flip_alt": {
                    "n_p1": 2,
                    "n_p2": 4,
                    "p2_mode": "flip_alt",
                    "p2_restored_tp": 2,
                    "eval_curve": [{"episode": 25, "rec_episode": 0, "eval_rate": 0.4}],
                },
            }
        agg = summarize_phase2_flip(runs, [19, 23], arms=["b2_4_pos_first", "b2_4_flip_alt"])
        self.assertAlmostEqual(agg["b2_4_flip_alt"]["p2_restored_tp_mean"], 2.0)
        self.assertAlmostEqual(agg["b2_4_pos_first"]["p2_restored_tp_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
