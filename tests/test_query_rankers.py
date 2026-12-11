import unittest

import numpy as np

from cover.online_head_verify import DualSpeedCoVeR
from cover.query_rankers import RANKERS, rank_candidate_score, select_next_candidate


def _unit(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


class QueryRankersTest(unittest.TestCase):
    def test_visual_novelty_raw_ppl_and_ood_ppl_ranking_behavior(self):
        ver = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, novelty_threshold=0.12, min_neg=2, seed=0)
        ver.add_label(_unit([1.0, 0.0, 0.0, 0.0]), 1)

        c_id_uncertain = {
            "id": 1,
            "feat": _unit([0.99, 0.14, 0.0, 0.0]),
            "score": -0.2,
            "z_diff": 0.5,
            "truth": 1,
            "raw_rew": 1,
        }
        c_ood_overconf = {
            "id": 2,
            "feat": _unit([0.0, 0.0, 1.0, 0.0]),
            "score": -0.1,
            "z_diff": 1.2,
            "truth": 0,
            "raw_rew": 1,
        }
        c_tiny_margin_a = {
            "id": 3,
            "feat": _unit([0.995, 0.0, 0.1, 0.0]),
            "score": -0.3,
            "z_diff": 1e-3,
            "truth": 0,
            "raw_rew": 1,
        }
        c_tiny_margin_b = {
            "id": 4,
            "feat": _unit([0.995, 0.0, 0.0, 0.1]),
            "score": -0.3,
            "z_diff": 2e-3,
            "truth": 0,
            "raw_rew": 1,
        }

        # visual_novelty picks highest novelty (id=2)
        picked_nov = select_next_candidate("visual_novelty", ver, [c_id_uncertain, c_ood_overconf], threshold=-1.0)
        self.assertEqual(picked_nov["id"], 2)

        # raw_vlm_ppl avoids saturation near 2.0 and distinguishes 1e-3 vs 2e-3 cleanly
        picked_raw = select_next_candidate("raw_vlm_ppl", ver, [c_tiny_margin_b, c_tiny_margin_a], threshold=-1.0)
        self.assertEqual(picked_raw["id"], 3)

        # ood_ppl prioritizes OOD overconfident candidate (high nov, z_diff=1.2) over in-dist uncertain (low nov, z_diff=0.5)
        s_id = rank_candidate_score("ood_ppl", ver, c_id_uncertain["feat"], c_id_uncertain["score"], -1.0, c_id_uncertain["z_diff"], ood_lambda=4.0)
        s_ood = rank_candidate_score("ood_ppl", ver, c_ood_overconf["feat"], c_ood_overconf["score"], -1.0, c_ood_overconf["z_diff"], ood_lambda=4.0)
        self.assertGreater(s_ood, s_id)
        picked_ood = select_next_candidate("ood_ppl", ver, [c_id_uncertain, c_ood_overconf], threshold=-1.0, ood_lambda=4.0)
        self.assertEqual(picked_ood["id"], 2)

    def test_sequential_selection_returns_distinct_items_for_all_rankers(self):
        base_feats = [
            _unit([0.95, 0.31, 0.0, 0.0]),
            _unit([0.60, 0.80, 0.0, 0.0]),
            _unit([0.10, 0.00, 0.99, 0.0]),
            _unit([0.00, 0.20, 0.00, 0.98]),
        ]
        for ranker in RANKERS:
            ver = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, novelty_threshold=0.12, min_neg=2, seed=1)
            ver.add_label(_unit([1.0, 0.0, 0.0, 0.0]), 1)
            pool = [
                {
                    "id": i,
                    "feat": f,
                    "score": -0.2,
                    "z_diff": 0.4 + 0.5 * i,
                    "truth": int(i == 0),
                    "raw_rew": 1,
                }
                for i, f in enumerate(base_feats)
            ]
            rng = np.random.default_rng(7)
            chosen_ids = []
            for _ in range(3):
                item = select_next_candidate(ranker, ver, pool, threshold=-1.0, ood_lambda=4.0, rng=rng)
                pool.remove(item)
                chosen_ids.append(item["id"])
                ver.add_label(item["feat"], item["truth"], hard=(item["raw_rew"] != item["truth"]))
            self.assertEqual(len(chosen_ids), 3)
            self.assertEqual(len(set(chosen_ids)), 3)


if __name__ == "__main__":
    unittest.main()
