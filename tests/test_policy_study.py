import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SRC_COVER = Path(__file__).resolve().parents[1] / "src" / "cover"
MODULE = SRC_COVER / "policy_study.py"
SOURCE = SRC_COVER


def make_fixture(path, held_out_flip=False):
    # The shallow action scores highest. All actions have distinct unit features.
    features = np.broadcast_to(np.eye(3), (9, 3, 3)).copy()
    outcomes = np.tile(["full", "shallow", "other"], (9, 1))
    if held_out_flip:
        outcomes[6:] = ["other", "full", "shallow"]
    np.savez(path, features=features, scores=np.tile([0.7, 1.0, 0.1], (9, 1)),
             outcomes=outcomes, depth_mm=np.tile([9, 4, 0], (9, 1)),
             splits=["cal"] * 2 + ["train"] * 4 + ["eval"] * 3,
             action_parameters=[[0, 9], [0, 4], [2, 9]],
             anchor_actions=[0, 0] + [-1] * 7)


def run(path, out):
    subprocess.run([sys.executable, str(MODULE), str(path), str(out),
                    "--cover-source", str(SOURCE), "--seeds", "3", "--episodes", "45",
                    "--query-budget", "8", "--eval-every", "10", "--adaptive-cover"],
                   check=True, capture_output=True, text=True)


def read_rows(folder, name):
    with (folder / name).open(newline="") as file:
        return list(csv.DictReader(file))


class PolicyStudyTest(unittest.TestCase):
    def test_budget_replay_initial_policy_and_no_eval_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root / "fixture.npz")
            run(root / "fixture.npz", root / "first")
            make_fixture(root / "alternate.npz", held_out_flip=True)
            run(root / "alternate.npz", root / "alternate")
            rows = read_rows(root / "first", "train.csv")
            self.assertEqual(rows, read_rows(root / "alternate", "train.csv"))
            calibration = json.loads((root / "first/config.json").read_text())["calibration"]
            self.assertLess(calibration["threshold"], 0.7)
            self.assertEqual(calibration["positive_examples"], 2)
            self.assertEqual(calibration["radius"], 0)
            seed = rows[0]["seed"]
            seed_rows = [r for r in rows if r["seed"] == seed]
            group = lambda arm: [r for r in seed_rows if r["arm"] == arm]
            schedule = [r["episode"] for r in group("current_only") if r["query_kind"]]
            self.assertEqual(len(schedule), 8)
            self.assertGreater(min(map(int, schedule)), 12)
            for arm in ("random_history", "cover_targeted"):
                records = group(arm)
                self.assertEqual([r["episode"] for r in records if r["query_kind"]], schedule)
                self.assertTrue(any(r["query_kind"] == "history" for r in records))
                self.assertEqual(int(records[-1]["replay_fp_count"]), 0)
                self.assertEqual(int(records[-1]["online_queries"]), 8)
                self.assertEqual(int(records[-1]["replay_positive_count"]),
                                 sum(int(r["issued_reward"]) - int(r["revoked"]) +
                                     int(r["restored"]) for r in records))
            eval_rows = read_rows(root / "first", "eval.csv")
            for row in eval_rows:
                if row["episode"] == "0":
                    self.assertAlmostEqual(float(row["expected_full"]), 1 / 3)
                    self.assertAlmostEqual(float(row["expected_shallow"]), 1 / 3)
                    np.testing.assert_allclose(json.loads(row["action_probabilities"]), [1 / 3] * 3)
            self.assertTrue(all(float(r["expected_full"]) > 1 / 3 for r in eval_rows
                                if r["arm"] == "oracle" and r["episode"] == "45"))
            self.assertNotEqual(eval_rows, read_rows(root / "alternate", "eval.csv"))
            paired = read_rows(root / "first", "paired.csv")
            self.assertTrue(any(r["metric"] == "expected_full" and r["seeds"] == "3"
                                for r in paired))


if __name__ == "__main__":
    unittest.main()
