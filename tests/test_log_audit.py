import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from cover.log_audit import (
    audit_operator_logs,
    load_records,
    load_unified_table,
    normalize_outcome,
    parse_timestamp,
)


class TestLogAudit(unittest.TestCase):
    def test_normalize_and_timestamps(self):
        self.assertEqual(normalize_outcome("PASS"), "success")
        self.assertEqual(normalize_outcome(True), "success")
        self.assertEqual(normalize_outcome(1), "success")
        self.assertEqual(normalize_outcome("failed"), "failure")
        self.assertEqual(normalize_outcome(False), "failure")
        self.assertEqual(normalize_outcome(0), "failure")
        self.assertEqual(normalize_outcome("uncertain"), "ambiguous")
        self.assertEqual(normalize_outcome(""), "ambiguous")
        with self.assertRaises(ValueError):
            normalize_outcome("mystery_status")
        self.assertEqual(normalize_outcome("mystery_status", allow_unrecognized=True), "ambiguous")

        t1 = parse_timestamp("2026-12-01T10:00:00Z")
        t2 = parse_timestamp("2026-12-01T10:00:15")
        self.assertAlmostEqual(t2 - t1, 15.0)
        self.assertAlmostEqual(parse_timestamp("1700000000.5"), 1700000000.5)
        self.assertIsNone(parse_timestamp("na"))

    def test_audit_coverage_delays_and_omissions(self):
        episodes = [
            # Ep 1: VLM FP (vlm=1, gt=0) -> caught as failure at delay ep=2, sec=12s (+ duplicate at ep=4)
            {"episode_id": "e1", "episode_index": 1, "ended_at": "2026-12-01T00:00:00Z", "vlm_reward": 1, "ground_truth": 0},
            # Ep 2: VLM FP (vlm=1, gt=0) -> missed (no event at all)
            {"episode_id": "e2", "episode_index": 2, "ended_at": "2026-12-01T00:01:00Z", "vlm_reward": 1, "ground_truth": 0},
            # Ep 3: VLM FP (vlm=1, gt=0) -> wrongly marked success! Also negative delay event tested
            {"episode_id": "e3", "episode_index": 3, "ended_at": "2026-12-01T00:02:00Z", "vlm_reward": 1, "ground_truth": 0},
            # Ep 4: True positive (vlm=1, gt=1) -> zero delay success
            {"episode_id": "e4", "episode_index": 4, "ended_at": "2026-12-01T00:03:00Z", "vlm_reward": 1, "ground_truth": 1},
            # Ep 5: VLM FN (vlm=0, gt=1) -> detected as success late (delay ep=10, beyond horizon=3)
            {"episode_id": "e5", "episode_index": 5, "ended_at": "2026-12-01T00:04:00Z", "vlm_reward": 0, "ground_truth": 1},
            # Ep 6: Ambiguous-only + unrecognized string
            {"episode_id": "e6", "episode_index": 6, "ended_at": "2026-12-01T00:05:00Z", "vlm_reward": 0, "ground_truth": 0},
            # Ep 7: Conflicting outcomes
            {"episode_id": "e7", "episode_index": 7, "ended_at": "2026-12-01T00:06:00Z", "vlm_reward": 0, "ground_truth": 0},
        ]
        events = [
            # Ep 1 duplicate consistent events (earliest non-negative is ep 3, sec +12)
            {"episode_id": "e1", "outcome": "fail", "event_type": "reset", "observed_episode_index": 5, "observed_at": "2026-12-01T00:00:30Z"},
            {"episode_id": "e1", "outcome": "failure", "event_type": "button", "observed_episode_index": 3, "observed_at": "2026-12-01T00:00:12Z"},
            # Ep 3: negative-delay anomaly plus valid delay=0 wrongly marked success
            {"episode_id": "e3", "outcome": "success", "event_type": "button", "observed_episode_index": 2, "observed_at": "2026-12-01T00:01:50Z"},
            {"episode_id": "e3", "outcome": "success", "event_type": "button", "observed_episode_index": 3, "observed_at": "2026-12-01T00:02:00Z"},
            # Ep 4: immediate success
            {"episode_id": "e4", "outcome": "ok", "event_type": "button", "observed_episode_index": 4, "observed_at": "2026-12-01T00:03:00Z"},
            # Ep 5: delayed batch correction
            {"episode_id": "e5", "outcome": "pass", "event_type": "batch_audit", "observed_episode_index": 15, "observed_at": "2026-12-01T00:06:00Z"},
            # Ep 6: ambiguous + unrecognized
            {"episode_id": "e6", "outcome": "uncertain", "event_type": "note", "observed_episode_index": 6, "observed_at": "2026-12-01T00:05:05Z"},
            {"episode_id": "e6", "outcome": "weird_token", "event_type": "note", "observed_episode_index": 6, "observed_at": "2026-12-01T00:05:06Z"},
            # Ep 7: conflict
            {"episode_id": "e7", "outcome": "success", "event_type": "button", "observed_episode_index": 7, "observed_at": "2026-12-01T00:06:05Z"},
            {"episode_id": "e7", "outcome": "failure", "event_type": "reset", "observed_episode_index": 7, "observed_at": "2026-12-01T00:06:08Z"},
            # Orphan event
            {"episode_id": "missing_ep", "outcome": "failure", "event_type": "reset", "observed_episode_index": 8},
        ]

        rep = audit_operator_logs(episodes, events, horizon_episodes=3, horizon_seconds=20.0)
        self.assertEqual(rep["counts"], {"n_episodes": 7, "n_events": 11, "n_orphan_events": 1})

        cov = rep["coverage"]
        # Consistent episodes: e1, e3, e4, e5 = 4/7
        self.assertEqual(cov["explicit_consistent_episodes"], 4)
        self.assertAlmostEqual(cov["explicit_consistent_rate"], 4 / 7)
        self.assertEqual(cov["explicit_including_conflicts_episodes"], 5)
        self.assertEqual(cov["explicit_success_episodes"], 3)
        self.assertEqual(cov["explicit_failure_episodes"], 1)

        gt = cov["by_ground_truth"]
        self.assertEqual(gt["vlm_fp_total"], 3)
        self.assertEqual(gt["vlm_fp_detected_as_failure"], 1)
        self.assertEqual(gt["vlm_fp_wrongly_marked_success"], 1)
        self.assertEqual(gt["vlm_fp_missed"], 2)
        self.assertEqual(gt["vlm_fn_total"], 1)
        self.assertEqual(gt["vlm_fn_detected_as_success"], 1)

        # Valid episode delays for e1=2, e3=0 (not clamped negative!), e4=0, e5=10 -> sorted [0, 0, 2, 10]
        dep = rep["delay_episodes"]["all_explicit_consistent"]
        self.assertEqual(dep["count"], 4)
        self.assertAlmostEqual(dep["mean"], 3.0)
        self.assertAlmostEqual(dep["median"], 1.0)
        self.assertAlmostEqual(dep["p90"], 7.6)
        self.assertEqual(dep["zero_delay_count"], 2)
        self.assertAlmostEqual(dep["zero_delay_rate"], 0.5)
        self.assertEqual(dep["within_horizon_count"], 3)
        self.assertAlmostEqual(dep["within_horizon_rate"], 3 / 7)
        self.assertEqual(dep["late_after_horizon_count"], 1)

        dsec = rep["delay_seconds"]["all_explicit_consistent"]
        # Seconds delays: e1=12, e3=0, e4=0, e5=120
        self.assertEqual(dsec["count"], 4)
        self.assertAlmostEqual(dsec["mean"], 33.0)
        self.assertEqual(dsec["within_horizon_count"], 3)
        self.assertEqual(dsec["late_after_horizon_count"], 1)

        om = rep["omissions_and_quality"]
        self.assertEqual(om["unlabeled_episodes"], 1)  # e2
        self.assertEqual(om["ambiguous_only_episodes"], 1)  # e6
        self.assertEqual(om["conflicting_episodes"], 1)  # e7
        self.assertEqual(om["duplicate_consistent_events"], 2)  # e1 extra + e3 negative event counted as explicit before delay check
        self.assertEqual(om["negative_delay_episode_events"], 1)
        self.assertEqual(om["negative_delay_second_events"], 1)
        self.assertEqual(om["unrecognized_outcomes"], {"weird_token": 1})
        self.assertEqual(om["explicit_label_disagreement_count"], 1)  # e3 marked success vs gt=0

    def test_cli_csv_and_unified_jsonl(self):
        cli = Path(__file__).resolve().parents[1] / "experiments" / "passive_feedback" / "audit_operator_logs.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ep_csv = tmp_dir / "episodes.csv"
            ev_csv = tmp_dir / "events.csv"
            out_json = tmp_dir / "report_csv.json"

            with ep_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["ep_id", "ep_idx", "ended_ts", "vlm", "truth"])
                w.writeheader()
                w.writerow({"ep_id": "a1", "ep_idx": "1", "ended_ts": "100", "vlm": "1", "truth": "0"})
                w.writerow({"ep_id": "a2", "ep_idx": "2", "ended_ts": "200", "vlm": "1", "truth": "1"})

            with ev_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["ep_id", "lbl", "kind", "obs_idx", "obs_ts"])
                w.writeheader()
                w.writerow({"ep_id": "a1", "lbl": "fail", "kind": "reset", "obs_idx": "3", "obs_ts": "115"})

            subprocess.run(
                [
                    sys.executable,
                    str(cli),
                    "--episodes",
                    str(ep_csv),
                    "--events",
                    str(ev_csv),
                    "--episode-id-col",
                    "ep_id",
                    "--episode-index-col",
                    "ep_idx",
                    "--ended-at-col",
                    "ended_ts",
                    "--vlm-reward-col",
                    "vlm",
                    "--ground-truth-col",
                    "truth",
                    "--outcome-col",
                    "lbl",
                    "--event-type-col",
                    "kind",
                    "--obs-index-col",
                    "obs_idx",
                    "--obs-at-col",
                    "obs_ts",
                    "--horizon-episodes",
                    "2",
                    "--output",
                    str(out_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["coverage"]["explicit_consistent_episodes"], 1)
            self.assertEqual(rep["coverage"]["by_ground_truth"]["vlm_fp_detected_as_failure"], 1)
            self.assertEqual(rep["delay_episodes"]["all_explicit_consistent"]["within_horizon_count"], 1)

            # Unified JSONL check
            uni_jsonl = tmp_dir / "unified.jsonl"
            out_uni = tmp_dir / "report_uni.json"
            uni_jsonl.write_text(
                json.dumps({"episode_id": "u1", "episode_index": 1, "ended_at": "2026-12-01T00:00:00Z", "vlm_reward": 1, "ground_truth": 0, "outcome": "failure", "event_type": "manual_reset", "observed_episode_index": 2, "observed_at": "2026-12-01T00:00:10Z"})
                + "\n"
                + json.dumps({"episode_id": "u2", "episode_index": 2, "ended_at": "2026-12-01T00:01:00Z", "vlm_reward": 0, "ground_truth": 0, "outcome": ""})
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, str(cli), "--input", str(uni_jsonl), "--output", str(out_uni)],
                check=True,
                capture_output=True,
                text=True,
            )
            rep_uni = json.loads(out_uni.read_text(encoding="utf-8"))
            self.assertEqual(rep_uni["counts"]["n_episodes"], 2)
            self.assertEqual(rep_uni["coverage"]["explicit_consistent_episodes"], 1)
            self.assertEqual(rep_uni["omissions_and_quality"]["unlabeled_episodes"], 1)
            eps_loaded, evs_loaded = load_unified_table(load_records(uni_jsonl))
            self.assertEqual(len(eps_loaded), 2)
            self.assertEqual(len(evs_loaded), 1)
