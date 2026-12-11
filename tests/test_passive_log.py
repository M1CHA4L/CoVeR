import unittest

from cover.passive_log import FPDetectionTracker, generate_operator_log_stream


class PassiveLogTest(unittest.TestCase):
    def test_deterministic_shared_streams_across_modes(self):
        truths = [0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0]
        for mode in ("uniform_qc", "intervention_biased", "delayed_batch"):
            s1 = generate_operator_log_stream(truths, mode=mode, rate=0.25, delay_min=1, delay_max=4, seed=7)
            s2 = generate_operator_log_stream(truths, mode=mode, rate=0.25, delay_min=1, delay_max=4, seed=7)
            self.assertEqual(s1, s2)
            self.assertGreater(len(s1), 0)
            for ev in s1:
                self.assertEqual(ev.label, truths[ev.target_ep_id - 1])
                self.assertGreaterEqual(ev.arrive_step, ev.target_ep_id)

        batch_ev = generate_operator_log_stream(
            truths, mode="delayed_batch", rate=0.25, batch_interval=8, seed=7
        )
        self.assertTrue(all(ev.arrive_step in (8, 16) for ev in batch_ev))

    def test_fp_detection_tracker_lag_direct_vs_generalized_and_tp_retention(self):
        trk = FPDetectionTracker()
        # Ep 1: FP issued at step 1, caught directly at step 3 (lag = 2)
        trk.record_issue(1, 1, 0, 1.0)
        # Ep 2: TP issued at step 2, later revoked mistakenly at step 4
        trk.record_issue(2, 2, 1, 1.0)
        # Ep 3: FP issued at step 3, caught via generalized purification at step 6 (lag = 3)
        trk.record_issue(3, 3, 0, 1.0)
        # Ep 4: FP issued at step 4, never detected
        trk.record_issue(4, 4, 0, 1.0)
        # Ep 5: TP issued at step 5, preserved
        trk.record_issue(5, 5, 1, 1.0)

        trk.record_log_arrival(3, 1, 0)
        trk.record_revocations(3, [1], direct_ep_ids={1})
        trk.record_revocations(4, [2], direct_ep_ids=set())
        trk.record_revocations(6, [3], direct_ep_ids=set())

        final_rewards = {1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: 1.0}
        s = trk.summary(final_rewards)
        self.assertEqual(s["total_issued_fp"], 3)
        self.assertEqual(s["total_true_pos"], 2)
        self.assertEqual(s["issued_tp"], 2)
        self.assertEqual(s["direct_log_events"], 1)
        self.assertEqual(s["direct_log_fp_hits"], 1)
        self.assertEqual(s["detected_fp_total"], 2)
        self.assertEqual(s["detected_fp_direct"], 1)
        self.assertEqual(s["detected_fp_generalized"], 1)
        self.assertAlmostEqual(s["fp_detection_rate"], 2.0 / 3.0)
        self.assertAlmostEqual(s["fp_detection_lag_mean"], 2.5)
        self.assertAlmostEqual(s["fp_detection_lag_median"], 2.5)
        self.assertAlmostEqual(s["fp_detection_lag_p90"], 2.9)
        self.assertEqual(s["final_replay_fp"], 1)
        self.assertEqual(s["final_replay_tp"], 1)
        self.assertEqual(s["revoked_tp"], 1)
        self.assertAlmostEqual(s["tp_retention_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
