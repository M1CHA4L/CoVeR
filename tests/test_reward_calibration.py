import unittest

from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core


class CalibrationTests(unittest.TestCase):
    def test_calibration_uses_disjoint_resets(self):
        known = set(core.CAL_SEEDS + core.TRAIN_SEEDS + core.EVAL_SEEDS + core.FINAL_SEEDS)
        self.assertTrue(known.isdisjoint(core.THRESHOLD_SEEDS))
        self.assertEqual(len(set(core.THRESHOLD_SEEDS)),48)

    def test_threshold_only_uses_strict_score_order(self):
        from experiments.visual_audit.calibrate_prior import select_threshold
        r = select_threshold([-1., -1., -.5, -.5], [0,0,1,1])
        self.assertEqual((r["fp"],r["tp"]), (0,2))
        self.assertTrue(-1. <= r["threshold"] < -.5)
        self.assertEqual(r["balanced_accuracy"], 1.)

    def test_threshold_prefers_fewer_false_rewards_for_same_balance(self):
        from experiments.visual_audit.calibrate_prior import select_threshold
        result = select_threshold([1.,1.,2.,2.], [0,1,0,1])
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["balanced_accuracy"],.5)
        with self.assertRaises(ValueError):
            select_threshold([1.,2.], [0,0])
        with self.assertRaises(ValueError):
            select_threshold([1.,float("nan")],[0,1])

    def test_calibration_file_rejects_overlap_task_and_changed_cutoff(self):
        from experiments.visual_audit.calibrate_prior import validate_calibration, select_threshold
        task = "place_in_bin"
        rows = [dict(reset=i,score=float(i%2),truth=i%2) for i in core.THRESHOLD_SEEDS]
        fit = dict(task=task, backend="qwen_visual", instruction=core.TASK_SPECS[task]["instruction"],
                   rows=rows, rule="balanced_accuracy_then_fewer_FP_strict_gt",
                   **select_threshold([r["score"] for r in rows],[r["truth"] for r in rows]))
        self.assertEqual(validate_calibration(fit,task), 0.)
        for bad in (dict(fit, task="usb_insertion"), dict(fit,threshold=.5),
                    dict(fit,rows=rows[:-1]+[dict(rows[-1], reset=core.FINAL_SEEDS[0])])):
            with self.assertRaises(ValueError):
                validate_calibration(bad,task)
