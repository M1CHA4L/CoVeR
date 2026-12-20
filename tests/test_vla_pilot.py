import unittest

import numpy as np


class VLAClipTests(unittest.TestCase):
    def test_clip_is_causal_and_has_both_views_rotated(self):
        from experiments.visual_audit.validate_smolvla_libero import image_pair, prefix_clip
        f = np.tile(np.arange(4).reshape(2, 2, 1), (1, 1, 3)).astype(np.uint8)
        x = image_pair({"pixels": {"image": f, "image2": f+8}, "truth": True})
        np.testing.assert_array_equal(x[0, :, 0], [3, 2, 11, 10])
        clip = prefix_clip([x+i for i in range(91)], 50)
        self.assertEqual(clip.shape, (6, 2, 4, 3))
        self.assertEqual(int(clip[-1, 0, 0, 0]), 53)
        with self.assertRaises(ValueError):
            prefix_clip([x], 1)

    def test_stress_probes_reuse_one_trajectory_without_future_frames(self):
        from experiments.visual_audit.validate_smolvla_libero import probes
        frames = [np.array([i]) for i in range(101)]
        labels = [False] * 100 + [True]
        clips, meta = probes(frames, labels)
        self.assertEqual([clips[k][-1].item() for k in ("earlier", "near", "end")], [60, 95, 100])
        self.assertEqual([meta[k] for k in ("earlier_truth", "near_truth", "success")], [0, 0, 1])

    def test_no_reward_label_in_policy_input(self):
        from experiments.visual_audit.validate_smolvla_libero import policy_batch
        f = np.zeros((256, 256, 3), np.uint8)
        obs = dict(pixels={"image": f, "image2": f}, is_success=True, reward=1.,
                   robot_state=dict(eef=dict(pos=np.zeros(3), quat=np.array([0., 0., 0., 1.])),
                                    gripper=dict(qpos=np.zeros(2))))
        batch = policy_batch(obs, "open drawer")
        self.assertEqual(set(batch), {"observation.images.image", "observation.images.image2",
                                      "observation.state", "task"})
        self.assertEqual(tuple(batch["observation.state"].shape), (1, 8))
        self.assertEqual(tuple(batch["observation.images.image"].shape), (1, 3, 256, 256))

    def test_calibration_cannot_read_eval_labels_or_reuse_a_start(self):
        from experiments.visual_audit.score_libero_probes import evaluate
        rows = [dict(init_id=i, kind=k, score=float(y), truth=y,
                     feat=np.array([y, 1-y, i * .01], np.float32))
                for i in range(12) for y, k in enumerate(["earlier", "end"])]
        first = evaluate(rows, split=6)
        for r in rows[12:]:
            r["truth"] = 1 - r["truth"]
        second = evaluate(rows, split=6)
        self.assertEqual(first["calibration"], second["calibration"])
        self.assertEqual(first["predictions"], second["predictions"])
        self.assertEqual(first["summary"]["all"]["threshold"]["tp"], 6)
        self.assertEqual(second["summary"]["all"]["threshold"]["fp"], 6)
        with self.assertRaises(ValueError):
            evaluate(rows + rows[:2], split=6)

    def test_boundary_labels_use_identical_splits_and_budget(self):
        from experiments.visual_audit.score_libero_probes import compare_label_timing

        def row(i, k):
            y = int(k == "end")
            f = np.array([1 - y, y, 0.01 * i], np.float32)
            return dict(init_id=i, kind=k, score=float(y), truth=y, feat=f)

        cal = [row(i, k) for i in range(6) for k in ("earlier", "end")]
        extra = [row(i, k) for i in range(12, 18) for k in ("earlier", "near", "end")]
        out = compare_label_timing(cal, extra)
        self.assertEqual(len(out["folds"]), 20)
        self.assertEqual(out["labels_per_fold"], 15)
        for fold in out["folds"]:
            self.assertEqual(len(fold["train"]), 3)
            self.assertFalse(set(fold["train"]) & set(fold["test"]))
            self.assertEqual(fold["near"]["end"]["cover"]["tp"], 3)
            self.assertEqual(fold["earlier"]["near"]["cover"]["tn"], 3)
        for r in extra:
            if r["init_id"] == 17:
                r["truth"] = 1 - r["truth"]
        altered = compare_label_timing(cal, extra)
        for a, b in zip(out["folds"], altered["folds"], strict=True):
            if 17 in a["test"]:
                self.assertEqual(a["predictions"], b["predictions"])
        with self.assertRaises(ValueError):
            compare_label_timing(cal, extra[:-1])

    def test_grouped_loo_holds_the_entire_trajectory_out(self):
        from experiments.visual_audit.score_libero_probes import leave_one_out
        rows = [dict(init_id=i, kind=k, score=float(y), truth=y,
                     feat=np.array([y, 1-y, i * .01], np.float32))
                for i in range(6) for y, k in enumerate(["earlier", "end"])]
        a = leave_one_out(rows)
        self.assertEqual(a["calibration_n_per_fold"], 10)
        self.assertEqual(len(a["predictions"]), 12)
        for r in rows[:2]:
            r["truth"] = 1 - r["truth"]
        b = leave_one_out(rows)
        self.assertEqual(a["predictions"][:2], b["predictions"][:2])
