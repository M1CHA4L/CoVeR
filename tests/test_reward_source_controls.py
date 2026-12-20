"""Tests for reward-source controls with identical SAC schedules."""
import unittest
import numpy as np

from experiments.visual_audit import reward_source_controls as controls


class RewardSourceTest(unittest.TestCase):
    def test_demo_labels_use_only_first_and_last_frames(self):
        images = np.arange(3*6, dtype=np.uint8).reshape(3,6,1,1,1)
        x,y = controls.demo_examples(images)
        self.assertEqual(x.reshape(-1).tolist(), [0,6,12,5,11,17])
        self.assertEqual(y.tolist(), [0,0,0,1,1,1])
        with self.assertRaises(ValueError):
            controls.demo_examples(images[:, :1])

    def test_only_the_successful_demo_ids_enter_demo_condition(self):
        ids = [2,6,7,8]
        controls.verify_data_ids("demo", ids, ids, [20,21])
        with self.assertRaises(ValueError):
            controls.verify_data_ids("demo", [2,6,8,20], ids, [20,21])
        with self.assertRaises(ValueError):
            controls.verify_data_ids("separate", [20,21], ids, [20,21])

    def test_classifier_clip_contains_last_frame_only(self):
        video=np.zeros((3,128,256,3),np.uint8)
        video[-1,:,128:,:]=99
        frame=controls.terminal_frame(video)
        self.assertEqual(frame.shape,(128,256,3))
        self.assertEqual(frame[:,128:].min(),99)
        with self.assertRaises(ValueError):
            controls.terminal_frame(video.astype(float))

    def test_replay_labels_are_not_read_as_a_training_target(self):
        rows=[dict(truth=1,reward=0),dict(truth=0,reward=1)]
        self.assertEqual(controls.replay_errors(rows),(1,1))

    def test_direct_classifier_must_only_issue_raw_decisions(self):
        arm = dict(total_queries=0,
                   log=[dict(truth=0, score=0.4, raw=1, reward=1, replay_final=1)],
                   probe_all_raw_metrics={"fp":1}, probe_all_ver_metrics={"fp":1})
        controls.verify_direct(arm)
        arm["log"][0]["replay_final"] = 0
        with self.assertRaises(ValueError):
            controls.verify_direct(arm)
        arm["log"][0]["replay_final"] = 1
        arm["total_queries"] = 1
        with self.assertRaises(ValueError):
            controls.verify_direct(arm)
