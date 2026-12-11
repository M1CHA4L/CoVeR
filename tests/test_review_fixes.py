from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from cover.real_robot.cover_server import CoVeRRealRobotEngine
from cover.real_robot.hilserl_bridge import CoVeREpisodeRewardWrapper, make_relabelable_datastore_class
from experiments.usb_insertion.run_full_pipeline_demo import confusion_stats
from test_real_ur7e_bridge import _FakeCubeLiftEnv, _MockMemoryEfficientBuffer


def scorer(video):
    return 1.0, np.array([1., 0.] if video[-1, 0, 0, 0] > 100 else [0., 1.], dtype=np.float32)


class ReviewFixesTest(unittest.TestCase):
    def test_shadow_confirmation_preserves_replay_and_active_verifier(self):
        with TemporaryDirectory() as tmp:
            engine = CoVeRRealRobotEngine(scorer, log_dir=tmp)
            env = CoVeREpisodeRewardWrapper(_FakeCubeLiftEnv(steps_to_done=1), engine, shadow_mode=True)
            env.reset()
            _, reward, done, _, info = env.step(np.zeros(5, dtype=np.float32))
            self.assertEqual(reward, 1.)
            self.assertTrue(done)
            result = engine.confirm_episode(info["cover_episode_id"], "failure")
            self.assertEqual(result["updates"], {})
            self.assertEqual(engine.ver.n_neg, 0)
            self.assertEqual(engine.status()["n_confirmed"], 1)

    def test_latest_early_update_reaches_terminal_without_touching_mask(self):
        buf = make_relabelable_datastore_class(_MockMemoryEfficientBuffer)()
        buf.apply_cover_relabel({"ep_1": 1.0})
        buf.apply_cover_relabel({"ep_1": 0.0})
        terminal = dict(rewards=1., masks=0.0, dones=True, cover_episode_id="ep_1", cover_is_terminal=True)
        buf.insert({**terminal, "dones": False, "masks": 1.0, "cover_is_terminal": False})
        buf.insert(terminal)
        self.assertEqual(buf.dataset_dict["rewards"][:3].tolist(), [-99., 1., 0.])
        self.assertEqual(buf.dataset_dict["masks"][:3].tolist(), [1., 1., 0.])
        self.assertEqual(buf.dataset_dict["dones"][:3].tolist(), [False, False, True])

    def test_actor_and_scoring_service_resume(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "state.sqlite3"
            engine = CoVeRRealRobotEngine(scorer, log_dir=tmp, state_path=db)
            base = np.zeros((2, 16, 16, 3), dtype=np.uint8)
            engine.add_anchor(base, 1)
            ids = []
            for _ in range(2):
                env = CoVeREpisodeRewardWrapper(_FakeCubeLiftEnv(steps_to_done=1, base_reward_on_done=0.), engine)
                env.reset()
                _, reward, _, _, info = env.step(np.zeros(5, dtype=np.float32))
                self.assertEqual(reward, 1.)
                ids.append(info["cover_episode_id"])
            self.assertNotEqual(*ids)
            engine.confirm_episode(ids[0], "failure")
            before = engine.get_relabel_updates()
            restored = CoVeRRealRobotEngine(scorer, log_dir=tmp, state_path=db)
            self.assertEqual(restored.get_relabel_updates(), before)
            self.assertEqual(restored.status()["n_anchors"], 1)
            self.assertEqual(restored.status()["n_confirmed"], 1)
            self.assertEqual(restored.ver.n_neg, 1)
            all_terms = list(restored.ver.terminals.values())
            self.assertEqual([t.confirmed_label for t in all_terms], [0, None])
            next_result = restored.confirm_episode(ids[1], "failure")
            self.assertGreater(next_result["relabel_version"], before["relabel_version"])

    def test_precision_undefined_for_zero_positive_predictions(self):
        stat = confusion_stats([SimpleNamespace(current_reward=0., true_success=True)], use_current=True)
        self.assertIsNone(stat["precision"])
        self.assertEqual(stat["predicted_positive"], 0)
        self.assertEqual(stat["recall"], 0.)

    def test_ranking_uses_discount_and_requires_strict_initial_preference(self):
        from run_decoupled_core_control import summarize_reward_ranking
        failed = [dict(seed=1, episode_length=25, true_success=0, vlm_reward=1, cover_reward=0)]
        succeeds = [dict(seed=1, episode_length=25, true_success=1, vlm_reward=0, cover_reward=1)]
        r = summarize_reward_ranking(failed, succeeds, gamma=0.95)
        self.assertAlmostEqual(r["gap_before"], 0.95 ** 24)
        self.assertAlmostEqual(r["gap_after"], -0.95 ** 24)
        self.assertTrue(r["strict_flip_toward_higher_success"])
        self.assertFalse(summarize_reward_ranking(succeeds, succeeds, gamma=0.95)["strict_flip_toward_higher_success"])
