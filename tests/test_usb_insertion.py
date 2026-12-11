import unittest

import gymnasium as gym
import mujoco
import numpy as np

import cover.envs  # noqa: F401
from cover.envs import make_task_env


def hold(env, offset, depth, ticks=25):
    for _ in range(ticks):
        env.drive_to(offset, depth)
    return env.metrics()


class PandaUSBInsertionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert "cover/PandaUSBInsertion-v0" in gym.registry
        cls._wrapper = make_task_env("usb_insertion", render_size=192)
        cls.env = cls._wrapper.unwrapped

    @classmethod
    def tearDownClass(cls):
        cls._wrapper.close()

    def test_overview_preserves_reward_camera_frames(self):
        env = self.env
        env.reset(seed=303)
        before = env.render_views()
        overview = env.render_overview()
        self.assertEqual(overview.shape, (384, 576, 3))
        for name, view in env.render_views().items():
            np.testing.assert_array_equal(view, before[name])

    def test_success_requires_alignment_and_seating_depth(self):
        env = self.env
        env.reset(seed=303)
        self.assertEqual(hold(env, (0.0, 0.0), -4)["outcome"], "other")
        shallow = hold(env, (0.0, 0.0), 5)
        self.assertEqual(shallow["outcome"], "shallow")
        self.assertTrue(4 < shallow["depth_mm"] < 6)
        full = hold(env, (0.0, 0.0), 11)
        self.assertEqual(full["outcome"], "full")
        fixture = env.model.body("socket").mocapid[0]
        env.data.mocap_pos[fixture, 0] += 0.035
        mujoco.mj_forward(env.model, env.data)
        beside = env.metrics()
        self.assertAlmostEqual(beside["depth_mm"], full["depth_mm"], delta=1e-4)
        self.assertEqual(beside["outcome"], "other")

    def test_rim_and_backstop_physically_stop_motion(self):
        env = self.env
        env.reset(seed=501)
        hold(env, (0.0, 3.5), -4)
        blocked = hold(env, (0.0, 3.5), 15)
        self.assertEqual(blocked["outcome"], "other")
        self.assertLess(blocked["depth_mm"], 1)
        self.assertTrue(blocked["plug_port_contact"])
        hold(env, (0.0, 3.5), -6)
        env.reset(seed=501)
        hold(env, (0.0, 0.0), -6)
        seated = hold(env, (0.0, 0.0), 17)
        self.assertEqual(seated["outcome"], "full")
        self.assertTrue(seated["plug_port_contact"])
        self.assertTrue(9 <= seated["depth_mm"] < 13)

    def test_seeded_scene_step_and_views(self):
        env = self.env
        obs, first = env.reset(seed=401)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(first["outcome"], "other")
        _, again = env.reset(seed=401)
        np.testing.assert_array_equal(first["socket_xy"], again["socket_xy"])
        _, moved = env.reset(seed=402)
        self.assertFalse(np.allclose(first["socket_xy"], moved["socket_xy"]))
        for _ in range(8):
            obs, reward, terminated, truncated, info = env.step(np.array([0, 0, 1], np.float32))
        self.assertGreater(info["depth_mm"], moved["depth_mm"] + 5)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertTrue(env.observation_space.contains(obs))
        frames = env.render_views()
        self.assertEqual(set(frames), {"front", "side"})
        for frame in frames.values():
            self.assertEqual(frame.shape, (192, 192, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(np.std(frame), 10)
        self.assertFalse(np.array_equal(frames["front"], frames["side"]))
