"""Unit tests for real-robot-like dual-camera visual SAC (pixel_sac.py)."""
import unittest

import numpy as np
import torch

from cover.envs import TASK_SPECS, make_task_env
from cover import pixel_sac as px


class PixelSACTests(unittest.TestCase):
    def test_counterfactual_proprioception_purity_zero_object_leakage(self):
        # Varying object/socket reset seed must NOT change proprioception at t=0, ONLY RGB images.
        for task, s1, s2 in (("pick_cube", 401, 406), ("usb_insertion", 401, 406)):
            spec = TASK_SPECS[task]
            pa = np.zeros(int(spec["action_dim"]), dtype=np.float32)
            with make_task_env(task, render_size=px.IMAGE_SIZE) as env:
                env.reset(seed=s1)
                o1 = px.pixel_obs_from_env(task, env, pa, 0, int(spec["horizon"]))
                env.reset(seed=s2)
                o2 = px.pixel_obs_from_env(task, env, pa, 0, int(spec["horizon"]))
            torch.testing.assert_close(o1[px.STATE_KEY], o2[px.STATE_KEY], atol=0.0, rtol=0.0)
            self.assertFalse(torch.equal(o1[px.IMAGE_KEYS[0]], o2[px.IMAGE_KEYS[0]]))

    def test_random_shift_aug_and_replay_buffer_and_clip(self):
        torch.manual_seed(0)
        img = torch.rand(8, 3, 128, 128)
        aug = px.random_shift_aug(img, pad=4)
        self.assertEqual(aug.shape, img.shape)
        self.assertEqual(aug.dtype, img.dtype)
        self.assertFalse(torch.equal(aug, img))

        spec = TASK_SPECS["pick_cube"]
        with make_task_env("pick_cube", render_size=px.IMAGE_SIZE) as env:
            buf, anchors, ids = px.collect_pixel_demos_and_anchors("pick_cube", env, 251, demo_count=2, anchor_count=2)
        self.assertEqual(buf.size, 2)
        self.assertEqual(len(anchors), 2)
        self.assertEqual(anchors[0].shape[1:], (128, 256, 3))
        self.assertEqual(anchors[0].dtype, np.uint8)
        self.assertEqual(float(buf.rewards[buf.terminal_index(0)].item()), 1.0)
        buf.relabel_terminal(0, 0.0)
        self.assertEqual(float(buf.rewards[buf.terminal_index(0)].item()), 0.0)

        batch = next(px.make_pixel_batches(buf, buf, np.random.default_rng(7), "cpu", batch_size=8, demo_pct=25, use_drq=True))
        self.assertEqual(batch["state"][px.STATE_KEY].shape, (8, px.proprio_dim_for_task("pick_cube")))
        self.assertEqual(batch["state"][px.IMAGE_KEYS[0]].shape, (8, 3, 128, 128))
        self.assertEqual(batch["action"].shape, (8, int(spec["action_dim"])))

    def test_bc_warmstart_updates_actor_and_spatial_pooling_with_frozen_resnet(self):
        torch.set_num_threads(1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with make_task_env("pick_cube", render_size=px.IMAGE_SIZE) as env:
            demos, _, _ = px.collect_pixel_demos_and_anchors("pick_cube", env, 251, demo_count=2, anchor_count=1)
        agent = px.new_pixel_sac_learner("pick_cube", 251, device)
        trunk_before = next(agent.policy.actor.encoder.image_encoder.parameters()).detach().cpu().clone()
        spatial_before = next(agent.policy.actor.encoder.spatial_embeddings.parameters()).detach().cpu().clone()
        actor_before = agent.policy.actor.mean_layer.weight.detach().cpu().clone()

        stats = px.bc_warmstart(agent, demos, steps=4, batch_size=8, lr=3e-4, seed=251, device=device, use_drq=True)
        self.assertEqual(stats["steps"], 4)
        self.assertTrue(np.isfinite(stats["final_loss"]))

        trunk_after = next(agent.policy.actor.encoder.image_encoder.parameters()).detach().cpu()
        spatial_after = next(agent.policy.actor.encoder.spatial_embeddings.parameters()).detach().cpu()
        actor_after = agent.policy.actor.mean_layer.weight.detach().cpu()
        self.assertEqual(float(torch.linalg.vector_norm(trunk_after - trunk_before)), 0.0)
        self.assertGreater(float(torch.linalg.vector_norm(spatial_after - spatial_before)), 0.0)
        self.assertGreater(float(torch.linalg.vector_norm(actor_after - actor_before)), 0.0)
        self.assertTrue(agent.policy.actor.encoder_is_shared)

    def test_critic_warmstart_updates_only_critic_heads_and_restores_encoder_grad(self):
        torch.set_num_threads(1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with make_task_env("pick_cube", render_size=px.IMAGE_SIZE) as env:
            demos, _, _ = px.collect_pixel_demos_and_anchors("pick_cube", env, 251, demo_count=2, anchor_count=1)
        agent = px.new_pixel_sac_learner("pick_cube", 251, device)
        batch100 = next(px.make_pixel_batches(demos, demos, np.random.default_rng(1), device, batch_size=8, demo_pct=100))
        self.assertEqual(batch100["action"].shape[0], 8)

        trunk_before = next(agent.critic_ensemble.encoder.image_encoder.parameters()).detach().cpu().clone()
        spatial_before = next(agent.critic_ensemble.encoder.spatial_embeddings.parameters()).detach().cpu().clone()
        critic_before = next(
            p for n, p in agent.critic_ensemble.named_parameters() if not n.startswith("encoder.") and p.ndim == 2
        ).detach().cpu().clone()

        cstats = px.critic_warmstart(agent, demos, steps=4, batch_size=8, seed=251, device=device, use_drq=True)
        self.assertEqual(cstats["steps"], 4)
        self.assertTrue(np.isfinite(cstats["final_loss"]))

        trunk_after = next(agent.critic_ensemble.encoder.image_encoder.parameters()).detach().cpu()
        spatial_after = next(agent.critic_ensemble.encoder.spatial_embeddings.parameters()).detach().cpu()
        critic_after = next(
            p for n, p in agent.critic_ensemble.named_parameters() if not n.startswith("encoder.") and p.ndim == 2
        ).detach().cpu()

        self.assertEqual(float(torch.linalg.vector_norm(trunk_after - trunk_before)), 0.0)
        self.assertEqual(float(torch.linalg.vector_norm(spatial_after - spatial_before)), 0.0)
        self.assertGreater(float(torch.linalg.vector_norm(critic_after - critic_before)), 0.0)
        self.assertTrue(next(agent.critic_ensemble.encoder.spatial_embeddings.parameters()).requires_grad)
        self.assertFalse(next(agent.critic_ensemble.encoder.image_encoder.parameters()).requires_grad)


if __name__ == "__main__":
    unittest.main()
