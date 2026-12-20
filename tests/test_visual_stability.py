"""Regression tests for demo-only BC and episodic visual SAC updates."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from cover import pixel_sac as px


class PixelUpdateTests(unittest.TestCase):
    @staticmethod
    def replay(action):
        buf = px.PixelReplayBuffer(1, 2, px.proprio_dim_for_task("pick_cube"), 4)
        frames = [{px.STATE_KEY: torch.zeros(buf.proprio_dim),
                   **{k: torch.full((3,128,128), i, dtype=torch.uint8) for k in px.IMAGE_KEYS}}
                  for i in range(3)]
        buf.append(frames, np.full((2,4), action, np.float32), 1.)
        return buf

    def test_mixed_batches_identify_demos_even_when_rewards_match(self):
        demo, online = self.replay(.25), self.replay(-.5)
        for pct, count in [(0, 0), (25, 2), (100, 8)]:
            b = next(px.make_pixel_batches(demo, online, np.random.default_rng(123),
                                           'cpu', batch_size=8, demo_pct=pct, use_drq=False))
            self.assertIn("demo_mask", b)
            self.assertEqual(int(b["demo_mask"].sum()), count)
            torch.testing.assert_close(b["demo_mask"], b["action"][:, 0] == .25)

    def test_bc_penalty_ignores_online_actions_and_empty_mask(self):
        self.assertTrue(hasattr(px, 'demo_bc_error'))
        mu = torch.zeros(3, 2, requires_grad=True)
        acts = torch.tensor([[.5, -.5], [1., 1.], [-1., -1.]])
        loss = px.demo_bc_error(mu, acts, torch.tensor([True, False, False]))
        self.assertAlmostEqual(loss.item(), .25)
        loss.backward()
        torch.testing.assert_close(mu.grad, torch.tensor([[-.5,.5], [0.,0.], [0.,0.]]))
        self.assertEqual(px.demo_bc_error(mu, acts, torch.zeros(3, dtype=torch.bool)).item(),0.)

    def test_critic_only_then_decay_continues_across_calls_and_forks(self):
        self.assertTrue(hasattr(px, 'OnlineTuning'))
        torch.set_num_threads(1)
        agent = px.new_pixel_sac_learner("pick_cube", 7, "cpu")
        demo, online = self.replay(.25), self.replay(-.5)
        batches = px.make_pixel_batches(demo, online, np.random.default_rng(7), 'cpu',
                                        batch_size=4, demo_pct=50, use_drq=False)
        original = deepcopy(agent.policy.actor.state_dict())
        tuning = px.OnlineTuning(bc_weight=4., bc_decay_steps=2, freeze_encoder=True)
        def step(model, only=False):
            return px.train_pixel_updates(model, batches, 1, actor_every=1, critic_only=only, tuning=tuning)
        step(agent, True)
        for k,v in agent.policy.actor.state_dict().items():
            torch.testing.assert_close(v, original[k], atol=0., rtol=0.)
        first = step(agent)
        self.assertGreater(first['loss_bc'], 0)
        self.assertEqual(first['bc_weight'], 4.)
        fork = deepcopy(agent)
        self.assertEqual(step(fork)['bc_weight'], 2.)
        self.assertEqual(step(fork)['bc_weight'], 0.)
        self.assertEqual(step(agent)['bc_weight'], 2.)
        for k,v in agent.policy.actor.state_dict().items():
            if k.startswith("encoder."):
                torch.testing.assert_close(v, original[k], atol=0., rtol=0.)
        self.assertFalse(torch.equal(original["mean_layer.weight"], agent.policy.actor.mean_layer.weight))
        self.assertTrue(next(agent.policy.actor.encoder.spatial_embeddings.parameters()).requires_grad)

    def test_short_calls_accumulate_actor_period_across_episode_boundaries(self):
        torch.set_num_threads(1)
        a = px.new_pixel_sac_learner("pick_cube", 11, "cpu")
        demo = self.replay(.8)
        batches = px.make_pixel_batches(demo,demo,np.random.default_rng(11),"cpu",batch_size=4)
        self.assertNotIn("loss_actor", px.train_pixel_updates(a,batches,2,actor_every=4))
        self.assertIn("loss_actor", px.train_pixel_updates(a,batches,2,actor_every=4))

    def test_bc_penalty_changes_actor_but_does_not_change_td_target(self):
        self.assertTrue(hasattr(px, 'OnlineTuning'))
        torch.set_num_threads(1)
        a = px.new_pixel_sac_learner("pick_cube", 7, "cpu")
        demo, online = self.replay(.8), self.replay(-.5)
        b = deepcopy(a)
        for agent,weight in [(a, 0.), (b, 10.)]:
            torch.manual_seed(3)
            batch = px.make_pixel_batches(demo, online, np.random.default_rng(9), 'cpu',
                                          batch_size=4, demo_pct=50, use_drq=False)
            px.train_pixel_updates(agent, batch, 1, actor_every=1, tuning=px.OnlineTuning(bc_weight=weight))
        self.assertFalse(torch.equal(a.policy.actor.mean_layer.weight, b.policy.actor.mean_layer.weight))
        for x,y in zip(a.critic_target.parameters(),b.critic_target.parameters(),strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)


class VisualScheduleTests(unittest.TestCase):
    def test_rlpd_has_no_imitation_or_auxiliary_pretraining(self):
        self.assertIn("rlpd", px.ONLINE_PROFILES)
        self.assertEqual(px.visual_setup("rlpd"), (0,0,50))
        self.assertEqual(px.ONLINE_PROFILES["rlpd"].weight(0),0.)
        self.assertEqual(px.ONLINE_PROFILES["rlpd"].ood_weight,0.)
        self.assertEqual(px.visual_setup("bc", 150, 250, 25),(150,250,25))
        with self.assertRaises(ValueError):
            px.visual_setup("rlpd", 150, None, 50)

    def test_fresh_resets_are_reproducible_and_disjoint_from_eval_and_demos(self):
        self.assertTrue(hasattr(px, "visual_schedule"))
        a = px.visual_schedule(61, 100)
        self.assertEqual(a, px.visual_schedule(61, 100))
        self.assertEqual(len(set(a)), 100)
        self.assertTrue(min(a) >= 100000)
        self.assertNotEqual(a, px.visual_schedule(62, 100))
        from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core
        self.assertEqual(px.visual_schedule(61, 100, "legacy"), core.make_schedule(61, 100))

    def test_oracle_comparison_keeps_bc_reference_and_logs_each_arm(self):
        from experiments.visual_audit import verify_pixel_control as ctl
        self.assertTrue(hasattr(ctl, "compare_oracle"))
        result = ctl.compare_oracle("pick_cube", 251, torch.device("cpu"), demo_count=1, bc_steps=1,
                                    critic_steps=1, episodes=1, demo_pct=25, schedule="legacy",
                                    profiles=["original","bc"], eval_seeds=[501], final_seeds=[8301],
                                    updates=1, batch_size=4)
        self.assertEqual(result["bc_only"]["n"], 1)
        self.assertEqual(result["arms"]["original"]["labels"], result["arms"]["bc"]["labels"])
        self.assertEqual(result["arms"]["bc"]["heldout"]["n"], 1)
