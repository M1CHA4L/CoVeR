"""Variable-length camera replay and the actual interactive simulator entry point."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cover import pixel_sac as px
from experiments.usb_sim import run_hilserl_cover_sim as sim


class LiveVisionTests(unittest.TestCase):
    def test_relabel_short_episodes_preserves_frames_and_terminal_flags(self):
        self.assertTrue(hasattr(px, 'LivePixelReplay'))
        buf = px.LivePixelReplay(capacity=4, horizon=25, action_dim=3)
        def frame(i):
            return {px.STATE_KEY:torch.full((22,), float(i)), **{
                k: torch.full((3,128,128), i, dtype=torch.uint8) for k in px.IMAGE_KEYS}}
        buf.add(frame(1), torch.ones(1,3), 1., frame(2), True, False, imitate=True)
        buf.add(frame(5), torch.zeros(1,3), 0., frame(6), False, True)
        buf.rewards[0] = 0.
        b = buf.fetch(np.array([0,1]))
        self.assertEqual(b["next_state"][px.IMAGE_KEYS[0]][:,0,0,0].tolist(), [2,6])
        self.assertEqual(b["done"].tolist(), [1,0])
        self.assertEqual(b["truncated"].tolist(), [0,1])
        self.assertEqual(b["reward"].tolist(), [0.,0.])
        self.assertEqual(b["state"][px.IMAGE_KEYS[1]].dtype,torch.uint8)
        batch = next(px.make_pixel_batches(buf,buf,np.random.default_rng(5),"cpu",
                                           batch_size=16,demo_pct=100,use_drq=False))
        self.assertTrue(0 < int(batch['demo_mask'].sum()) < 16)
        torch.testing.assert_close(batch["demo_mask"],batch["action"][:,0] == 1.)

    def test_headless_usb_vision_updates_actor_and_handles_early_reset(self):
        self.assertTrue(hasattr(sim.build_arg_parser().parse_args([]), 'visual_sac'))
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp, patch.object(sim, "EVAL_SEEDS", (501,)):
            args = sim.build_arg_parser().parse_args([
                "--visual-sac","--profile","bc","--headless","--mock-scorer","--device","cpu","--out-dir",tmp,
                "--auto-demos","6","--human-demos","0","--episodes","1","--eval-every","0",
                "--bc-steps","1","--critic-steps","1","--updates-per-ep","4",
            ])
            def teleop(ep,t,info):
                return (None,t==3)
            result = sim.run_hilserl_session(args, scripted_teleop_fn=teleop)
            self.assertEqual(result['config']['policy_input'],'dual_rgb_proprio')
            self.assertEqual(result['online_replay_final_size'],3)
            self.assertEqual(result['visual_actor_updates'],1)
            self.assertTrue(result['episodes'][0]['early_reset'])
            self.assertEqual(result['decoupling_audit']['done_count'],1)
            self.assertEqual(result['final_held_out_eval']['total'],1)
            self.assertTrue((Path(tmp)/"session_summary.json").exists())
