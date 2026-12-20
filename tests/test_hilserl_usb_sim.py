"""Offline unit tests for the interactive HiL-SERL + CoVeR MuJoCo USB workbench."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.usb_sim import run_hilserl_cover_sim as sim

from experiments.usb_sim.run_hilserl_cover_sim import (
    HumanTeleopController,
    build_arg_parser,
    main as hilserl_sim_main,
    run_hilserl_session,
)


class HiLSERLUSBSimTests(unittest.TestCase):
    def test_native_viewer_is_an_alternative_to_headless(self):
        parser = build_arg_parser()
        self.assertTrue(parser.parse_args(["--native-viewer"]).native_viewer)
        with self.assertRaises(SystemExit):
            parser.parse_args(["--native-viewer", "--headless"])

    def test_native_audit_keys_only_label_the_open_prompt_once(self):
        panel = sim.NativeCoVeRWindow.__new__(sim.NativeCoVeRWindow)
        sim.HiLSERLLiveWindow.__init__(panel, enabled=False, teleop=HumanTeleopController())
        panel._on_key_press(SimpleNamespace(keysym="y"))
        self.assertIsNone(panel._confirm_choice)
        self.assertIsNone(panel.consume_async_confirm())

        panel._in_confirm_prompt = True
        panel._on_key_press(SimpleNamespace(keysym="n"))
        panel._on_key_press(SimpleNamespace(keysym="y"))
        self.assertEqual(panel._confirm_choice, "failure")
        self.assertIsNone(panel.consume_async_confirm())

    def test_long_episode_setting_and_video_stride(self):
        args = build_arg_parser().parse_args(["--episode-steps", "100"])
        self.assertEqual(args.episode_steps, 100)
        self.assertEqual(sim._reward_frame_stride(25), 6)
        for length in (100, 120):
            stride = sim._reward_frame_stride(length)
            frames = [0, *range(stride, length, stride), length]
            self.assertLessEqual(len(frames), 16)
            self.assertEqual(frames[-1], length)

    def test_selective_audits_share_the_cap_and_respect_spacing(self):
        args = build_arg_parser().parse_args(["--max-audit-prompts", "2", "--audit-gap-episodes", "5"])
        row = SimpleNamespace(episode_index=1, suggest_audit=False, had_intervention=True, current_reward=0.0)
        self.assertFalse(sim._should_prompt_for_audit(row, args, 0, None))

        row.current_reward = 1.0
        self.assertFalse(sim._should_prompt_for_audit(row, args, 0, None))
        row.suggest_audit = True
        self.assertTrue(sim._should_prompt_for_audit(row, args, 0, None))
        row.episode_index = 5
        self.assertFalse(sim._should_prompt_for_audit(row, args, 1, 1))
        row.episode_index = 6
        self.assertTrue(sim._should_prompt_for_audit(row, args, 1, 1))
        self.assertFalse(sim._should_prompt_for_audit(row, args, 2, 1))

    def test_camera_teleop_tracks_view_and_preserves_depth_direction(self):
        ctrl = HumanTeleopController(camera_frame=True)
        ctrl.set_camera_azimuth(180.0)
        ctrl.on_key_press("d")
        np.testing.assert_allclose(ctrl.poll_action(), [0, -1, 0], atol=1e-6)
        ctrl.clear_keys()
        ctrl.set_camera_azimuth(90.0)
        ctrl.on_key_press("d")
        np.testing.assert_allclose(ctrl.poll_action(), [1, 0, 0], atol=1e-6)
        ctrl.on_key_press("r")
        np.testing.assert_allclose(ctrl.poll_action(), [1, 0, -1], atol=1e-6)

    def test_stale_spacemouse_sample_cannot_continue_intervention(self):
        ctrl = HumanTeleopController()
        ctrl._mouse = SimpleNamespace(read=lambda: SimpleNamespace(
            axis_time=time.monotonic() - 1.0, axes=np.ones(6),
        ))
        ctrl._cal = SimpleNamespace(shape_axes=lambda axes, **kwargs: axes)
        self.assertIsNone(ctrl.poll_action())

    def test_teleop_controller_keyboard_and_fine_scale(self):
        ctrl = HumanTeleopController(use_spacemouse=False)
        self.assertIsNone(ctrl.poll_action())

        ctrl.on_key_press("w")
        ctrl.on_key_press("f")
        act = ctrl.poll_action()
        self.assertIsNotNone(act)
        np.testing.assert_allclose(act, [0.0, 1.0, 1.0], atol=1e-6)

        ctrl.on_key_press("shift_l")
        act_fine = ctrl.poll_action()
        np.testing.assert_allclose(act_fine, [0.0, 0.35, 0.35], atol=1e-6)

        ctrl.on_key_release("w")
        ctrl.on_key_release("f")
        ctrl.on_key_release("shift_l")
        self.assertIsNone(ctrl.poll_action())

    def test_headless_mock_session_cli_runs_cleanly(self):
        with TemporaryDirectory() as tmp:
            summary = hilserl_sim_main(
                [
                    "--seed",
                    "19",
                    "--human-demos",
                    "0",
                    "--auto-demos",
                    "6",
                    "--episodes",
                    "4",
                    "--updates-per-ep",
                    "4",
                    "--eval-every",
                    "2",
                    "--mock-scorer",
                    "--headless",
                    "--out-dir",
                    tmp,
                ]
            )
            self.assertEqual(summary["config"]["episodes"], 4)
            self.assertTrue((Path(tmp) / "session_summary.json").is_file())
            self.assertTrue((Path(tmp) / "logs" / "episodes.jsonl").is_file())
            self.assertEqual(summary["log_audit"]["counts"]["n_episodes"], 4)
            self.assertEqual(summary["decoupling_audit"]["both_done_and_trunc_count"], 0)
            self.assertEqual(summary["decoupling_audit"]["neither_done_nor_trunc_count"], 0)
            self.assertEqual(summary["decoupling_audit"]["fp_with_done_count"], 0)

    def test_human_intervention_guarded_demo_promotion_and_early_reset(self):
        parser = build_arg_parser()
        with TemporaryDirectory() as tmp:
            args = parser.parse_args(
                [
                    "--seed",
                    "19",
                    "--human-demos",
                    "0",
                    "--auto-demos",
                    "6",
                    "--episodes",
                    "3",
                    "--updates-per-ep",
                    "4",
                    "--eval-every",
                    "3",
                    "--mock-scorer",
                    "--headless",
                    "--intvn-demo-policy",
                    "confirmed_only",
                    "--out-dir",
                    tmp,
                ]
            )

            def teleop_fn(ep_idx: int, step_t: int, info: dict):
                # Ep 1: human intervenes with clean noise-free alignment+insertion -> succeeds.
                if ep_idx == 1:
                    off = info["offset_mm"]
                    dep = info["depth_mm"]
                    if np.linalg.norm(off) > 0.20 and dep < 1.0:
                        d = np.array([-off[0], -off[1], -2.5 - dep])
                    else:
                        d = np.array([-off[0], -off[1], 12.5 - dep])
                    return np.clip(d / 2.0, -1.0, 1.0).astype(np.float32), False
                # Ep 2: human intervenes for 2 steps then triggers X early reset.
                if ep_idx == 2:
                    if step_t <= 2:
                        return np.array([0.5, -0.5, 0.0], dtype=np.float32), False
                    return np.array([0.0, 0.0, 0.0], dtype=np.float32), True
                # Ep 3: no human intervention, pure policy.
                return None, False

            def confirm_fn(rec):
                if rec.episode_index == 1:
                    return "success"
                return "skip"

            summary = run_hilserl_session(
                args,
                scripted_teleop_fn=teleop_fn,
                scripted_confirm_fn=confirm_fn,
            )
            eps = summary["episodes"]
            self.assertEqual(len(eps), 3)
            # Ep 1 had intervention, succeeded, and was confirmed -> promoted to demo_buffer!
            self.assertTrue(eps[0]["had_intervention"])
            self.assertTrue(eps[0]["promoted_to_demo"])
            self.assertEqual(eps[0]["true_success"], 1)
            self.assertEqual(summary["promoted_intvn_steps"], eps[0]["intervention_steps"])
            # 6 auto demos * 25 steps = 150 initial transitions + 25 promoted human steps = 175.
            self.assertEqual(summary["demo_buffer_final_size"], 150 + 25)

            # Ep 2 hit early_reset -> failure (0.0 reward), NOT promoted to demo_buffer!
            self.assertTrue(eps[1]["early_reset"])
            self.assertFalse(eps[1]["promoted_to_demo"])
            self.assertEqual(eps[1]["current_reward"], 0.0)

            # Ep 3 had no intervention.
            self.assertFalse(eps[2]["had_intervention"])

            # Operator log audit captures 1 manual confirmation + 1 early_reset_hotkey event cleanly.
            audit = summary["log_audit"]
            self.assertEqual(audit["counts"]["n_episodes"], 3)
            self.assertEqual(audit["coverage"]["explicit_consistent_episodes"], 2)
            self.assertIn("early_reset_hotkey", audit["coverage"]["by_event_type"])
            self.assertIn("operator_cli", audit["coverage"]["by_event_type"])

    def test_selective_mode_and_async_previous_episode_confirm(self):
        parser = build_arg_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.confirm_mode, "selective")
        self.assertEqual(defaults.auto_continue_s, 3.0)
        self.assertEqual(defaults.max_audit_prompts, 12)

        with TemporaryDirectory() as tmp:
            args = parser.parse_args(
                [
                    "--seed",
                    "19",
                    "--human-demos",
                    "0",
                    "--auto-demos",
                    "6",
                    "--episodes",
                    "2",
                    "--updates-per-ep",
                    "4",
                    "--eval-every",
                    "2",
                    "--mock-scorer",
                    "--headless",
                    "--confirm-mode",
                    "selective",
                    "--intvn-demo-policy",
                    "confirmed_only",
                    "--out-dir",
                    tmp,
                ]
            )

            def teleop_fn(ep_idx: int, step_t: int, info: dict):
                if ep_idx == 1:
                    off = info["offset_mm"]
                    dep = info["depth_mm"]
                    if np.linalg.norm(off) > 0.20 and dep < 1.0:
                        d = np.array([-off[0], -off[1], -2.5 - dep])
                    else:
                        d = np.array([-off[0], -off[1], 12.5 - dep])
                    return np.clip(d / 2.0, -1.0, 1.0).astype(np.float32), False
                return None, False

            def async_confirm_fn(ep_idx: int, step_t: int, prev_rec):
                # Delayed human confirmation during Ep 2 rollout after Ep 1 ended.
                if ep_idx == 2 and step_t == 5 and prev_rec.episode_id == "ep_00001":
                    return "success"
                return None

            summary = run_hilserl_session(
                args,
                scripted_teleop_fn=teleop_fn,
                scripted_confirm_fn=lambda _rec: "skip",
                scripted_async_confirm_fn=async_confirm_fn,
            )
            eps = summary["episodes"]
            self.assertTrue(eps[0]["promoted_to_demo"])
            self.assertEqual(summary["demo_buffer_final_size"], 150 + 25)
            audit = summary["log_audit"]
            self.assertEqual(audit["coverage"]["explicit_consistent_episodes"], 1)
            self.assertIn("async_operator_hotkey", audit["coverage"]["by_event_type"])
            # Delay = observed_episode_index (2) - ended episode_index (1) == 1.0 episode.
            self.assertEqual(audit["delay_episodes"]["all_explicit_consistent"]["mean"], 1.0)

    def test_server_confirmation_updates_online_and_promoted_demo_before_sac(self):
        with TemporaryDirectory() as tmp:
            args = build_arg_parser().parse_args([
                "--headless", "--mock-scorer", "--human-demos", "0", "--auto-demos", "6",
                "--episodes", "2", "--updates-per-ep", "1", "--eval-every", "2",
                "--intvn-demo-policy", "verifier_positive", "--out-dir", tmp,
            ])
            captured = {}
            real_batches = sim.make_rlpd_uniform_iter
            real_engine = sim.CoVeRRealRobotEngine

            def capture_engine(*args, **kwargs):
                captured["engine"] = real_engine(*args, **kwargs)
                return captured["engine"]

            def capture_rewards(demo, online, *args, **kwargs):
                batches = real_batches(demo, online, *args, **kwargs)
                while True:
                    # The first online episode follows the six default 25-step warmup demos.
                    captured.setdefault("snapshot", []).append(tuple(
                        (float(buffer.rewards[174]), bool(buffer.dones[174]), bool(buffer.truncateds[174]))
                        for buffer in (online, demo)
                    ))
                    yield next(batches)

            def teleop(ep, step, _info):
                if ep == 1:
                    return np.zeros(3, dtype=np.float32), False
                if step == 4:
                    result = captured["engine"].confirm_episode("ep_00001", "failure")
                    self.assertEqual(result["updates"]["ep_00001"], 0.0)
                return None, False

            with (
                patch.object(sim, "CoVeRRealRobotEngine", side_effect=capture_engine),
                patch.object(sim, "make_rlpd_uniform_iter", side_effect=capture_rewards),
            ):
                summary = run_hilserl_session(args, scripted_teleop_fn=teleop)
            self.assertTrue(summary["episodes"][0]["promoted_to_demo"])
            self.assertEqual(summary["episodes"][0]["current_reward"], 0.0)
            self.assertEqual(captured["snapshot"], [
                ((1.0, False, True), (1.0, False, True)),
                ((0.0, False, True), (0.0, False, True)),
            ])

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "logs" / "episodes.jsonl"
            log.parent.mkdir()
            log.write_text("keep previous session")
            args = build_arg_parser().parse_args(["--headless", "--mock-scorer", "--episodes", "1", "--updates-per-ep", "1", "--out-dir", tmp])
            with self.assertRaisesRegex(SystemExit, "already exists"):
                run_hilserl_session(args)
            self.assertEqual(log.read_text(), "keep previous session")


if __name__ == "__main__":
    unittest.main()
