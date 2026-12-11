"""Offline unit & integration tests for UR7e HiL-SERL + CoVeR real-robot bridge."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pickle as pkl
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest

import gymnasium as gym
import numpy as np

from cover.log_audit import audit_operator_logs, load_records
from cover.real_robot import (
    CoVeREpisodeRewardWrapper,
    CoVeRHTTPClient,
    decode_video_b64,
    encode_video_b64,
    make_relabelable_datastore_class,
    pack_hilserl_frames,
)
from cover.real_robot.cover_server import CoVeRHTTPServer, CoVeRRealRobotEngine


class _FakeCubeLiftEnv(gym.Env):
    """Minimal Gymnasium mock mirroring UR7e CubeLiftEnv observations and info contract."""

    def __init__(self, *, steps_to_done: int = 3, base_reward_on_done: float = 1.0, use_fallback_keys: bool = False):
        super().__init__()
        self.steps_to_done = steps_to_done
        self.base_reward_on_done = base_reward_on_done
        self.use_fallback_keys = use_fallback_keys
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        cam_key = "side_policy" if use_fallback_keys else "side_classifier"
        self.observation_space = gym.spaces.Dict(
            {
                cam_key: gym.spaces.Box(low=0, high=255, shape=(1, 64, 64, 3), dtype=np.uint8),
                "wrist_1": gym.spaces.Box(low=0, high=255, shape=(1, 48, 80, 3), dtype=np.uint8),
            }
        )
        self._step_idx = 0
        self._ep_num = 0
        self.early_reset_next = False
        self.intervene_next = False
        self.force_bright = False

    def base_frame_lift_delta(self) -> float:
        return 0.12

    def _make_obs(self) -> dict[str, np.ndarray]:
        val = 210 if self.force_bright else (20 + 20 * self._step_idx)
        side = np.full((1, 64, 64, 3), val % 256, dtype=np.uint8)
        wrist = np.full((1, 48, 80, 3), (val + 10) % 256, dtype=np.uint8)
        cam_key = "side_policy" if self.use_fallback_keys else "side_classifier"
        return {cam_key: side, "wrist_1": wrist}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._ep_num += 1
        self._step_idx = 0
        return self._make_obs(), {"original_state_obs": {"gripper_pose": np.array([0.85], dtype=np.float32)}}

    def step(self, action):
        self._step_idx += 1
        done = self._step_idx >= self.steps_to_done
        rew = self.base_reward_on_done if done else 0.0
        info = {"original_state_obs": {"gripper_pose": np.array([0.45], dtype=np.float32)}}
        if self.intervene_next:
            info["intervene_action"] = np.zeros(5, dtype=np.float32)
            self.intervene_next = False
        if done and self.early_reset_next:
            info["early_reset"] = True
            self.early_reset_next = False
        return self._make_obs(), rew, done, False, info


class _MockMemoryEfficientBuffer:
    """Faithful mock of hil-serl-main MemoryEfficientReplayBufferDataStore ring behavior."""

    def __init__(self, capacity: int = 12, num_stack: int = 1) -> None:
        self._capacity = int(capacity)
        self._num_stack = int(num_stack)
        self._insert_index = 0
        self._size = 0
        self._first = True
        self._is_correct_index = np.zeros(capacity, dtype=bool)
        self._lock = threading.Lock()
        self.dataset_dict = {
            "observations": {"state": np.zeros((capacity, 2), dtype=np.float32)},
            "next_observations": {"state": np.zeros((capacity, 2), dtype=np.float32)},
            "actions": np.zeros((capacity, 5), dtype=np.float32),
            "rewards": np.zeros((capacity,), dtype=np.float32),
            "masks": np.ones((capacity,), dtype=np.float32),
            "dones": np.zeros((capacity,), dtype=bool),
        }

    def __len__(self) -> int:
        return self._size

    def _raw_insert(self, data_dict: dict) -> None:
        idx = self._insert_index
        self.dataset_dict["rewards"][idx] = float(data_dict["rewards"])
        self.dataset_dict["masks"][idx] = float(data_dict["masks"])
        self.dataset_dict["dones"][idx] = bool(data_dict["dones"])
        self._insert_index = (self._insert_index + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def insert(self, data_dict: dict) -> None:
        index = self._insert_index
        if self._first or index == 0:
            if index + self._num_stack >= self._capacity:
                self._is_correct_index[index:] = False
                self._insert_index = 0
                self._size = self._capacity
            for _ in range(self._num_stack):
                self._is_correct_index[self._insert_index] = False
                self._raw_insert({"rewards": -99.0, "masks": 1.0, "dones": False})
        self._first = bool(data_dict["dones"])
        self._is_correct_index[self._insert_index] = True
        self._raw_insert(data_dict)
        for i in range(self._num_stack):
            indx = (self._insert_index + i) % max(1, len(self))
            self._is_correct_index[indx] = False


class RealUR7eBridgeTests(unittest.TestCase):
    def test_protocol_pack_and_b64_roundtrip(self):
        frame_tuples = []
        for t in range(30):
            side = np.full((64, 64, 3), t, dtype=np.uint8)
            wrist = np.full((90, 160, 3), 255 - t, dtype=np.uint8)
            frame_tuples.append((side, wrist))
        video = pack_hilserl_frames(frame_tuples, max_frames=16, target_height=128)
        self.assertEqual(video.dtype, np.uint8)
        self.assertEqual(video.shape[0], 16)
        self.assertEqual(video.shape[1], 128)
        # Side 128x128 + wrist scaled (160 * 128 / 90 ≈ 228) -> total width 356
        self.assertEqual(video.shape[2], 128 + round(160 * (128.0 / 90.0)))
        self.assertEqual(video.shape[3], 3)
        # Verify first and last frames are preserved under subsampling.
        self.assertEqual(int(video[0, 0, 0, 0]), 0)
        self.assertEqual(int(video[-1, 0, 0, 0]), 29)

        payload = encode_video_b64(video)
        decoded = decode_video_b64(payload)
        np.testing.assert_array_equal(decoded, video)

    def test_hilserl_bridge_import_isolation(self):
        code = (
            "import sys, cover.real_robot.hilserl_bridge as b; "
            "bad = [m for m in ('torch', 'jax', 'flax', 'rospy', 'rclpy') if m in sys.modules]; "
            "assert not bad, f'Unexpected heavy imports: {bad}'; "
            "print('OK')"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{Path(__file__).resolve().parents[1] / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_cover_server_end_to_end_and_log_audit(self):
        def scripted_scorer(video: np.ndarray) -> tuple[float, np.ndarray]:
            val = float(video[-1, 0, 0, 0])
            feat = np.zeros(16, dtype=np.float32)
            # Bucket >=100 simulates recurring FP failures clustered around dim 0; <100 simulates true pos on dim 1.
            if val >= 100.0:
                feat[0] = 1.0
                score = 0.25  # VLM falsely predicts positive!
            else:
                feat[1] = 1.0
                score = 0.30
            return score, feat

        with TemporaryDirectory() as tmp:
            engine = CoVeRRealRobotEngine(
                scripted_scorer,
                log_dir=tmp,
                vlm_threshold=-0.30,
                radius=0.05,
                gate_min_audited=4,
            )
            server = CoVeRHTTPServer(("127.0.0.1", 0), engine)
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                client = CoVeRHTTPClient(f"http://127.0.0.1:{server.server_address[1]}")
                self.assertTrue(client.health()["ok"])

                # Seed 1 true-positive anchor (pixel value 50).
                v_pos = np.full((4, 32, 64, 3), 50, dtype=np.uint8)
                self.assertEqual(client.add_anchor(v_pos, 1, episode_id="anchor_pos")["n_pos"], 1)

                # Score 1 unconfirmed false-positive episode in cluster 150 -> cold VLM emits 1.0.
                v_fp = np.full((4, 32, 64, 3), 150, dtype=np.uint8)
                res_fp1 = client.score_episode("ep_00001", 1, v_fp, episode_length=12)
                self.assertEqual(res_fp1["issued_reward"], 1.0)
                self.assertIsNone(res_fp1["confirmed_label"])

                # Score an early-reset failure episode -> auto-confirmed as failure (issued_reward = 0.0).
                res_early = client.score_episode("ep_00002", 2, v_fp, early_reset=True, episode_length=8)
                self.assertEqual(res_early["issued_reward"], 0.0)

                # Confirm more negative/positive audited episodes so IPW do-no-harm gate activates and revokes ep_00001!
                for idx in range(3, 6):
                    r_neg = client.score_episode(f"ep_{idx:05d}", idx, v_fp, episode_length=10)
                    self.assertEqual(r_neg["vlm_reward"], 1)
                    client.confirm_episode(f"ep_{idx:05d}", "failure", event_type="operator_cli")
                r_pos6 = client.score_episode("ep_00006", 6, v_pos, episode_length=15)
                self.assertEqual(r_pos6["vlm_reward"], 1)
                client.confirm_episode("ep_00006", "success", event_type="operator_cli")

                r_pos7 = client.score_episode("ep_00007", 7, v_pos, episode_length=14)
                self.assertEqual(r_pos7["vlm_reward"], 1)
                conf_pos = client.confirm_episode("ep_00007", "success", event_type="operator_cli")

                rel = client.get_relabel_updates(since_version=0)
                self.assertGreaterEqual(rel["relabel_version"], 1)
                self.assertIn("ep_00001", rel["updates"])
                self.assertEqual(rel["updates"]["ep_00001"], 0.0)
                self.assertTrue(conf_pos["ok"])

                st = client.status()
                self.assertEqual(st["n_episodes"], 7)
                self.assertTrue(st["gate_active"])

                # Verify JSONL files directly match cover.log_audit schema.
                ep_rows = load_records(Path(tmp) / "episodes.jsonl")
                ev_rows = load_records(Path(tmp) / "events.jsonl")
                audit = audit_operator_logs(ep_rows, ev_rows, horizon_episodes=5)
                self.assertEqual(audit["counts"]["n_episodes"], 7)
                self.assertEqual(audit["coverage"]["explicit_consistent_episodes"], 6)
                self.assertEqual(audit["omissions_and_quality"]["unlabeled_episodes"], 1)
                self.assertEqual(audit["coverage"]["by_event_type"]["early_reset_hotkey"]["episodes"], 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_wrapper_active_decoupled_shadow_and_offline_fallback(self):
        with TemporaryDirectory() as tmp:
            engine = CoVeRRealRobotEngine(
                lambda vid: (0.8, np.ones(8, dtype=np.float32) / np.sqrt(8.0)),
                log_dir=tmp,
                vlm_threshold=-0.30,
            )
            server = CoVeRHTTPServer(("127.0.0.1", 0), engine)
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                client = CoVeRHTTPClient(f"http://127.0.0.1:{server.server_address[1]}")

                # Active decoupled mode: reward only at episode end; positive reward never flips done mid-episode.
                base_env = _FakeCubeLiftEnv(steps_to_done=3, base_reward_on_done=0.0, use_fallback_keys=True)
                env = CoVeREpisodeRewardWrapper(base_env, client, frame_stride=1)
                obs, info = env.reset()
                self.assertFalse(info["succeed"])
                base_env.intervene_next = True

                _, r1, d1, t1, _ = env.step(np.zeros(5, dtype=np.float32))
                self.assertEqual(r1, 0.0)
                self.assertFalse(d1 or t1)
                _, r2, d2, t2, _ = env.step(np.zeros(5, dtype=np.float32))
                self.assertEqual(r2, 0.0)
                self.assertFalse(d2 or t2)
                _, r3, d3, t3, info3 = env.step(np.zeros(5, dtype=np.float32))
                self.assertTrue(d3 and not t3)
                self.assertEqual(r3, 1.0)
                self.assertTrue(info3["cover_had_intervention"])
                self.assertTrue(info3["cover_is_terminal"])
                self.assertRegex(info3["cover_episode_id"], r"^ep_[0-9a-f]{32}_00001$")

                # Shadow mode preserves base env reward/done while recording to CoVeR server.
                shadow_base = _FakeCubeLiftEnv(steps_to_done=2, base_reward_on_done=0.0)
                shadow_env = CoVeREpisodeRewardWrapper(shadow_base, client, shadow_mode=True, episode_id_prefix="sh")
                shadow_env.reset()
                shadow_env.step(np.zeros(5, dtype=np.float32))
                _, rs, ds, _, infos = shadow_env.step(np.zeros(5, dtype=np.float32))
                self.assertTrue(ds)
                self.assertEqual(rs, 0.0)
                self.assertEqual(infos["cover_vlm_reward"], 1)
                self.assertTrue(infos["cover_shadow_mode"])
            finally:
                server.shutdown()
                server.server_close()

            # Unreachable server must degrade safely without raising.
            dead_client = CoVeRHTTPClient("http://127.0.0.1:59999", timeout_s=0.3)
            dead_env = CoVeREpisodeRewardWrapper(_FakeCubeLiftEnv(steps_to_done=1), dead_client)
            dead_env.reset()
            _, r_dead, d_dead, _, info_dead = dead_env.step(np.zeros(5, dtype=np.float32))
            self.assertTrue(d_dead)
            self.assertEqual(r_dead, 0.0)
            self.assertIn("cover_error", info_dead)
            self.assertGreaterEqual(info_dead["cover_score_latency_s"], 0.0)

    def test_relabelable_memory_efficient_buffer_wraparound_and_mask_invariance(self):
        RelabelableBuffer = make_relabelable_datastore_class(_MockMemoryEfficientBuffer)
        buf = RelabelableBuffer(capacity=8, num_stack=1)

        def insert_ep(ep_id: str, n_steps: int, terminal_rew: float, *, terminal_mask: float = 1.0) -> None:
            for step in range(n_steps):
                is_last = step == n_steps - 1
                buf.insert(
                    {
                        "rewards": terminal_rew if is_last else 0.0,
                        "masks": terminal_mask if is_last else 1.0,
                        "dones": is_last,
                        "cover_episode_id": ep_id,
                        "cover_is_terminal": is_last,
                    }
                )

        # ep_1 occupies dummy+step0+step1 (indices 0,1,2 -> terminal slot 2), ep_2 occupies step0+step1 (3,4 -> terminal slot 4).
        insert_ep("ep_1", n_steps=2, terminal_rew=1.0, terminal_mask=1.0)
        insert_ep("ep_2", n_steps=2, terminal_rew=1.0, terminal_mask=0.0)

        masks_before = buf.dataset_dict["masks"].copy()
        dones_before = buf.dataset_dict["dones"].copy()
        res1 = buf.apply_cover_relabel({"ep_2": 0.0, "ep_unknown": 1.0})
        self.assertEqual(res1["applied"], 1)
        self.assertEqual(res1["skipped_unknown"], 1)
        self.assertEqual(float(buf.dataset_dict["rewards"][4]), 0.0)
        np.testing.assert_array_equal(buf.dataset_dict["masks"], masks_before)
        np.testing.assert_array_equal(buf.dataset_dict["dones"], dones_before)
        # Dummy slot 0 was never altered.
        self.assertEqual(float(buf.dataset_dict["rewards"][0]), -99.0)

        # Insert ep_3 and ep_4 forcing tail wraparound + overwriting ep_1's old terminal slot!
        insert_ep("ep_3", n_steps=3, terminal_rew=1.0, terminal_mask=1.0)
        insert_ep("ep_4", n_steps=4, terminal_rew=1.0, terminal_mask=1.0)

        rewards_snapshot = buf.dataset_dict["rewards"].copy()
        res2 = buf.apply_cover_relabel({"ep_1": 0.0})
        self.assertEqual(res2["applied"], 0)
        self.assertEqual(res2["skipped_evicted"], 1)
        np.testing.assert_array_equal(buf.dataset_dict["rewards"], rewards_snapshot)

    def test_audit_hilserl_demos_offline_mock(self):
        from experiments.real_ur7e.audit_hilserl_demos import main as audit_main

        transitions = []
        for ep in range(2):
            for step in range(4):
                transitions.append(
                    {
                        "observations": {
                            "side_policy": np.full((1, 32, 32, 3), 40 * (ep + 1) + step, dtype=np.uint8),
                            "wrist_1": np.full((1, 32, 48, 3), 20 * (ep + 1), dtype=np.uint8),
                        },
                        "next_observations": {
                            "side_policy": np.full((1, 32, 32, 3), 40 * (ep + 1) + step + 5, dtype=np.uint8),
                            "wrist_1": np.full((1, 32, 48, 3), 20 * (ep + 1), dtype=np.uint8),
                        },
                        "rewards": 1.0 if (step == 3 and ep == 1) else 0.0,
                        "dones": step == 3,
                    }
                )

        with TemporaryDirectory() as tmp:
            demo_path = Path(tmp) / "cube_lift_2_demos_test.pkl"
            out_json = Path(tmp) / "audit_out.json"
            with demo_path.open("wb") as fh:
                pkl.dump(transitions, fh)

            audit_main(["--demo-path", str(demo_path), "--mock-scorer", "--out-json", str(out_json)])
            rows = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["n_steps"], 4)
            self.assertEqual(rows[1]["total_reward"], 1.0)


if __name__ == "__main__":
    unittest.main()
