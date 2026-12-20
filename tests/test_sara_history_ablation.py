"""Unit tests for the 6-group (A-F) SARA visual SAC historical-correction ablation."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from cover import pixel_sac as px
from cover.bidirectional_audit import OnlineEpisodeRecord
from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from experiments.visual_audit import run_sara_history_sac_ablation as runner
from experiments.visual_audit import summarize_sara_history_ablation as summ
from experiments.visual_audit import validate_hil_visual as v


def _dummy_obs_seq(horizon: int, proprio_dim: int) -> list[dict[str, torch.Tensor]]:
    seq = []
    for _ in range(horizon + 1):
        seq.append(
            {
                px.STATE_KEY: torch.zeros(proprio_dim, dtype=torch.float32),
                px.IMAGE_KEYS[0]: torch.zeros((3, px.IMAGE_SIZE, px.IMAGE_SIZE), dtype=torch.uint8),
                px.IMAGE_KEYS[1]: torch.zeros((3, px.IMAGE_SIZE, px.IMAGE_SIZE), dtype=torch.uint8),
            }
        )
    return seq


class TestSaraHistoryAblation(unittest.TestCase):
    def test_exposure_tracks_historical_and_current_fp_fn_across_pools(self) -> None:
        h = 4
        n_demo = 1
        buf = px.PixelReplayBuffer(capacity_episodes=4, horizon=h, proprio_dim=6, action_dim=3)
        obs = _dummy_obs_seq(h, 6)
        acts = np.zeros((h, 3), dtype=np.float32)
        buf.append(obs, acts, 1.0)  # demo idx=0
        buf.append(obs, acts, 1.0)  # ep 1 (buf_idx=1): FP (truth=0, r=1)
        buf.append(obs, acts, 0.0)  # ep 2 (buf_idx=2): FN (truth=1, r=0)
        buf.append(obs, acts, 1.0)  # ep 3 (buf_idx=3): current ep FP (truth=0, r=1)

        exp = runner.ReplayErrorExposure(n_demo=n_demo, horizon=h, capacity=buf.capacity)
        exp.set_truth(1, 0)
        exp.set_truth(2, 1)
        exp.set_truth(3, 0)

        # Sample: demo step 0, ep1 step 2 + terminal 3, ep2 terminal 3, ep3 terminal 3
        raw_ids = np.array([0, 1 * h + 2, 1 * h + 3, 2 * h + 3, 3 * h + 3], dtype=np.int64)
        weights = np.array([1.0, 0.4, 0.4, 0.5, 0.6], dtype=np.float32)
        exp.observe_batch(raw_ids, buf, current_ep=3, td_weights_np=weights, n_prio=2)

        d = exp.to_dict()
        self.assertEqual(d["total_draws"], 5)
        self.assertEqual(d["online_ep_draws"], 4)
        self.assertEqual(d["hist_fp_traj_samples"], 2)
        self.assertEqual(d["hist_fp_terminal_samples"], 1)
        self.assertEqual(d["all_fp_traj_samples"], 3)
        self.assertEqual(d["all_fp_terminal_samples"], 2)
        self.assertEqual(d["hist_fn_traj_samples"], 1)
        self.assertEqual(d["hist_fn_terminal_samples"], 1)
        self.assertEqual(d["priority_injected_samples"], 2)

        # After relabeling ep1 FP -> 0, sampling ep1 again adds 0 FP
        buf.relabel_terminal(1, 0.0)
        exp.observe_batch(np.array([1 * h + 3], dtype=np.int64), buf, current_ep=3, td_weights_np=np.array([1.0]))
        self.assertEqual(exp.to_dict()["hist_fp_terminal_samples"], 1)

    def test_prioritized_queue_backward_order_and_batch_split(self) -> None:
        h = 5
        n_demo = 2
        q = runner.PrioritizedRelabelQueue()
        queued = q.enqueue_changed_episodes([2, 3], n_demo=n_demo, horizon=h, unlearn_passes=2, max_per_batch=3)
        self.assertEqual(queued, 2 * 2 * h)
        first_chunk = q.pop_chunk(max_valid_idx=100)
        # Depth 0 (t=4) for buf_idx=2 -> on_idx=4, buf_idx=3 -> on_idx=9; then depth 1 (t=3) for buf_idx=2 -> on_idx=3
        self.assertEqual(first_chunk.tolist(), [4, 9, 3])

        # Verify batch generator preserves size=16 and 50/50 split while injecting priority chunk
        buf = px.PixelReplayBuffer(capacity_episodes=4, horizon=h, proprio_dim=6, action_dim=3)
        obs = _dummy_obs_seq(h, 6)
        acts = np.zeros((h, 3), dtype=np.float32)
        for _ in range(4):
            buf.append(obs, acts, 1.0)
        de, on = v.pools(buf, n_demo=2, interventions=[[], []])
        exp = runner.ReplayErrorExposure(n_demo=2, horizon=h, capacity=4)
        exp.set_truth(2, 1)
        exp.set_truth(3, 1)
        gen = runner.make_sara_pixel_batches(
            de,
            on,
            buf,
            np.random.default_rng(7),
            torch.device("cpu"),
            current_ep=2,
            batch_size=16,
            demo_pct=50,
            priority_queue=q,
            exposure=exp,
        )
        batch = next(gen)
        self.assertEqual(batch["action"].shape, (16, 3))
        self.assertEqual(int(batch["demo_mask"].sum().item()), 8)
        self.assertEqual(exp.priority_injected_samples, 3)

    def test_credibility_weights_bounds_and_separation(self) -> None:
        h = 4
        buf = px.PixelReplayBuffer(capacity_episodes=5, horizon=h, proprio_dim=6, action_dim=3)
        obs = _dummy_obs_seq(h, 6)
        acts = np.zeros((h, 3), dtype=np.float32)
        buf.append(obs, acts, 1.0)  # demo 0
        buf.append(obs, acts, 1.0)  # ep1 confirmed
        buf.append(obs, acts, 1.0)  # ep2 near positive anchor (high credibility TP)
        buf.append(obs, acts, 1.0)  # ep3 near negative label (low credibility FP)
        buf.append(obs, acts, 0.0)  # ep4 consensus negative (raw=0, r=0)

        ver = DualSpeedCoVeR.make_localized(0.10, 0.10, seed=0, hard_weight=2.0)
        pos_f = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        neg_f = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        cutoff = 0.0
        for _ in range(3):
            ver.add_label(pos_f, 1, vlm_prior=vlm_prior_from_score(1.0, cutoff, scale=ver.prior_scale),
                          vlm_positive=True, is_anchor=True, audit_prob=1.0)
        for _ in range(3):
            ver.add_label(neg_f, 0, hard=True, vlm_prior=vlm_prior_from_score(0.5, cutoff, scale=ver.prior_scale),
                          vlm_positive=True, is_anchor=False, audit_prob=0.5)

        records = [
            OnlineEpisodeRecord(ep=1, buf_idx=1, feat=neg_f, score=0.5, raw=1, issued_initial=1, auto_initial=1, reason_initial="x", confirmed=1),
            OnlineEpisodeRecord(ep=2, buf_idx=2, feat=pos_f, score=1.0, raw=1, issued_initial=1, auto_initial=1, reason_initial="x"),
            OnlineEpisodeRecord(ep=3, buf_idx=3, feat=neg_f, score=0.5, raw=1, issued_initial=1, auto_initial=1, reason_initial="x"),
            OnlineEpisodeRecord(ep=4, buf_idx=4, feat=neg_f, score=-1.0, raw=0, issued_initial=0, auto_initial=0, reason_initial="x"),
        ]
        w = runner.compute_episode_credibility_weights(buf.size, 1, buf, records, ver, cutoff, w_min=0.25)
        self.assertAlmostEqual(float(w[0]), 1.0, places=6)
        self.assertAlmostEqual(float(w[1]), 1.0, places=6)
        self.assertGreater(float(w[2]), float(w[3]))
        self.assertGreater(float(w[4]), float(w[3]))
        records[2].intervened = True
        assisted = runner.compute_episode_credibility_weights(buf.size, 1, buf, records, ver, cutoff)
        np.testing.assert_array_equal(assisted, w)
        self.assertTrue(np.all((w >= 0.25) & (w <= 1.0)))

    def test_auc_and_steps_to_threshold(self) -> None:
        curve = [
            {"ep": 0, "rate": 0.0},
            {"ep": 5, "rate": 0.25},
            {"ep": 10, "rate": 0.50},
            {"ep": 15, "rate": 0.75},
            {"ep": 20, "rate": 1.00},
        ]
        self.assertAlmostEqual(runner.compute_curve_auc(curve, 20), 0.50, places=6)
        st = runner.compute_steps_to_threshold(curve, horizon=25, total_episodes=20, threshold=0.50, consecutive=1)
        self.assertTrue(st["reached"])
        self.assertEqual(st["first_hit_ep"], 10)
        self.assertEqual(st["steps_raw"], 250)
        self.assertEqual(st["steps_censored"], 250)
        st2 = runner.compute_steps_to_threshold(curve, horizon=25, total_episodes=20, threshold=1.1, consecutive=1)
        self.assertFalse(st2["reached"])
        self.assertIsNone(st2["steps_raw"])
        self.assertEqual(st2["steps_censored"], 500)

    def test_end_to_end_cpu_dry_run_all_six_arms_and_resume(self) -> None:
        # Deterministic mock scorer returning unit features and noisy positive scores
        call_counter = {"n": 0}

        def mock_score(clip: np.ndarray) -> tuple[float, np.ndarray]:
            call_counter["n"] += 1
            mean_rgb = float(clip.mean()) / 255.0
            std_rgb = float(clip.std()) / 255.0
            feat = np.array(
                [mean_rgb + 0.1, std_rgb + 0.2, float((call_counter["n"] % 5) + 1) * 0.15, 0.3],
                dtype=np.float32,
            )
            feat = feat / max(float(np.linalg.norm(feat)), 1e-6)
            # Two anchors, one negative prefix example (ep 2), then raw positives
            # independent of how many probe clips previous arms have evaluated.
            score = 0.2 if call_counter["n"] <= 2 else (-0.3 if call_counter["n"] == 4 else 0.5)
            return float(score), feat

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "place_in_bin"
            doc = runner.run_seed(
                "place_in_bin",
                251,
                torch.device("cpu"),
                None,
                out_dir,
                episodes=6,
                prefix=3,
                prefix_k=2,
                online_budget=2,
                window_size=1,
                min_gap=1,
                risk_threshold=0.0,
                demo_count=2,
                anchor_count=2,
                updates=2,
                batch_size=8,
                eval_seeds=(501, 502),
                final_seeds=(8301, 8302),
                probe_starts=2,
                resume=False,
                scorer_fn_override=mock_score,
            )
            self.assertEqual(list(doc["arms"].keys()), list(runner.ARMS))
            self.assertEqual(doc["protocol"]["tuning"]["bc_weight"], 0.0)
            self.assertEqual(doc["arms"]["A_oracle"]["exposure_total"]["all_fp_traj_samples"], 0)
            self.assertEqual(doc["arms"]["C_sara_oracle_hist"]["exposure_post_fork"]["hist_fp_traj_samples"], 0)
            self.assertEqual(doc["arms"]["C_sara_oracle_hist"]["exposure_post_fork"]["hist_fn_traj_samples"], 0)
            self.assertIsNotNone(doc["arms"]["F_sara_td_weight"]["exposure_post_fork"]["td_weight_online_mean"])

            # The one-episode window must allow both ep 4 (autonomous) and 5 (assisted).
            for arm in runner.ARMS[1:]:
                events = doc["arms"][arm]["query_events"]
                self.assertEqual([(e["queried_ep"], e["intervened"]) for e in events],
                                 [(4, False), (5, True)], arm)

            # Verify --resume reloads verified cache
            calls_before = call_counter["n"]
            cached = runner.run_seed(
                "place_in_bin",
                251,
                torch.device("cpu"),
                None,
                out_dir,
                episodes=6,
                prefix=3,
                prefix_k=2,
                online_budget=2,
                window_size=1,
                min_gap=1,
                risk_threshold=0.0,
                demo_count=2,
                anchor_count=2,
                updates=2,
                batch_size=8,
                eval_seeds=(501, 502),
                final_seeds=(8301, 8302),
                probe_starts=2,
                resume=True,
                scorer_fn_override=mock_score,
            )
            self.assertEqual(call_counter["n"], calls_before)
            self.assertEqual(cached["arms"]["D_sara_relabel"]["actor_steps"], doc["arms"]["D_sara_relabel"]["actor_steps"])

            # Verify summarizer runs cleanly on the dry-run output
            summary = summ.summarize(root, ["place_in_bin"], [251])
            self.assertEqual(summary["n_pairs"], 1)
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue((root / "README.md").is_file())

            # Old runs omitted the flag and protected assisted positives.
            legacy = json.loads(json.dumps(doc))
            legacy["protocol"].pop("include_intervened", None)
            legacy["seed"] = legacy["protocol"]["seed"] = 257
            (out_dir / "place_in_bin_seed257.json").write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "intervention"):
                summ.summarize(root, ["place_in_bin"], [251, 257])

            # Verify tamper detection rejects mismatched protocol
            json_path = out_dir / "place_in_bin_seed251.json"
            tampered = json.loads(json_path.read_text(encoding="utf-8"))
            tampered["protocol"]["online_budget"] = 999
            json_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.run_seed(
                    "place_in_bin",
                    251,
                    torch.device("cpu"),
                    None,
                    out_dir,
                    episodes=6,
                    prefix=3,
                    prefix_k=2,
                    online_budget=2,
                    window_size=1,
                    min_gap=1,
                    risk_threshold=0.0,
                    demo_count=2,
                    anchor_count=2,
                    updates=2,
                    batch_size=8,
                    eval_seeds=(501, 502),
                    final_seeds=(8301, 8302),
                    probe_starts=2,
                    resume=True,
                    scorer_fn_override=mock_score,
                )


if __name__ == "__main__":
    unittest.main()
