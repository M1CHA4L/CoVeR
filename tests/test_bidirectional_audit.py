import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cover import pixel_sac as px
from cover.bidirectional_audit import (
    BidirectionalAuditController,
    OnlineEpisodeRecord,
    calibrated_pos_prob,
    relabel_online_replay,
    score_autonomous_candidates,
)
from cover.online_head_verify import DualSpeedCoVeR
from cover.usb_rollouts import CAL_SEEDS, EVAL_SEEDS, TRAIN_SEEDS
from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core
from experiments.visual_audit import run_bidirectional_online as rbo
from experiments.visual_audit import validate_hil_visual as v


def _unit(vec):
    a = np.asarray(vec, dtype=np.float32)
    return a / np.linalg.norm(a)


def _make_buf(n_demo: int, n_online: int, horizon: int = 2):
    buf = px.PixelReplayBuffer(n_demo + n_online, horizon, 2, 1)
    frame = {
        px.STATE_KEY: torch.zeros(2),
        **{k: torch.zeros(3, px.IMAGE_SIZE, px.IMAGE_SIZE, dtype=torch.uint8) for k in px.IMAGE_KEYS},
    }
    for _ in range(n_demo):
        buf.append([frame] * (horizon + 1), np.zeros((horizon, 1), dtype=np.float32), 1.0)
    return buf, frame


def _fit_simple_verifier(seed: int = 7) -> DualSpeedCoVeR:
    """Linear-kernel calibrated verifier with clear positive cluster e0 and negative cluster e1."""
    ver = DualSpeedCoVeR.make_calibrated(radius=0.15, audit_probability=0.10, seed=seed, hard_weight=2.0)
    rng = np.random.default_rng(seed)
    e0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e1 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for _ in range(4):
        ver.add_label(_unit(e0 + rng.normal(0.0, 0.02, size=6)), 1, is_anchor=True, vlm_positive=True)
    for _ in range(4):
        ver.add_label(_unit(e1 + rng.normal(0.0, 0.02, size=6)), 0, hard=True, is_anchor=False, vlm_positive=True)
    return ver


class BidirectionalAuditTests(unittest.TestCase):
    def test_score_autonomous_candidates_is_leak_free_immutable_and_order_invariant(self):
        ver = _fit_simple_verifier(11)
        rng_state_before = ver.head.rng.bit_generator.state
        n_before = len(ver.head.features)
        e0 = _unit([1, 0, 0, 0, 0, 0])
        e1 = _unit([0, 1, 0, 0, 0, 0])
        e2 = _unit([0, 0, 1, 0, 0, 0])
        rec = OnlineEpisodeRecord(1, 2, e2, 1.0, 1, 0, 0, "blocked_novel")
        self.assertFalse(hasattr(rec, "truth"))
        self.assertGreater(calibrated_pos_prob(ver, e0), calibrated_pos_prob(ver, e1))

        recs = [
            OnlineEpisodeRecord(5, 5, e0, 1.0, 1, 1, 1, "accept_pos"),
            OnlineEpisodeRecord(6, 6, e2, 1.0, 1, 0, 0, "blocked_novel"),
            OnlineEpisodeRecord(7, 7, e1, -1.0, 0, 0, 0, "blocked_conformal"),
        ]
        pred_before = [ver.predict_online(r.feat, r.score, 0.0)[0] for r in recs]
        cands = score_autonomous_candidates(ver, 0.0, recs, window_size=5)

        self.assertEqual(ver.head.rng.bit_generator.state, rng_state_before)
        self.assertEqual(len(ver.head.features), n_before)
        self.assertEqual([ver.predict_online(r.feat, r.score, 0.0)[0] for r in recs], pred_before)
        self.assertEqual({c["channel"] for c in cands}, {"fp", "fn"})

        # Exact permutation invariance across 10 shuffles of the window
        by_ep_ref = {c["ep"]: (c["channel"], c["error_risk"], c["novelty"]) for c in cands}
        shuf_rng = np.random.default_rng(123)
        for _ in range(10):
            perm = [recs[i] for i in shuf_rng.permutation(len(recs))]
            c_perm = score_autonomous_candidates(ver, 0.0, perm, window_size=5)
            by_ep_perm = {c["ep"]: (c["channel"], c["error_risk"], c["novelty"]) for c in c_perm}
            self.assertEqual(set(by_ep_perm.keys()), set(by_ep_ref.keys()))
            for ep_k in by_ep_ref:
                self.assertEqual(by_ep_perm[ep_k][0], by_ep_ref[ep_k][0])
                self.assertAlmostEqual(by_ep_perm[ep_k][1], by_ep_ref[ep_k][1], places=12)
                self.assertAlmostEqual(by_ep_perm[ep_k][2], by_ep_ref[ep_k][2], places=12)

    def test_assisted_candidates_are_eligible_for_every_strategy(self):
        ver = _fit_simple_verifier(17)
        e0 = _unit([1, 0, 0, 0, 0, 0])
        e1 = _unit([0, 1, 0, 0, 0, 0])
        e2 = _unit([0, 0, 1, 0, 0, 0])

        old_w = [OnlineEpisodeRecord(ep, ep + 2, e1, -1.0, 0, 0, 0, "blocked_conformal") for ep in range(1, 5)]
        # The only positive predictions in this window came from assisted episodes.
        new_w_only_intervened = [
            OnlineEpisodeRecord(5, 7, e0, 1.0, 1, 1, 1, "accept_pos", intervened=True),
            OnlineEpisodeRecord(6, 8, e0, 1.0, 1, 1, 1, "accept_pos", intervened=True),
            OnlineEpisodeRecord(7, 9, e1, -1.0, 0, 0, 0, "blocked_conformal", intervened=False),
            OnlineEpisodeRecord(8, 10, e1, -1.0, 0, 0, 0, "blocked_conformal", intervened=False),
        ]
        for strat in ("bidir_random", "novelty_rank", "error_risk_rank", "error_risk_gated", "cf_gain_gated"):
            ctrl = BidirectionalAuditController(
                strategy=strat, max_queries=2, window_size=4, audit_interval=4, min_gap=1, risk_threshold=0.0, seed=5
            )
            ctrl.on_episode(ep=8, prefix=4)
            chosen = ctrl.select(ver, 0.0, old_w + new_w_only_intervened, current_ep=8)
            self.assertIsNotNone(chosen, strat)
            self.assertIn(chosen[0].ep, (5, 6))
            self.assertEqual(chosen[2], "fp")

    def test_directional_relabel_protects_confirmations_only(self):
        ver = _fit_simple_verifier(17)
        e0, e1, e2 = np.eye(6, dtype=np.float32)[:3]
        buf, frame = _make_buf(n_demo=1, n_online=3, horizon=2)
        b_auto_fp = buf.append([frame] * 3, np.ones((2, 1), dtype=np.float32), 1.0)
        b_intv_fp = buf.append([frame] * 3, np.ones((2, 1), dtype=np.float32), 1.0)
        b_conf_tp = buf.append([frame] * 3, np.ones((2, 1), dtype=np.float32), 1.0)
        recs = [
            OnlineEpisodeRecord(1, b_auto_fp, e1, 1.0, 1, 1, 1, "accept_pos", intervened=False),
            OnlineEpisodeRecord(2, b_intv_fp, e1, 1.0, 1, 1, 1, "accept_pos", intervened=True),
            OnlineEpisodeRecord(3, b_conf_tp, e1, 1.0, 1, 1, 1, "accept_pos", confirmed=1, intervened=False),
        ]
        st0 = relabel_online_replay(ver, 0.0, recs, buf, min_buf_idx=1, relabel_mode="directional", confirm_label=0)
        self.assertEqual(st0["revoked"], 2)
        self.assertEqual(st0["revoked_eps"], [1, 2])
        self.assertEqual(buf.rewards[buf.terminal_index(b_auto_fp)].item(), 0.0)
        self.assertEqual(buf.rewards[buf.terminal_index(b_intv_fp)].item(), 0.0)
        self.assertEqual(buf.rewards[buf.terminal_index(b_conf_tp)].item(), 1.0)

        # 2) confirm_label == 1 NEVER revokes existing 1->0 even if ver predicts 0
        buf2, frame2 = _make_buf(n_demo=1, n_online=2, horizon=2)
        b_keep = buf2.append([frame2] * 3, np.ones((2, 1), dtype=np.float32), 1.0)
        b_rest = buf2.append([frame2] * 3, np.zeros((2, 1), dtype=np.float32), 0.0)
        recs2 = [
            OnlineEpisodeRecord(1, b_keep, e2, 1.0, 1, 1, 1, "accept_pos", intervened=False),
            OnlineEpisodeRecord(2, b_rest, e0, 1.0, 1, 0, 0, "blocked_novel", intervened=True),
        ]
        st1 = relabel_online_replay(ver, 0.0, recs2, buf2, min_buf_idx=1, relabel_mode="directional", confirm_label=1)
        self.assertEqual(st1["revoked"], 0)
        self.assertEqual(st1["restored"], 1)
        self.assertEqual(buf2.rewards[buf2.terminal_index(b_keep)].item(), 1.0)
        self.assertEqual(buf2.rewards[buf2.terminal_index(b_rest)].item(), 1.0)

    def test_short_takeover_changes_action_pool_but_not_terminal_reward(self):
        ver = _fit_simple_verifier(17)
        buf, frame = _make_buf(n_demo=1, n_online=2, horizon=4)
        neg = np.eye(6, dtype=np.float32)[1]
        records = []
        for ep, steps in enumerate(([1], []), start=1):
            idx = buf.append([frame] * 5, np.ones((4, 1), dtype=np.float32), 1.0)
            records.append(OnlineEpisodeRecord(ep, idx, neg, 1.0, 1, 1, 1, "raw", intervened=bool(steps)))
        demos, online = v.pools(buf, n_demo=1, interventions=[[1], []])
        self.assertEqual(demos.ids.tolist(), [0, 1, 2, 3, 5])
        stats = relabel_online_replay(ver, 0.0, records, buf, min_buf_idx=1)
        self.assertEqual(stats["revoked_eps"], [1, 2])
        self.assertEqual(online.fetch(np.array([3, 7]))["reward"].tolist(), [0.0, 0.0])
        self.assertEqual(demos.fetch(np.array([3, 4]))["reward"].tolist(), [1.0, 0.0])

    def test_error_risk_gated_silent_on_low_risk_and_fires_on_high_risk_with_cooldown(self):
        ver = _fit_simple_verifier(23)
        e0 = _unit([1, 0, 0, 0, 0, 0])
        e1 = _unit([0, 1, 0, 0, 0, 0])
        near_pos = _unit([0.72, 0.0, 0.69, 0.0, 0.0, 0.0])
        self.assertEqual(ver.predict_online(near_pos, 1.0, 0.0)[0], 0)

        # Case 1: Low-risk window (blocked negative near e1 -> tiny p1 << 0.35)
        low_risk_recs = [
            OnlineEpisodeRecord(ep, ep + 2, e1, -1.0, 0, 0, 0, "blocked_conformal") for ep in range(1, 6)
        ] + [
            OnlineEpisodeRecord(6, 8, e1, 1.0, 1, 0, 0, "blocked_conformal"),
            *[OnlineEpisodeRecord(ep, ep + 2, e1, -1.0, 0, 0, 0, "blocked_conformal") for ep in range(7, 11)],
        ]
        ctrl_gated = BidirectionalAuditController(
            strategy="error_risk_gated", max_queries=2, window_size=5, min_gap=3, risk_threshold=0.35, seed=7
        )
        # error_risk_gated stays completely silent (zero wasted queries!)
        self.assertIsNone(ctrl_gated.select(ver, 0.0, low_risk_recs, current_ep=10))
        self.assertEqual(ctrl_gated.used, 0)

        # Meanwhile fixed-timing baselines DO fire on ep=10 even with tiny risk!
        for strat in ("bidir_random", "novelty_rank", "error_risk_rank"):
            c_fix = BidirectionalAuditController(strategy=strat, max_queries=2, window_size=5, audit_interval=5, seed=7)
            c_fix.on_episode(ep=10, prefix=5)
            sel = c_fix.select(ver, 0.0, low_risk_recs, current_ep=10)
            self.assertIsNotNone(sel, f"{strat} should query at scheduled checkpoint")
            self.assertEqual(sel[0].ep, 6)

        # Case 2: High-risk FN candidate (near_pos blocked by ver -> high p1 >= 0.35) fires immediately!
        fn_recs = list(low_risk_recs) + [
            OnlineEpisodeRecord(11, 13, near_pos, 1.0, 1, 0, 0, "blocked_novel"),
        ]
        sel_fn = ctrl_gated.select(ver, 0.0, fn_recs, current_ep=11)
        self.assertIsNotNone(sel_fn)
        chosen_fn, trig_fn, chan_fn, diag_fn = sel_fn
        self.assertEqual(chosen_fn.ep, 11)
        self.assertEqual(trig_fn, "error_risk_gated_fn")
        self.assertEqual(chan_fn, "fn")
        self.assertGreaterEqual(diag_fn["cand_error_risk"], 0.35)

        # Simulate confirmation at ep=11 and verify min_gap=3 cooldown blocks ep=12,13 and allows ep=14
        buf, frame = _make_buf(n_demo=1, n_online=15, horizon=2)
        for _ in range(15):
            buf.append([frame] * 3, np.zeros((2, 1), dtype=np.float32), 0.0)
        ctrl_gated.confirm_and_relabel(
            11, ver, 0.0, [chosen_fn], chosen_fn, trig_fn, chan_fn, diag_fn, 1, buf, min_buf_idx=1
        )
        self.assertFalse(ctrl_gated.can_query(12))
        self.assertFalse(ctrl_gated.can_query(13))
        self.assertTrue(ctrl_gated.can_query(14))

        # Case 3: High-risk FP candidate on a cold verifier (OOD e2 accepted by raw VLM -> high p0 >= 0.35)
        ver_cold = DualSpeedCoVeR.make_calibrated(radius=0.15, audit_probability=0.10, seed=23, hard_weight=2.0)
        rng_c = np.random.default_rng(23)
        for _ in range(4):
            ver_cold.add_label(_unit(e0 + rng_c.normal(0.0, 0.02, size=6)), 1, is_anchor=True, vlm_positive=True)
        hack_dir = _unit([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(ver_cold.predict_online(hack_dir, 1.0, 0.0)[0], 1)
        fp_recs = [
            OnlineEpisodeRecord(12, 14, e1, -1.0, 0, 0, 0, "cold_vlm"),
            OnlineEpisodeRecord(14, 16, hack_dir, 1.0, 1, 1, 1, "cold_vlm"),
        ]
        sel_fp = ctrl_gated.select(ver_cold, 0.0, fp_recs, current_ep=14)
        self.assertIsNotNone(sel_fp)
        self.assertEqual(sel_fp[0].ep, 14)
        self.assertEqual(sel_fp[1], "error_risk_gated_fp")
        self.assertEqual(sel_fp[2], "fp")
        self.assertGreaterEqual(sel_fp[3]["cand_error_risk"], 0.35)

    def test_resume_rejects_mismatched_protocol_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            probes_dir = out / "probes"
            probes_dir.mkdir()
            arms = ("raw_vlm", "cover_orig")
            base_kw = dict(
                task="pick_cube",
                seed=251,
                episodes=100,
                prefix=12,
                prefix_k=6,
                online_budget=8,
                window_size=10,
                audit_interval=10,
                min_gap=5,
                risk_threshold=0.35,
                relabel_mode="directional",
                probe_seeds=rbo.make_probe_seeds(24),
                progress_eps=(40, 50, 60, 70, 80, 90, 100),
                arms=arms,
                demo_count=10,
                anchor_count=5,
                updates=40,
                eval_seeds=EVAL_SEEDS,
                final_seeds=core.FINAL_SEEDS,
                cutoff=-18.9375,
                calibration_sha256="abc123",
            )
            proto = rbo.build_protocol(**base_kw)
            dest = out / "pick_cube_seed251.json"
            dest.write_text(json.dumps({"protocol": proto, "arms": {a: {} for a in arms}}))
            for a in arms:
                (probes_dir / f"pick_cube_seed251_{a}.npz").write_bytes(b"ok")

            loaded = rbo.load_or_validate_cache(dest, probes_dir, "pick_cube", 251, proto, arms, resume=True)
            self.assertIsNotNone(loaded)

            for field, new_val in [
                ("window_size", 15),
                ("audit_interval", 5),
                ("min_gap", 3),
                ("risk_threshold", 0.20),
                ("relabel_mode", "confirmed_only"),
                ("probe_seeds", rbo.make_probe_seeds(12)),
                ("arms", ("raw_vlm", "cover_orig", "error_risk_gated")),
            ]:
                mutated = rbo.build_protocol(**{**base_kw, field: new_val})
                with self.assertRaises(ValueError, msg=f"Failed to reject mismatch on {field}"):
                    rbo.load_or_validate_cache(dest, probes_dir, "pick_cube", 251, mutated, mutated["arms"], resume=True)

    def test_relabel_validates_the_entire_batch_before_writing(self):
        ver = _fit_simple_verifier()
        buf, frame = _make_buf(n_demo=1, n_online=2)
        idx = buf.append([frame] * 3, np.zeros((2, 1), dtype=np.float32), 1.0)
        e = _unit([0, 1, 0, 0, 0, 0])
        first = OnlineEpisodeRecord(1, idx, e, 1.0, 1, 1, 1, "accept", confirmed=0)
        for bad_idx in (0, idx, buf.size):
            with self.subTest(bad_idx=bad_idx):
                second = OnlineEpisodeRecord(2, bad_idx, e, 1.0, 1, 1, 1, "accept")
                with self.assertRaises(ValueError):
                    relabel_online_replay(ver, 0.0, [first, second], buf, min_buf_idx=1)
                self.assertEqual(buf.rewards[buf.terminal_index(idx)].item(), 1.0)

    def test_invalid_or_stale_confirmation_does_not_spend_a_query_or_train(self):
        ver = _fit_simple_verifier()
        before = len(ver.head.labels)
        buf, frame = _make_buf(n_demo=1, n_online=1)
        idx = buf.append([frame] * 3, np.zeros((2, 1), dtype=np.float32), 1.0)
        e = _unit([1, 0, 0, 0, 0, 0])
        ctrl = BidirectionalAuditController(max_queries=2, min_gap=1)
        rec = OnlineEpisodeRecord(1, idx, e, 1.0, 1, 1, 1, "accept")
        demo = OnlineEpisodeRecord(0, 0, e, 1.0, 1, 1, 1, "demo")

        def submit(records, label, ep=1):
            return ctrl.confirm_and_relabel(ep, ver, 0.0, records, rec, "gate", "fp", {},
                                            label, buf, min_buf_idx=1)

        for records, label in (([rec], 0.5), ([rec], 2), ([], 0), ([rec, demo], 0)):
            with self.subTest(n=len(records), label=label):
                with self.assertRaises(ValueError):
                    submit(records, label)
                self.assertEqual((ctrl.used, ctrl.events, rec.confirmed), (0, [], None))
                self.assertEqual(len(ver.head.labels), before)
                self.assertEqual(buf.rewards[buf.terminal_index(idx)].item(), 1.0)

        submit([rec], 0)
        with self.assertRaises(ValueError):
            submit([rec], 1, ep=2)
        self.assertEqual((ctrl.used, len(ctrl.events), rec.confirmed), (1, 1, 0))
        self.assertEqual(len(ver.head.labels), before + 1)
        self.assertEqual(buf.rewards[buf.terminal_index(idx)].item(), 0.0)

    def test_retroactive_relabel_preserves_confirmed_and_updates_both_pools(self):
        ver = _fit_simple_verifier(53)
        e0 = _unit([1, 0, 0, 0, 0, 0])
        e1 = _unit([0, 1, 0, 0, 0, 0])
        buf, frame = _make_buf(n_demo=1, n_online=2, horizon=2)
        b1 = buf.append([frame] * 3, np.ones((2, 1), dtype=np.float32), 1.0)
        b2 = buf.append([frame] * 3, np.zeros((2, 1), dtype=np.float32), 0.0)
        recs = [
            OnlineEpisodeRecord(1, b1, e1, 1.0, 1, 1, 1, "accept_pos", confirmed=None),
            OnlineEpisodeRecord(2, b2, e0, 1.0, 1, 0, 1, "accept_pos", confirmed=0),
        ]
        with self.assertRaises(ValueError):
            relabel_online_replay(ver, 0.0, [OnlineEpisodeRecord(0, 0, e1, -1.0, 0, 1, 1, "demo")], buf, min_buf_idx=1)

        stats = relabel_online_replay(ver, 0.0, recs, buf, min_buf_idx=1, relabel_mode="directional", confirm_label=0)
        self.assertEqual(stats["revoked"], 1)
        self.assertEqual(stats["restored"], 0)
        self.assertEqual(buf.rewards[buf.terminal_index(b2)].item(), 0.0)
        de, on = v.pools(buf, n_demo=1, interventions=[[1], []])
        self.assertEqual(de.fetch(np.array([2]))["reward"].item(), 0.0)
        self.assertEqual(on.fetch(np.array([1]))["reward"].item(), 0.0)
        self.assertEqual(buf.rewards[buf.terminal_index(0)].item(), 1.0)

    def test_explicit_autonomous_only_control_filters_before_windowing(self):
        """Adding or modifying scripted-intervention episodes must not alter autonomous risk or ranking."""
        ver = _fit_simple_verifier(61)
        e0 = _unit([1, 0, 0, 0, 0, 0])
        e1 = _unit([0, 1, 0, 0, 0, 0])
        e2 = _unit([0, 0, 1, 0, 0, 0])
        border_fn = _unit([0.65, 0.0, 0.76, 0.0, 0.0, 0.0])

        auto_recs = [
            OnlineEpisodeRecord(2, 10, e1, -1.0, 0, 0, 0, "blocked_conformal", intervened=False),
            OnlineEpisodeRecord(4, 11, e1, -1.0, 0, 0, 0, "blocked_conformal", intervened=False),
            OnlineEpisodeRecord(6, 12, e1, -1.0, 0, 0, 0, "blocked_conformal", intervened=False),
            OnlineEpisodeRecord(8, 13, e0, 1.0, 1, 1, 1, "accept_pos", intervened=False),
            OnlineEpisodeRecord(10, 14, border_fn, 1.0, 1, 0, 0, "blocked_novel", intervened=False),
            OnlineEpisodeRecord(12, 15, e2, 1.0, 1, 0, 0, "blocked_novel", intervened=False),
        ]
        interleaved = [
            OnlineEpisodeRecord(1, 20, e0, 2.0, 1, 1, 1, "accept_pos", intervened=True),
            auto_recs[0],
            OnlineEpisodeRecord(3, 21, e0, 2.0, 1, 1, 1, "accept_pos", intervened=True),
            auto_recs[1],
            OnlineEpisodeRecord(5, 22, e0, 2.0, 1, 1, 1, "accept_pos", intervened=True),
            auto_recs[2],
            OnlineEpisodeRecord(7, 23, e2, 2.0, 1, 0, 0, "blocked_novel", intervened=True),
            auto_recs[3],
            OnlineEpisodeRecord(9, 24, e0, 2.0, 1, 1, 1, "accept_pos", intervened=True),
            auto_recs[4],
            OnlineEpisodeRecord(11, 25, e0, 2.0, 1, 1, 1, "accept_pos", intervened=True),
            auto_recs[5],
        ]

        for strat in ("bidir_random", "novelty_rank", "error_risk_rank", "error_risk_gated"):
            c_a = BidirectionalAuditController(
                strategy=strat, max_queries=2, window_size=3, audit_interval=3, min_gap=1, risk_threshold=0.0, seed=99, include_intervened=False
            )
            c_b = BidirectionalAuditController(
                strategy=strat, max_queries=2, window_size=3, audit_interval=3, min_gap=1, risk_threshold=0.0, seed=99, include_intervened=False
            )
            c_a.on_episode(ep=12, prefix=6)
            c_b.on_episode(ep=12, prefix=6)
            res_a = c_a.select(ver, 0.0, auto_recs, current_ep=12)
            res_b = c_b.select(ver, 0.0, interleaved, current_ep=12)
            self.assertIsNotNone(res_a)
            self.assertIsNotNone(res_b)
            self.assertEqual(res_a[0].ep, res_b[0].ep)
            self.assertEqual(res_a[1], res_b[1])
            self.assertEqual(res_a[2], res_b[2])
            for k in ("cand_error_risk", "cand_p1", "cand_p0", "novelty"):
                self.assertAlmostEqual(res_a[3][k], res_b[3][k], places=12, msg=f"Intervention leak on {strat}.{k}")

    def test_error_risk_rank_picks_highest_error_risk_over_unified_pool(self):
        ver = _fit_simple_verifier(67)
        e0 = _unit([1, 0, 0, 0, 0, 0])
        e1 = _unit([0, 1, 0, 0, 0, 0])
        near_pos = _unit([0.72, 0.0, 0.69, 0.0, 0.0, 0.0])
        far_ood = _unit([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(ver.predict_online(near_pos, 1.0, 0.0)[0], 0)
        self.assertEqual(ver.predict_online(far_ood, 1.0, 0.0)[0], 0)

        recs = [
            OnlineEpisodeRecord(1, 10, e1, -1.0, 0, 0, 0, "blocked_conformal"),
            OnlineEpisodeRecord(2, 11, e1, -1.0, 0, 0, 0, "blocked_conformal"),
            OnlineEpisodeRecord(3, 12, e1, -1.0, 0, 0, 0, "blocked_conformal"),
            OnlineEpisodeRecord(4, 13, e0, 1.0, 1, 1, 1, "accept_pos"),
            OnlineEpisodeRecord(5, 14, near_pos, 1.0, 1, 0, 0, "blocked_novel"),
            OnlineEpisodeRecord(6, 15, far_ood, 1.0, 1, 0, 0, "blocked_novel"),
        ]
        c_nov = BidirectionalAuditController(strategy="novelty_rank", max_queries=2, window_size=3, audit_interval=3, seed=5)
        c_err = BidirectionalAuditController(strategy="error_risk_rank", max_queries=2, window_size=3, audit_interval=3, seed=5)
        c_nov.on_episode(ep=6, prefix=3)
        c_err.on_episode(ep=6, prefix=3)
        sel_nov = c_nov.select(ver, 0.0, recs, current_ep=6)
        sel_err = c_err.select(ver, 0.0, recs, current_ep=6)
        self.assertEqual(sel_nov[0].ep, 6)
        self.assertEqual(sel_err[0].ep, 5)
        self.assertEqual(sel_err[1], "error_risk_fn")

    def test_probe_seeds_disjoint_from_train_eval_final_cal_and_cpu_smoke(self):
        probe_seeds = rbo.make_probe_seeds(24)
        self.assertEqual(len(probe_seeds), 24)
        reserved = set(TRAIN_SEEDS) | set(EVAL_SEEDS) | set(core.FINAL_SEEDS) | set(CAL_SEEDS)
        self.assertFalse(set(probe_seeds) & reserved)

        class DeterministicMockScorer:
            def score_and_feature(self, clip, *, instruction="", feature_mode="visual", two_view=True):
                arr = np.asarray(clip, dtype=np.float32) / 255.0
                last = arr[-1]
                means = (
                    [float(last[:64, :128, c].mean()) for c in range(3)]
                    + [float(last[64:, :128, c].mean()) for c in range(3)]
                    + [float(last[:64, 128:, c].mean()) for c in range(3)]
                    + [float(last[64:, 128:, c].mean()) for c in range(3)]
                    + [float(np.abs(arr[-1] - arr[0]).mean()), float(arr[-1].std()), float(arr[0].mean()), 1.0]
                )
                return float(0.25 + (float(last.mean()) - 0.35)), _unit(means)

        smoke_arms = ("bidir_random", "novelty_rank", "error_risk_rank", "error_risk_gated")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            probes_dir = out / "probes"
            doc = rbo.run_seed(
                "pick_cube",
                seed=251,
                device=torch.device("cpu"),
                scorer=DeterministicMockScorer(),
                probes_dir=probes_dir,
                episodes=16,
                prefix=6,
                prefix_k=4,
                online_budget=2,
                window_size=5,
                audit_interval=5,
                min_gap=2,
                risk_threshold=0.35,
                relabel_mode="directional",
                probe_starts=3,
                arms=smoke_arms,
                demo_count=2,
                anchor_count=3,
                updates=2,
                eval_seeds=(501, 502),
                final_seeds=(8301, 8302),
                cutoff_override=0.0,
            )
            self.assertEqual(set(doc["arms"].keys()), set(smoke_arms))
            self.assertIn("protocol", doc)
            for arm in smoke_arms:
                a = doc["arms"][arm]
                self.assertEqual(a["prefix_queries"], 4)
                self.assertLessEqual(a["online_queries"], 2)
                self.assertIsNotNone(a["probe_all_ver_metrics"])
                self.assertEqual(a["probe_final_success"]["n"], 3)
                self.assertTrue((probes_dir / f"pick_cube_seed251_{arm}.npz").is_file())
                for ev in a["query_events"]:
                    logged = a["log"][ev["queried_ep"] - 1]
                    self.assertEqual(ev["intervened"], bool(logged["interventions"]))

            summary = rbo.summarize_runs([doc])
            rbo.write_readme(out, summary)
            self.assertTrue((out / "README.md").is_file())
            txt = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("error_risk_gated", txt)
            self.assertIn("全探针自主 Recall / FPR", txt)
            json.dumps(summary)

    def test_future_only_relabel_updates_verifier_without_modifying_replay(self):
        ver = _fit_simple_verifier(71)
        e1 = _unit([0, 1, 0, 0, 0, 0])
        buf, frame = _make_buf(n_demo=1, n_online=2, horizon=2)
        b_conf = buf.append([frame] * 3, np.ones((2, 1), dtype=np.float32), 1.0)
        b_un = buf.append([frame] * 3, np.ones((2, 1), dtype=np.float32), 1.0)
        recs = [
            OnlineEpisodeRecord(1, b_conf, e1, 1.0, 1, 1, 1, "accept_pos", confirmed=0),
            OnlineEpisodeRecord(2, b_un, e1, 1.0, 1, 1, 1, "accept_pos", confirmed=None),
        ]
        st = relabel_online_replay(ver, 0.0, recs, buf, min_buf_idx=1, relabel_mode="future_only", confirm_label=0)
        self.assertEqual(st, {"revoked": 0, "restored": 0, "revoked_eps": [], "restored_eps": []})
        self.assertEqual(buf.rewards[buf.terminal_index(b_conf)].item(), 1.0)
        self.assertEqual(buf.rewards[buf.terminal_index(b_un)].item(), 1.0)

        # Confirm via controller with relabel_mode='future_only': updates ver, spends 1 query, zero buffer writes.
        before_n = len(ver.head.labels)
        ctrl = BidirectionalAuditController(
            strategy="error_risk_gated", max_queries=2, min_gap=1, relabel_mode="future_only", seed=7
        )
        rec_new = OnlineEpisodeRecord(3, b_un, e1, 1.0, 1, 1, 1, "accept_pos")
        ev = ctrl.confirm_and_relabel(
            3, ver, 0.0, [rec_new], rec_new, "error_risk_gated_fp", "fp", {}, 0, buf, min_buf_idx=1
        )
        self.assertEqual(ctrl.used, 1)
        self.assertEqual(len(ver.head.labels), before_n + 1)
        self.assertEqual(rec_new.confirmed, 0)
        self.assertEqual(ev["retro_revoked"], 0)
        self.assertEqual(ev["retro_restored"], 0)
        self.assertEqual(buf.rewards[buf.terminal_index(b_un)].item(), 1.0)

    def test_historical_relabel_ladder_prefix_and_online_smoke(self):
        self.assertEqual(rbo.prefix_relabel_mode("gated_future_only"), "keep")
        self.assertEqual(rbo.prefix_relabel_mode("gated_purge"), "purge")
        self.assertEqual(rbo.prefix_relabel_mode("gated_confirmed"), "relabel")
        self.assertEqual(rbo.prefix_relabel_mode("error_risk_gated"), "relabel")
        self.assertEqual(
            rbo.arm_config("gated_future_only", "directional"),
            {"strategy": "error_risk_gated", "relabel_mode": "future_only", "include_intervened": True},
        )
        self.assertEqual(
            rbo.arm_config("gated_purge", "directional"),
            {"strategy": "error_risk_gated", "relabel_mode": "confirmed_only", "include_intervened": True},
        )

        class DeterministicMockScorer:
            def score_and_feature(self, clip, *, instruction="", feature_mode="visual", two_view=True):
                arr = np.asarray(clip, dtype=np.float32) / 255.0
                last = arr[-1]
                means = (
                    [float(last[:64, :128, c].mean()) for c in range(3)]
                    + [float(last[64:, :128, c].mean()) for c in range(3)]
                    + [float(last[:64, 128:, c].mean()) for c in range(3)]
                    + [float(last[64:, 128:, c].mean()) for c in range(3)]
                    + [float(np.abs(arr[-1] - arr[0]).mean()), float(arr[-1].std()), float(arr[0].mean()), 1.0]
                )
                return float(0.25 + (float(last.mean()) - 0.35)), _unit(means)

        ladder = ("gated_future_only", "gated_purge", "gated_confirmed", "error_risk_gated")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            doc = rbo.run_seed(
                "pick_cube",
                seed=251,
                device=torch.device("cpu"),
                scorer=DeterministicMockScorer(),
                probes_dir=out / "probes",
                episodes=14,
                prefix=6,
                prefix_k=3,
                online_budget=2,
                window_size=5,
                audit_interval=5,
                min_gap=2,
                risk_threshold=0.0,
                relabel_mode="directional",
                probe_starts=2,
                arms=ladder,
                demo_count=2,
                anchor_count=3,
                updates=1,
                eval_seeds=(501,),
                final_seeds=(8301,),
                cutoff_override=0.0,
            )
            audited_eps = set(doc["prefix_audit_episodes"])
            fut = doc["arms"]["gated_future_only"]
            prg = doc["arms"]["gated_purge"]
            cnf = doc["arms"]["gated_confirmed"]
            ful = doc["arms"]["error_risk_gated"]

            self.assertEqual(fut["prefix_relabel_mode"], "keep")
            self.assertEqual(prg["prefix_relabel_mode"], "purge")
            self.assertEqual(cnf["prefix_relabel_mode"], "relabel")
            self.assertEqual(ful["prefix_relabel_mode"], "relabel")

            # gated_future_only: prefix stays raw VLM, zero retro edits, zero buffer modifications
            for row in fut["log"][:6]:
                self.assertEqual(row["replay_final"], row["raw"])
            self.assertEqual(sum(fut["retro_totals"].values()), 0)
            for ev in fut["query_events"]:
                self.assertFalse(ev["changed_buffer_label"])

            # Purge at the fork. Later direct confirmations may overwrite the zero.
            from experiments.visual_audit import summarize_relabel_ablation as summary
            summary.validate_runs([doc], ["pick_cube"], [251])
            later = {ev["queried_ep"]: ev["label"] for ev in prg["query_events"]}
            for row in prg["log"][:6]:
                expected = row["truth"] if row["ep"] in audited_eps else later.get(row["ep"], 0)
                self.assertEqual(row["replay_final"], expected)
            for ev in prg["query_events"]:
                self.assertTrue(set(ev["retro_revoked_eps"] + ev["retro_restored_eps"]) <= {ev["queried_ep"]})

            # gated_confirmed & error_risk_gated share identical prefix_after_metrics at ep 6
            self.assertEqual(cnf["prefix_after_metrics"], ful["prefix_after_metrics"])
            for ev in cnf["query_events"]:
                self.assertTrue(set(ev["retro_revoked_eps"] + ev["retro_restored_eps"]) <= {ev["queried_ep"]})


if __name__ == "__main__":
    unittest.main()
