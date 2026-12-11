from copy import deepcopy
import unittest

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.buffer import ReplayBuffer

from cover.conformal_purify import ConformalPurifier
from cover.online_head_verify import DualSpeedCoVeR
from cover.rl_sac import MultiStepSAC


def _unit(vec):
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _dummy_sac():
    torch.manual_seed(0)
    cfg = GaussianActorConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (4,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        device="cpu",
        latent_dim=16,
    )
    pol = GaussianActorPolicy(cfg)
    sac = SACAlgorithmConfig.from_policy_config(cfg)
    sac.critic_lr = 3e-2
    sac.discount = 0.95
    sac.critic_target_update_weight = 0.01
    sac.use_backup_entropy = False
    lrn = MultiStepSAC(pol, sac)
    lrn.make_optimizers_and_scheduler()
    return lrn


class ConformalPurifierTest(unittest.TestCase):
    def test_conformal_threshold_and_epistemic_weights_with_reverse_unlearning(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=0)
        purifier = ConformalPurifier(verifier, replay_capacity=64, alpha=0.05, epistemic_kappa=2.0, unlearn_passes=2, seed=0)
        replay = ReplayBuffer(capacity=64, device="cpu", use_drq=False)
        demo_buf = ReplayBuffer(capacity=16, device="cpu", use_drq=False)

        pos = _unit([1.0, 0.0, 0.0, 0.0])
        neg1 = _unit([0.0, 1.0, 0.0, 0.0])
        neg2 = _unit([0.0, 0.0, 1.0, 0.0])
        fake_true_1 = _unit([0.7, 0.7, 0.0, 0.0])
        fake_true_2 = _unit([0.6, 0.0, 0.8, 0.0])
        uncertain_pos = _unit([0.65, 0.0, 0.0, 0.76])

        verifier.add_label(pos, 1)
        verifier.add_label(neg1, 0)
        verifier.add_label(neg2, 0)

        obs = {"observation.state": torch.ones(1, 4)}
        act = torch.zeros(1, 2)
        for _ in range(4):
            demo_buf.add(obs, act, 1.0, obs, True, False)

        # Trajectory 1 (len 4, indices 0..3) and Trajectory 2 (len 3, indices 4..6) are both fake positives;
        # Trajectory 3 (len 3, indices 7..9) is a confirmed positive.
        for t in range(4):
            replay.add(obs, act, 1.0 if t == 3 else 0.0, obs, t == 3, False)
        purifier.remember_trajectory(1, 0, 3, fake_true_1, True, None, 1.0)

        for t in range(3):
            replay.add(obs, act, 1.0 if t == 2 else 0.0, obs, t == 2, False)
        purifier.remember_trajectory(2, 4, 6, fake_true_2, True, None, 1.0)

        for t in range(3):
            replay.add(obs, act, 1.0 if t == 2 else 0.0, obs, t == 2, False)
        purifier.remember_trajectory(3, 7, 9, uncertain_pos, True, 1, 1.0)

        # Confirmed trajectory must receive td_weight = 1.0, unconfirmed receives reduced weight
        self.assertEqual(float(purifier.td_weights[7]), 1.0)
        self.assertLess(float(purifier.td_weights[0]), 0.85)

        # Hard negatives flip fake_true_1/2 -> purify queues depth layers across both revoked trajectories
        verifier.add_label(fake_true_1, 0, hard=True)
        verifier.add_label(fake_true_2, 0, hard=True)
        q_conf = purifier.conformal_threshold()
        self.assertGreaterEqual(q_conf, 0.0)

        revoked, _, queued = purifier.purify_replay(replay, queue_mode="reverse")
        self.assertEqual(revoked, 2)
        self.assertEqual(queued, 14)  # (4 + 3) steps * 2 passes
        self.assertEqual(replay.rewards[3].item(), 0.0)
        self.assertEqual(replay.rewards[6].item(), 0.0)

        expected_layers = [
            [3, 6],
            [2, 5],
            [1, 4],
            [0],
            [3, 6],
            [2, 5],
            [1, 4],
            [0],
        ]
        self.assertEqual([list(arr) for arr, _ in purifier.reverse_stage_queue], expected_layers)
        self.assertTrue(all(flag for _, flag in purifier.reverse_stage_queue))

        # First batch pops only depth 0 ([3, 6]) with fresh_target_mask=1 on revoked rows and 0 on demo/online
        batch = purifier.sample_batch(replay, demo_buf, batch_size=8)
        self.assertEqual(batch["reward"].shape, (8,))
        self.assertEqual(batch["td_weight"].shape, (8,))
        self.assertEqual(batch["fresh_target_mask"].shape, (8,))
        self.assertTrue(torch.allclose(batch["td_weight"][:2], torch.full((2,), purifier.unlearn_weight)))
        self.assertTrue(torch.allclose(batch["fresh_target_mask"][:2], torch.ones(2)))
        self.assertTrue(torch.allclose(batch["fresh_target_mask"][2:], torch.zeros(6)))
        self.assertEqual(len(purifier.reverse_stage_queue), 7)

        # Priority mode matches exact batch count, sizes, and total queued steps with fresh_target=False
        pur_pri = ConformalPurifier(verifier, replay_capacity=64, alpha=0.05, epistemic_kappa=2.0, unlearn_passes=2, seed=0)
        rev_recs = [purifier.trajectories[3], purifier.trajectories[6]]
        q_pri = pur_pri.enqueue_revoked_trajectories(rev_recs, mode="priority")
        self.assertEqual(q_pri, 14)
        self.assertEqual([len(arr) for arr, _ in pur_pri.reverse_stage_queue], [len(x) for x in expected_layers])
        self.assertTrue(all(not flag for _, flag in pur_pri.reverse_stage_queue))

    def test_reverse_propagation_updates_successor_target_before_predecessor(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=2)
        lrn = _dummy_sac()
        replay = ReplayBuffer(capacity=16, device="cpu", use_drq=False)
        demo_buf = ReplayBuffer(capacity=16, device="cpu", use_drq=False)

        # Synthetic 4-step chain s0 -> s1 -> s2 -> s3 -> s4 (terminal r=1 initially)
        eye4 = torch.eye(4)
        states = [eye4[i : i + 1] * 2.0 for i in range(4)]
        s_term = torch.full((1, 4), -1.0)
        act = torch.zeros(1, 2)
        for i in range(4):
            nxt = s_term if i == 3 else states[i + 1]
            done = i == 3
            replay.add({"observation.state": states[i]}, act, 1.0 if done else 0.0, {"observation.state": nxt}, done, False)
            demo_buf.add({"observation.state": s_term}, act, 0.0, {"observation.state": s_term}, True, False)

        # Train until the fake terminal reward (1.0) propagates back to s0..s3
        def full_chain_iter():
            idx = torch.arange(4, dtype=torch.long)
            while True:
                yield {
                    "state": {"observation.state": replay.states["observation.state"][idx]},
                    "action": replay.actions[idx],
                    "reward": replay.rewards[idx],
                    "next_state": {"observation.state": replay.next_states["observation.state"][idx]},
                    "done": replay.dones[idx].float(),
                    "truncated": replay.truncateds[idx].float(),
                }

        # Warm-start critic & target on fake terminal reward r_3 = 1.0 until Q propagates back to s0
        lrn.config.critic_target_update_weight = 0.25
        it = full_chain_iter()
        for _ in range(70):
            lrn.update(it)
        lrn.critic_target.load_state_dict(lrn.critic_ensemble.state_dict())
        lrn.config.critic_target_update_weight = 0.01

        with torch.no_grad():
            q_init = [
                float(lrn._critic_forward({"observation.state": states[i]}, act, use_target=False).min().item())
                for i in range(4)
            ]
        self.assertGreater(q_init[0], 0.55)
        self.assertGreater(q_init[3], 0.70)

        # Revoke terminal reward r_3 = 0.0 and fork two identical learners for 4 updates (1 sweep)
        replay.rewards[3] = 0.0
        lrn_rev = deepcopy(lrn)
        lrn_pri = deepcopy(lrn)
        actor_before = {
            n: p.detach().clone()
            for n, p in lrn_rev.policy.actor.named_parameters()
            if not n.startswith("encoder.")
        }

        def make_verifier_and_purifier(seed):
            ver = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=seed)
            pur = ConformalPurifier(ver, replay_capacity=16, unlearn_passes=1, unlearn_weight=1.0, seed=seed)
            pur.remember_trajectory(1, 0, 3, _unit([1.0, 0.0, 0.0, 0.0]), True, 0, 1.0)
            return pur

        pur_rev = make_verifier_and_purifier(0)
        pur_pri = make_verifier_and_purifier(0)
        rev_recs = [pur_rev.trajectories[3]]
        pur_rev.enqueue_revoked_trajectories(rev_recs, mode="reverse", max_per_batch=1)
        pur_pri.enqueue_revoked_trajectories(rev_recs, mode="priority", max_per_batch=1)

        def make_iter(pur):
            while True:
                yield pur.sample_batch(replay, demo_buf, batch_size=4, use_epistemic_weights=False)

        it_rev = make_iter(pur_rev)
        it_pri = make_iter(pur_pri)
        for _ in range(4):
            lrn_rev.update_critic_only(it_rev)
            lrn_pri.update(it_pri)

        # Actor head stays frozen during critic-only reverse sweep and no negative Q overshoot happens
        for n, p1 in lrn_rev.policy.actor.named_parameters():
            if n in actor_before:
                self.assertTrue(torch.equal(actor_before[n], p1), f"Actor param {n} changed!")

        with torch.no_grad():
            q_rev = [
                float(lrn_rev._critic_forward({"observation.state": states[i]}, act, use_target=False).min().item())
                for i in range(4)
            ]
            q_pri = [
                float(lrn_pri._critic_forward({"observation.state": states[i]}, act, use_target=False).min().item())
                for i in range(4)
            ]
        self.assertGreaterEqual(min(q_rev), -0.05)
        self.assertLess(q_rev[0], q_pri[0])
        self.assertLess(float(np.mean(q_rev)), float(np.mean(q_pri)))

    def test_value_aware_history_prioritizes_exploited_state(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=1)
        purifier = ConformalPurifier(verifier, replay_capacity=32, seed=1)
        replay = ReplayBuffer(capacity=32, device="cpu", use_drq=False)
        lrn = _dummy_sac()

        verifier.add_label(_unit([1.0, 0.0, 0.0, 0.0]), 1)
        verifier.add_label(_unit([0.0, 1.0, 0.0, 0.0]), 0)
        verifier.add_label(_unit([0.0, 0.0, 1.0, 0.0]), 0)

        same_feat = _unit([0.7, 0.7, 0.0, 0.0])
        s_low = {"observation.state": torch.tensor([[-2.0, 0.5, -1.0, 0.5]])}
        s_high = {"observation.state": torch.tensor([[2.0, -0.5, 1.0, -0.5]])}
        a0 = torch.tensor([[0.8, 0.8]])
        # Train critic_target briefly so Q(s_high, a0) >> Q(s_low, a0)
        for p in lrn.critic_target.parameters():
            p.requires_grad_(True)
        opt = torch.optim.Adam(lrn.critic_target.parameters(), lr=1e-2)
        for _ in range(25):
            opt.zero_grad()
            q_hi = lrn._critic_forward(s_high, a0, use_target=True).mean()
            q_lo = lrn._critic_forward(s_low, a0, use_target=True).mean()
            loss = (q_hi - 5.0) ** 2 + (q_lo + 1.0) ** 2
            loss.backward()
            opt.step()
        with torch.no_grad():
            q_high = float(lrn._critic_forward(s_high, a0, use_target=True).min().item())
            q_low = float(lrn._critic_forward(s_low, a0, use_target=True).min().item())
            self.assertGreater(q_high, q_low)

        replay.add(s_low, a0, 1.0, s_low, True, False)
        purifier.remember_trajectory(1, 0, 0, same_feat, True, None, 1.0)
        replay.add(s_high, a0, 1.0, s_high, True, False)
        purifier.remember_trajectory(2, 1, 1, same_feat, True, None, 1.0)

        chosen = purifier.select_value_aware_history(replay, lrn)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.ep_id, 2)

    def test_priority_and_reverse_draw_identical_background_samples(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, seed=0)
        verifier.add_label(_unit([1.0, 0.0, 0.0, 0.0]), 1)
        verifier.add_label(_unit([0.0, 1.0, 0.0, 0.0]), 0)
        verifier.add_label(_unit([0.0, 0.0, 1.0, 0.0]), 0)

        replay_rev = ReplayBuffer(capacity=64, device="cpu", use_drq=False)
        replay_pri = ReplayBuffer(capacity=64, device="cpu", use_drq=False)
        demo_buf = ReplayBuffer(capacity=16, device="cpu", use_drq=False)
        for i in range(6):
            obs = {"observation.state": torch.full((1, 4), float(i + 1))}
            act = torch.full((1, 2), float(i))
            demo_buf.add(obs, act, 1.0, obs, True, False)

        fake = _unit([0.6, 0.8, 0.0, 0.0])
        for rbuf in (replay_rev, replay_pri):
            for t in range(3):
                obs = {"observation.state": torch.full((1, 4), float(t + 10))}
                act = torch.zeros(1, 2)
                rbuf.add(obs, act, 1.0 if t == 2 else 0.0, obs, t == 2, False)
            for t in range(4):
                obs = {"observation.state": torch.full((1, 4), float(t + 20))}
                act = torch.zeros(1, 2)
                rbuf.add(obs, act, 0.0, obs, t == 3, False)

        pur_rev = ConformalPurifier(deepcopy(verifier), replay_capacity=64, unlearn_passes=2, seed=42)
        pur_pri = ConformalPurifier(deepcopy(verifier), replay_capacity=64, unlearn_passes=2, seed=42)
        for pur in (pur_rev, pur_pri):
            pur.remember_trajectory(1, 0, 2, fake, True, 0, 1.0)
            pur.remember_trajectory(2, 3, 6, _unit([1.0, 0.0, 0.0, 0.0]), True, 1, 0.0)

        pur_rev.enqueue_revoked_trajectories([pur_rev.trajectories[2]], mode="reverse", max_per_batch=2)
        pur_pri.enqueue_revoked_trajectories([pur_pri.trajectories[2]], mode="priority", max_per_batch=2)

        for _ in range(5):
            b_rev = pur_rev.sample_batch(replay_rev, demo_buf, batch_size=6, use_epistemic_weights=False)
            b_pri = pur_pri.sample_batch(replay_pri, demo_buf, batch_size=6, use_epistemic_weights=False)
            # Background demo/online portion (trailing rows after unlearn rows) must be identical
            self.assertTrue(torch.equal(b_rev["state"]["observation.state"][2:], b_pri["state"]["observation.state"][2:]))
            self.assertTrue(torch.equal(b_rev["action"][2:], b_pri["action"][2:]))

    def test_preserve_positive_consensus_keeps_uncertain_vlm_pos_and_tracks_revoked_ids(self):
        verifier = DualSpeedCoVeR(radius=0.05, audit_probability=0.1, min_neg=2, lcb_beta=2.5, seed=3)
        purifier = ConformalPurifier(verifier, replay_capacity=32, alpha=0.05, unlearn_passes=1, seed=3)
        replay = ReplayBuffer(capacity=32, device="cpu", use_drq=False)

        pos = _unit([1.0, 0.0, 0.0, 0.0])
        neg1 = _unit([0.0, 1.0, 0.0, 0.0])
        neg2 = _unit([0.0, 0.0, 1.0, 0.0])
        neg3 = _unit([0.0, 0.7, 0.7, 0.0])
        verifier.add_label(pos, 1)
        verifier.add_label(neg1, 0)
        verifier.add_label(neg2, 0)
        verifier.add_label(neg3, 0)

        # Trajectory 1: VLM positive, mildly novel (nov_thr < nov <= 1.35*nov_thr) and LCB consensus -> preserved
        novel_pos = _unit([0.95, 0.0, 0.0, 0.31])
        # Trajectory 2: VLM positive, head-negative -> revoked under both modes
        fp_neg = _unit([0.1, 0.9, 0.4, 0.0])

        obs = {"observation.state": torch.ones(1, 4)}
        act = torch.zeros(1, 2)
        replay_strict = ReplayBuffer(capacity=32, device="cpu", use_drq=False)
        for rbuf in (replay, replay_strict):
            for _ in range(2):
                rbuf.add(obs, act, 1.0, obs, True, False)
        pur_strict = ConformalPurifier(deepcopy(verifier), replay_capacity=32, alpha=0.05, unlearn_passes=1, seed=3)
        for pur in (purifier, pur_strict):
            pur.remember_trajectory(1, 0, 0, novel_pos, True, None, 1.0)
            pur.remember_trajectory(2, 1, 1, fp_neg, True, None, 1.0)

        mean_p, std_p, nov_p = verifier.head.predict(novel_pos)
        nov_thr = verifier.effective_novelty_threshold()
        q_conf = purifier.conformal_threshold()
        self.assertGreater(mean_p, max(q_conf, 0.15))
        self.assertGreater(mean_p - 0.5 * std_p, 0.0)
        self.assertGreater(nov_p, nov_thr)
        self.assertLessEqual(nov_p, 1.35 * nov_thr)

        # Strict conformal mode revokes both novel_pos (via novelty gate) and fp_neg
        rev_strict, _, _ = pur_strict.purify_replay(replay_strict, allow_soft_restore=False, preserve_positive_consensus=False)
        self.assertEqual(rev_strict, 2)

        # Consensus preservation keeps novel_pos while still revoking fp_neg
        rev, _, _ = purifier.purify_replay(replay, allow_soft_restore=False, preserve_positive_consensus=True)
        self.assertEqual(rev, 1)
        self.assertEqual(purifier.last_revoked_end_indices, [1])
        self.assertEqual(float(replay.rewards[0].item()), 1.0)
        self.assertEqual(float(replay.rewards[1].item()), 0.0)


if __name__ == "__main__":
    unittest.main()
