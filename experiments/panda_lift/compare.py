import argparse
import csv
import random
from copy import deepcopy

import gymnasium as gym
import imageio.v3 as iio
import mujoco
import numpy as np
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from lerobot.rl.buffer import ReplayBuffer

from cover.lighting_utils import apply_lighting, capture_base_lighting, fit_normal_classifier
from cover.risk_verify import OnlineFalsePositiveRisk, RiskAwareRewards
from cover.verify import VerifiedRewards
from cover.visual_features import FrozenVideoFeatures, positive_anchors
from record import GymRenderingSpec, POSITIONS
from score import ROOT, VideoScorer


DECISIONS = 5
OBS_KEY = "observation.state"
HELD_OUT_POSITIONS = tuple((x, y) for x in (0.47, 0.48, 0.49) for y in (-0.04, 0.02, 0.04))


class PilotSACAlgorithm(SACAlgorithm):
    """Use an independent target encoder as in the reported pilot."""

    def _init_critics(self, action_dim):
        super()._init_critics(action_dim)
        self.critic_target.encoder = deepcopy(self.critic_ensemble.encoder)


def move(env, target, grip_change, steps, frames=None):
    for tick in range(steps):
        xyz = np.clip(target - env.data.mocap_pos[0], -0.02, 0.02)
        env.apply_action(np.r_[xyz, [0, 0, 0], grip_change if tick == 0 else 0])
        if frames is not None and tick % 2 == 1:
            frames.append(np.concatenate(env.render(), axis=1))


def observe(env, phase):
    tcp_height = env.data.sensor("2f85/pinch_pos").data[2]
    gripper = env.get_gripper_pose()[0] / 255
    return {OBS_KEY: torch.tensor([[phase / DECISIONS, tcp_height * 4, gripper]], dtype=torch.float32)}


def run_rollout(
    env, position, policy, scorer, threshold, *, embed=None, use_qwen_feature=False, force_random=False, deterministic=False
):
    env.reset(seed=0)
    env.data.jnt("block").qpos[:2] = position
    mujoco.mj_forward(env.model, env.data)
    block = env.data.sensor("block_pos").data.copy()
    grasp = block + [0, 0, 0.005]
    move(env, grasp + [0, 0, 0.12], 0, 12)
    move(env, grasp, 0, 12)
    move(env, grasp, 1, 8)

    frames = [] if (scorer is not None or embed is not None or use_qwen_feature) else None
    transitions = []
    peak_lift = 0.0
    for phase in range(DECISIONS):
        state = observe(env, phase)
        if force_random:
            action = torch.rand(1, 2) * 2 - 1
        elif deterministic:
            with torch.no_grad():
                _, _, mean = policy.actor(state)
                action = mean.tanh()
        else:
            action = policy.select_action(state)
        lift, release = action[0].tolist()
        target = env.data.mocap_pos[0].copy()
        if phase < DECISIONS - 1:
            target[2] = np.clip(target[2] + 0.015 + 0.08 * lift, grasp[2], 0.25)
        grip_change = -1 if phase == DECISIONS - 1 and release > 0 else 0
        move(env, target, grip_change, 6 if phase < DECISIONS - 1 else 8, frames)
        height = float(env.data.sensor("block_pos").data[2] - block[2])
        peak_lift = max(peak_lift, height)
        transitions.append((state, action, observe(env, phase + 1)))

    success = env._is_success()
    video = np.stack(frames[-15:]) if frames is not None else None
    qwen_feature = None
    if scorer is not None and use_qwen_feature:
        score, qwen_feature = scorer.score_and_feature(video)
    else:
        score = scorer(video) if scorer is not None else None
    resnet_feature = embed(video) if embed is not None else None
    if use_qwen_feature and embed is not None:
        feature = (resnet_feature, qwen_feature)
    elif use_qwen_feature:
        feature = qwen_feature
    else:
        feature = resnet_feature
    claim = int(score > threshold) if score is not None else None
    return transitions, {
        "oracle_success": int(success),
        "vlm_score": score,
        "vlm_success": claim,
        "false_positive": int(claim and not success) if claim is not None else None,
        "dropped": int(not success and peak_lift > 0.1 and height < 0.01),
        "partial_lift": int(not success and 0.01 < height <= 0.1),
        "final_lift_cm": height * 100,
    }, feature


def evaluate(
    env, policy, scorer, threshold, episode, writer, embed, verifier, risk, hard_risk,
    *, positions=POSITIONS, first_position_id=0, classifier=None, use_qwen_feature=False,
):
    with torch.random.fork_rng(devices=[]):
        for position_id, position in enumerate(positions, start=first_position_id):
            _, outcomes, feature = run_rollout(
                env, position, policy, scorer, threshold, embed=embed, use_qwen_feature=use_qwen_feature, deterministic=True
            )
            if classifier is not None and feature is not None:
                outcomes["corrected_reward"] = int(classifier.predict_proba(feature) >= 0.5)
            elif risk is not None:
                provisional, _, _ = verifier.propose(feature, outcomes["vlm_score"], risk.threshold)
                outcomes["corrected_reward"] = risk.safe_release(provisional, None) if hard_risk else provisional
            elif verifier is not None:
                outcomes["corrected_reward"], _ = verifier.decision(feature, outcomes["vlm_success"])
            writer.writerow({"episode": episode, "position_id": position_id, **outcomes})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("oracle", "vlm", "classifier", "verify", "verify_relabel", "risk"))
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--query-start", type=int, default=0)
    parser.add_argument("--audit-probability", type=float, help="Random audit floor (default: 0.10 for risk, 0.15 for verify arms)")
    parser.add_argument("--disable-msaa", action="store_true", help="Disable offscreen multisampling to avoid NVIDIA EGL shadow flicker")
    parser.add_argument("--held-out-eval", action="store_true", help="At the final checkpoint, evaluate nine held-out positions using oracle labels")
    parser.add_argument("--risk-target", type=float, default=0.05)
    parser.add_argument("--history-interval", type=int, default=10)
    parser.add_argument("--hard-risk", action="store_true")
    parser.add_argument("--feature-backbone", choices=("resnet10", "qwen_vl"), default="resnet10")
    parser.add_argument("--gray-width", type=float, default=0.25)
    parser.add_argument("--fn-step", type=float, default=0.0)
    parser.add_argument("--lighting-shift", choices=("none", "dim_cool", "bright_warm", "side_shadow", "jitter"), default="none")
    parser.add_argument("--lighting-shift-episode", type=int, default=40)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.arm not in ("oracle", "classifier") and args.threshold is None:
        parser.error("the VLM arm requires a threshold fixed before training")
    if args.hard_risk and args.arm != "risk":
        parser.error("the hard gate requires the risk arm")
    if args.audit_probability is None:
        args.audit_probability = 0.10 if args.arm == "risk" else 0.15
    if not (0 < args.audit_probability <= 1 and 0 < args.risk_target < 1):
        parser.error("the audit probability must be positive and the risk target must be between 0 and 1")

    torch.set_num_threads(4)
    scorer = VideoScorer(torch.device(args.device)) if (args.arm not in ("oracle", "classifier") and args.threshold is not None) else None
    use_qwen_feature = args.feature_backbone == "qwen_vl" and scorer is not None
    embed = verifier = risk = classifier = None
    if args.arm == "classifier":
        embed = FrozenVideoFeatures()
    elif args.arm.startswith("verify") or args.arm == "risk":
        if use_qwen_feature:
            with (ROOT / "clips.csv").open(newline="") as file:
                anchors = np.stack([
                    scorer.score_and_feature(iio.imread(ROOT / row["clip"], index=None))[1]
                    for row in csv.DictReader(file)
                    if row["case"] == "held"
                ])
        else:
            embed = FrozenVideoFeatures()
            anchors = np.stack(positive_anchors(ROOT, embed))
        distances = np.maximum(0.0, 1 - anchors @ anchors.T)
        np.fill_diagonal(distances, np.inf)
        radius = float(np.median(np.min(distances, axis=1)) / 2)
        if args.arm == "risk":
            verifier = RiskAwareRewards(radius, args.audit_probability, gray_width=args.gray_width)
            risk = OnlineFalsePositiveRisk(
                args.threshold, target=args.risk_target, step=0.1, audit_floor=args.audit_probability, fn_step=args.fn_step
            )
        else:
            verifier = VerifiedRewards(radius=radius, audit_probability=args.audit_probability)
        for anchor in anchors:
            verifier.add_label(anchor, 1)
        print(f"Verifier ({args.feature_backbone}) radius {radius:.5f} from {len(anchors)} known positive anchors", flush=True)
    torch.manual_seed(args.seed)
    schedule = random.Random(args.seed)
    audit_random = random.Random(args.seed + 10_000)
    policy_config = GaussianActorConfig(
        input_features={OBS_KEY: PolicyFeature(FeatureType.STATE, (3,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        device="cpu",
        latent_dim=32,
    )
    policy = GaussianActorPolicy(policy_config)
    with torch.no_grad():
        policy.actor.mean_layer.weight.zero_()
        policy.actor.mean_layer.bias.zero_()
    sac_config = SACAlgorithmConfig.from_policy_config(policy_config)
    sac_config.discount = 0.95
    sac_config.utd_ratio = 1
    sac_config.temperature_init = 0.01
    sac_config.use_backup_entropy = False
    learner = PilotSACAlgorithm(policy, sac_config)
    learner.make_optimizers_and_scheduler()
    replay = ReplayBuffer(capacity=max(5000, args.episodes * DECISIONS), device="cpu", use_drq=False)
    batches = replay.get_iterator(batch_size=64, async_prefetch=False)
    suffix = f"_start{args.query_start}" if args.query_start else ""
    if args.hard_risk:
        suffix += "_hard"
    if args.tag:
        suffix += f"_{args.tag}"
    output = ROOT / f"{args.arm}_{args.seed}{suffix}.csv"
    eval_output = ROOT / f"{args.arm}_{args.seed}{suffix}_eval.csv"
    outcome_fields = [
        "oracle_success", "vlm_score", "vlm_success", "false_positive", "dropped", "partial_lift", "final_lift_cm"
    ]
    audit_fields = [
        "provisional_reward", "query_probability", "query_label", "relabeled_1_to_0", "relabeled_0_to_1",
        "issued_false_positive", "issued_false_negative", "buffer_positive", "buffer_false_positive",
        "threshold", "query_kind", "historical_episode", "historical_label", "risk_weighted_false",
        "risk_unsupported", "risk_upper", "withheld_by_gate",
    ]
    terminal_truth = []

    render_spec = GymRenderingSpec(height=192, width=192)
    with (
        gym.make("gym_hil/PandaPickCubeBase-v0", render_spec=render_spec) as wrapper,
        output.open("w", newline="") as handle,
        eval_output.open("w", newline="") as eval_handle,
    ):
        if args.disable_msaa:
            env = wrapper.unwrapped
            env._viewer.close()
            env.model.vis.quality.offsamples = 0
            env._viewer = mujoco.Renderer(env.model, height=render_spec.height, width=render_spec.width)
        base_lighting = capture_base_lighting(wrapper.unwrapped.model)
        if args.arm == "classifier":
            classifier, acc, n_clips = fit_normal_classifier(
                ROOT, wrapper.unwrapped, base_lighting, run_rollout, POSITIONS, embed
            )
            print(f"StaticResNetClassifier fitted on {n_clips} normal rollouts/clips (acc={acc:.3f})", flush=True)
        light_rng = np.random.default_rng(args.seed + 50_000)
        apply_lighting(wrapper.unwrapped.model, base_lighting, "jitter" if args.lighting_shift == "jitter" else "normal", rng=light_rng)
        writer = csv.DictWriter(handle, lineterminator="\n", fieldnames=["episode", "position_id", "reward", *outcome_fields, *audit_fields])
        writer.writeheader()
        eval_writer = csv.DictWriter(eval_handle, lineterminator="\n", fieldnames=["episode", "position_id", *outcome_fields, "corrected_reward"])
        eval_writer.writeheader()
        evaluate(wrapper.unwrapped, policy, scorer, args.threshold, 0, eval_writer, embed, verifier, risk, args.hard_risk, classifier=classifier, use_qwen_feature=use_qwen_feature)
        for episode in range(args.episodes):
            if args.lighting_shift == "jitter":
                apply_lighting(wrapper.unwrapped.model, base_lighting, "jitter", rng=light_rng)
            elif args.lighting_shift != "none" and episode >= args.lighting_shift_episode:
                apply_lighting(wrapper.unwrapped.model, base_lighting, args.lighting_shift)
            else:
                apply_lighting(wrapper.unwrapped.model, base_lighting, "normal")
            position_id = schedule.randrange(len(POSITIONS))
            transitions, outcomes, feature = run_rollout(
                wrapper.unwrapped, POSITIONS[position_id], policy, scorer, args.threshold,
                embed=embed, use_qwen_feature=use_qwen_feature, force_random=episode < 12,
            )
            if args.arm == "oracle":
                reward = outcomes["oracle_success"]
            elif args.arm == "classifier":
                reward = int(classifier.predict_proba(feature) >= 0.5)
            else:
                reward = outcomes["vlm_success"]
            provisional_reward = reward
            query_probability = 0.0
            query_label = None
            query_kind = ""
            historical_episode = historical_label = None
            revoked = restored = 0
            threshold = args.threshold if risk is None else risk.threshold
            vlm_positive = outcomes["vlm_success"]
            withheld = 0
            if risk is not None:
                score = outcomes["vlm_score"]
                vlm_positive = score > threshold
                critic_high = False
                if args.fn_step > 0.0 and episode >= 20:
                    with torch.no_grad():
                        q_term = float(
                            learner._critic_forward(transitions[-1][0], transitions[-1][1], use_target=True)
                            .mean()
                            .item()
                        )
                    critic_high = q_term >= 0.40
                provisional_reward, query_probability, scheduled_kind = verifier.propose(
                    feature, score, threshold, critic_high=critic_high
                )
                feedback_enabled = episode >= args.query_start
                if not feedback_enabled:
                    query_probability = 0.0
                if audit_random.random() < query_probability:
                    query_label = outcomes["oracle_success"]
                    query_kind = scheduled_kind
                    verifier.add_label(feature, query_label)
                elif feedback_enabled and args.history_interval > 0 and (episode - args.query_start) % args.history_interval == 0:
                    record = verifier.history_candidate(replay)
                    if record is not None:
                        historical_episode = record.index // DECISIONS
                        historical_label = terminal_truth[historical_episode]
                        verifier.confirm_history(record, historical_label)

                reward = provisional_reward if query_label is None else query_label
                if args.hard_risk:
                    gated_reward = risk.safe_release(provisional_reward, query_label)
                    withheld = reward - gated_reward
                    reward = gated_reward
                risk.observe(accepted=provisional_reward, probability=query_probability, label=query_label, issued=reward)
                if query_label is not None or historical_label is not None:
                    revoked, restored = verifier.relabel(replay)
            elif verifier is not None:
                provisional_reward, query_probability = verifier.decision(feature, outcomes["vlm_success"])
                if episode < args.query_start:
                    query_probability = 0.0
                reward = provisional_reward
                if audit_random.random() < query_probability:
                    query_label = outcomes["oracle_success"]
                    verifier.add_label(feature, query_label)
                    reward = query_label
                    if args.arm == "verify_relabel":
                        revoked, restored = verifier.relabel(replay)

            terminal_index = replay.position + DECISIONS - 1
            for step, (state, action, next_state) in enumerate(transitions):
                done = step == DECISIONS - 1
                replay.add(state, action, float(reward * done), next_state, done, False)
            if args.arm in ("verify_relabel", "risk"):
                verifier.remember(terminal_index, feature, vlm_positive, query_label)
            if episode >= 12:
                for _ in range(8):
                    learner.update(batches)

            # Oracle labels outside the query branch are read only for evaluation metrics.
            truth = outcomes["oracle_success"]
            terminal_truth.append(truth)
            terminal_rewards = replay.rewards[DECISIONS - 1 : replay.size : DECISIONS].numpy()
            row = {
                "episode": episode, "position_id": position_id, "reward": reward, **outcomes,
                "provisional_reward": provisional_reward, "query_probability": query_probability,
                "query_label": query_label, "relabeled_1_to_0": revoked, "relabeled_0_to_1": restored,
                "issued_false_positive": reward * (1 - truth), "issued_false_negative": (1 - reward) * truth,
                "buffer_positive": int(terminal_rewards.sum()),
                "buffer_false_positive": int(terminal_rewards @ (1 - np.asarray(terminal_truth))),
                "threshold": threshold, "query_kind": query_kind, "historical_episode": historical_episode,
                "historical_label": historical_label, "withheld_by_gate": withheld,
                "risk_weighted_false": None if risk is None else risk.weighted_false,
                "risk_unsupported": None if risk is None else risk.unsupported,
                "risk_upper": None if risk is None else risk.issued_upper(),
            }
            writer.writerow(row)
            handle.flush()
            if (episode + 1) % 10 == 0:
                print(args.arm, episode + 1, row, flush=True)
            if (episode + 1) % 20 == 0:
                evaluate(
                    wrapper.unwrapped, policy, scorer, args.threshold, episode + 1,
                    eval_writer, embed, verifier, risk, args.hard_risk, classifier=classifier,
                    use_qwen_feature=use_qwen_feature,
                )
                eval_handle.flush()

        if args.held_out_eval:
            if args.lighting_shift != "none":
                apply_lighting(wrapper.unwrapped.model, base_lighting, args.lighting_shift, rng=light_rng)
            evaluate(
                wrapper.unwrapped, policy, None, None, args.episodes, eval_writer, None, None, None, False,
                positions=HELD_OUT_POSITIONS, first_position_id=len(POSITIONS),
            )


if __name__ == "__main__":
    main()
