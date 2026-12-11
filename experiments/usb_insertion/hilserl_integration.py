"""Exercise LeRobot's HIL-SERL actor and learner components with CoVeR in MuJoCo.

The simulation adapter supplies scripted takeover actions and oracle Y/N events.
The actor uses the upstream HIL processors. Its serialized episodes are ingested by
the upstream learner in this process so audit, buffer correction and sampling have
a deterministic order.
"""

import argparse
import csv
import json
import logging
import random
import sys
from pathlib import Path
from queue import Queue
from threading import Event
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from gym_hil import GymRenderingSpec
from lerobot.configs.types import NormalizationMode
from lerobot.envs.configs import HILSerlRobotEnvConfig
from lerobot.lerobot_types import TransitionKey
from lerobot.rl import actor as hil_actor
from lerobot.rl.buffer import ReplayBuffer
from lerobot.rl.data_sources.data_mixer import OnlineOfflineMixer
from lerobot.rl.learner import process_transitions, push_actor_policy_to_queue
from lerobot.rl.train_rl import TrainRLServerPipelineConfig
from lerobot.rl.trainer import RLTrainer
from lerobot.teleoperators.utils import TeleopEvents

from live_sac import (
    DECISIONS,
    DEPTH_MAX_MM,
    DEPTH_MIN_MM,
    LATERAL_MM,
    OBS_KEY,
    OUTCOME_FIELDS,
    audit_episode,
    evaluate,
    new_learner,
    state,
    training_schedule,
)
import cover.envs  # noqa: F401
from cover.usb_rollouts import ALIGN_TICKS, CLEARANCE_MM, INSERT_TICKS, camera_clip_frame, drive_phase


class USBActorEnv:
    """Adapt the two continuous decisions of the USB task to the HIL actor."""

    def __init__(self, env, schedule, demos, capture):
        self.env = env
        self.schedule = schedule
        self.demos = demos
        self.capture = capture
        self.episode = 0

    def observation(self, raw_obs):
        return {"agent_pos": state(raw_obs, self.phase, self.lateral)[OBS_KEY].numpy()[0]}

    def reset(self):
        # The native actor resets even after its final interaction.
        fixture = self.schedule[min(self.episode, len(self.schedule) - 1)]
        self.episode += 1
        self.phase = 0
        self.lateral = 0.0
        self.executed = []
        raw_obs, _ = self.env.reset(seed=fixture)
        self.frames = [camera_clip_frame(self.env)] if self.capture else None
        return self.observation(raw_obs), {}

    def takeover(self):
        if self.episode <= self.demos:
            return 0.0 if self.phase == 0 else depth_action(11.5)
        # A deliberate shallow takeover in the initial unverified phase checks
        # correction of an episode end that was copied into both buffers.
        if self.episode == self.demos + 1 and self.phase == 1:
            return depth_action(4.5)
        if self.episode % 8 == 0 and self.phase == 1:
            return depth_action(11.5)
        return None

    def step(self, action):
        action = float(np.asarray(action).item())
        self.executed.append(action)
        if self.phase == 0:
            self.lateral = action
            depth, ticks = CLEARANCE_MM, ALIGN_TICKS
        else:
            depth = DEPTH_MIN_MM + 0.5 * (action + 1) * (DEPTH_MAX_MM - DEPTH_MIN_MM)
            ticks = INSERT_TICKS
        obs = drive_phase(self.env, (self.lateral * LATERAL_MM, 0.0), depth, ticks, self.frames)
        self.phase += 1
        terminal = self.phase == DECISIONS
        return self.observation(obs), 0.0, terminal, False, {}


def depth_action(depth_mm):
    return 2 * (depth_mm - DEPTH_MIN_MM) / (DEPTH_MAX_MM - DEPTH_MIN_MM) - 1


class FreshOnlineOfflineMixer(OnlineOfflineMixer):
    """Draw after each round of relabeling so prefetched rewards cannot be stale."""

    def get_iterator(self, batch_size, **_kwargs):
        while True:
            yield self.sample(batch_size)


def setup_verifier(calibration, seed):
    from online_head_verify import DualSpeedCoVeR
    from risk_verify import OnlineFalsePositiveRisk

    verifier = DualSpeedCoVeR(
        calibration.radius, 0.10, gray_width=0.50, gray_probability=1.0,
        pos_margin=0.30, neg_margin=0.30, lcb_beta=1.5, novelty_threshold=0.12,
        hard_weight=2.0, seed=seed,
    )
    for feature in calibration.features:
        verifier.add_label(feature, 1)
    risk = OnlineFalsePositiveRisk(
        calibration.threshold, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10,
    )
    return verifier, risk


class LocalLearner:
    """Receive actor episodes, apply CoVeR, then advance one HIL learner."""

    def __init__(self, args, env, eval_env, writer, seed, arm, scorer, embed, calibration, static):
        self.args, self.env, self.eval_env, self.writer = args, env, eval_env, writer
        self.seed, self.arm = seed, arm
        self.scorer, self.embed, self.calibration = scorer, embed, calibration
        self.static = static
        self.policy, self.algorithm = new_learner(seed)
        for feature in ("STATE", "ENV", "ACTION"):
            self.policy.config.normalization_mapping[feature] = NormalizationMode.IDENTITY
        self.policy.config.online_steps = args.episodes * DECISIONS
        self.online = ReplayBuffer(capacity=self.policy.config.online_steps + 1, device="cpu", use_drq=False)
        self.offline = ReplayBuffer(capacity=self.policy.config.online_steps + 1, device="cpu", use_drq=False)
        mixer = FreshOnlineOfflineMixer(self.online, self.offline, online_ratio=0.5)
        self.trainer = RLTrainer(self.algorithm, mixer, batch_size=64)
        self.parameters = Queue()
        push_actor_policy_to_queue(self.parameters, self.algorithm)
        self.shutdown = Event()
        self.rng = random.Random(seed + 20_000)
        self.rows, self.truths = [], []
        self.copies = {}
        self.evaluations = [evaluate(eval_env, self.policy, seed, arm, 0, writer)]
        self.verifier = self.risk = None
        if arm in ("cover", "future_only"):
            self.verifier, self.risk = setup_verifier(calibration, seed)

    def mirror_corrections(self, audited_index, label):
        changed = 0
        if audited_index is not None:
            self.online.complementary_info["confirmed_outcome"][audited_index] = label
        for online_index, offline_index in self.copies.items():
            reward = self.online.rewards[online_index]
            if self.offline.rewards[offline_index].item() != reward.item():
                self.offline.rewards[offline_index] = reward
                changed += 1
            if audited_index == online_index:
                self.offline.complementary_info["confirmed_outcome"][offline_index] = label
        return changed

    def ingest(self, transitions, transitions_queue):
        """The native actor calls this at the end of each episode."""
        env = self.env
        ep = env.episode
        last = transitions[-1]
        assert len(transitions) == DECISIONS and last["done"]
        for tr, action in zip(transitions, env.executed, strict=True):
            assert np.isclose(tr["action"].item(), action)
            # ReplayBuffer expects the actor's executed action with a batch axis.
            tr["action"] = tr["action"].reshape(1, -1)
        takeover = [bool(tr["complementary_info"][TeleopEvents.IS_INTERVENTION.value]) for tr in transitions]
        metrics = env.env.metrics()
        truth = int(metrics["is_success"])
        term_index = self.online.position + len(transitions) - 1
        historical_label = historical_episode = score = raw = label = None
        revoked = restored = mirrored = 0
        kind = ""
        feature = None

        if ep <= self.args.demos or self.arm == "oracle":
            issued = label = truth
            kind = "scripted_demo_label" if ep <= self.args.demos else "oracle_control"
        elif self.arm == "static_classifier":
            classifier, backbone = self.static
            score = classifier.predict_proba(backbone(np.stack(env.frames)))
            issued = int(score >= 0.5)
        else:
            clip = np.stack(env.frames)
            with torch.random.fork_rng(devices=[]):
                score = self.scorer(clip)
                if self.verifier is not None:
                    feature = self.embed(clip)
            raw = issued = int(score > self.calibration.threshold)
            if self.verifier is not None and ep > self.args.audit_start:
                with torch.no_grad():
                    q = self.algorithm._critic_forward(last["state"], last["action"], use_target=True)
                    critic_high = float(q.mean()) >= 0.4
                issued, threshold, audit = audit_episode(
                    self.verifier, self.risk, self.online, feature, score, ep, truth,
                    self.truths, self.rng, 10, critic_high=critic_high,
                )
                label = audit["current_label"]
                historical_label, historical_episode = audit["historical_label"], audit["historical_episode"]
                kind = audit["query_kind"]
                revoked, restored = audit["revoked"], audit["restored"]
                audited_index = (historical_episode * DECISIONS - 1) if historical_episode is not None else None
                mirrored = self.mirror_corrections(audited_index, historical_label)

        for i, tr in enumerate(transitions):
            end = i == len(transitions) - 1
            tr["reward"] = float(issued if end else 0)
            tr["complementary_info"]["episode_id"] = ep
            tr["complementary_info"]["confirmed_outcome"] = label if end and label is not None else -1

        offline_before, online_before = len(self.offline), len(self.online)
        ACTOR_PUSH(transitions, transitions_queue)
        process_transitions(transitions_queue, self.online, self.offline, "local/scripted_usb", self.shutdown)
        assert len(self.online) == online_before + DECISIONS
        assert len(self.offline) == offline_before + sum(takeover)
        if takeover[-1]:
            self.copies[term_index] = self.offline.position - 1
        for index, copy_index in self.copies.items():
            assert self.online.rewards[index] == self.offline.rewards[copy_index]
            assert (
                self.online.complementary_info["confirmed_outcome"][index]
                == self.offline.complementary_info["confirmed_outcome"][copy_index]
            )

        if feature is not None and (self.arm == "cover" or ep > self.args.audit_start):
            vlm_threshold = threshold if ep > self.args.audit_start else self.calibration.threshold
            self.verifier.remember(term_index, feature, score > vlm_threshold, label)
        self.truths.append(truth)

        if ep >= self.args.demos:
            for _ in range(self.args.updates):
                self.trainer.training_step()
            push_actor_policy_to_queue(self.parameters, self.algorithm)

        terminals = self.online.rewards[DECISIONS - 1 : self.online.size : DECISIONS].numpy()
        replay_fp = int(terminals @ (1 - np.asarray(self.truths)))
        row = {
            "episode": ep, "terminal_index": term_index, "fixture_depth_mm": metrics["depth_mm"],
            "oracle_success": truth, "vlm_score": score, "raw_positive": raw, "issued_reward": issued,
            "issued_fp": int(issued and not truth), "takeover_steps": sum(takeover),
            "terminal_takeover": takeover[-1], "query_kind": kind, "current_label": label,
            "historical_episode": historical_episode, "historical_label": historical_label,
            "revoked": revoked, "restored": restored, "mirrored": mirrored, "replay_fp": replay_fp,
            "online_transitions": len(self.online), "offline_transitions": len(self.offline),
            "sac_updates": self.algorithm.optimization_step,
        }
        self.rows.append(row)
        if ep in (self.args.audit_start, self.args.episodes) or ep % 10 == 0:
            result = evaluate(self.eval_env, self.policy, self.seed, self.arm, ep, self.writer)
            self.evaluations.append(result)
            print(
                f"{self.arm} seed={self.seed} ep={ep} eval={result['full']}/{result['n']} "
                f"replay_fp={replay_fp} mirrored={sum(r['mirrored'] for r in self.rows)}",
                flush=True,
            )


ACTOR_PUSH = hil_actor.push_transitions_to_transport_queue
ACTOR_STEP = hil_actor.step_env_and_process_transition


def run(args, seed, arm, scorer, embed, calibration, static):
    output = args.output / f"{arm}_{seed}"
    output.mkdir()
    spec = GymRenderingSpec(width=192, height=192)
    with (
        gym.make("cover/PandaUSBInsertion-v0", render_spec=spec) as wrapper,
        gym.make("cover/PandaUSBInsertion-v0", render_spec=spec) as eval_wrapper,
        (output / "eval.csv").open("w", newline="") as eval_file,
    ):
        env = USBActorEnv(
            wrapper.unwrapped, training_schedule(seed, args.episodes), args.demos, arm != "oracle"
        )
        fields = ["seed", "arm", "episode", "reset_seed", *OUTCOME_FIELDS]
        eval_writer = csv.DictWriter(eval_file, fieldnames=fields)
        eval_writer.writeheader()
        learner = LocalLearner(
            args, env, eval_wrapper.unwrapped, eval_writer, seed, arm, scorer, embed, calibration, static
        )
        config_policy = learner.policy.config
        input_output = config_policy.input_features | config_policy.output_features
        cfg = TrainRLServerPipelineConfig(
            output_dir=output, job_name=arm, seed=seed, policy=config_policy, algorithm=learner.algorithm.config,
            env=HILSerlRobotEnvConfig(
                name="gym_hil", task="PandaUSBInsertion-v0", fps=100,
                features=input_output, features_map={key: key for key in input_output},
            ),
        )

        def operator_event(**kwargs):
            transition = kwargs["transition"]
            take = env.takeover()
            transition[TransitionKey.INFO][TeleopEvents.IS_INTERVENTION] = take is not None
            if take is not None:
                transition[TransitionKey.COMPLEMENTARY_DATA]["teleop_action"] = np.array([take], dtype=np.float32)
            return ACTOR_STEP(**kwargs)

        with (
            patch.object(hil_actor, "make_robot_env", return_value=(env, None)),
            patch.object(hil_actor, "step_env_and_process_transition", side_effect=operator_event),
            patch.object(hil_actor, "push_transitions_to_transport_queue", side_effect=learner.ingest),
        ):
            hil_actor.act_with_policy(cfg, learner.shutdown, learner.parameters, Queue(), Queue())

        rows = learner.rows
        assert len(rows) == args.episodes
        with (output / "train.csv").open("w", newline="") as train_file:
            writer = csv.DictWriter(train_file, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        online = rows[args.demos :]
        summary = {
            "seed": seed, "arm": arm, "episodes": len(rows), "scripted_demo_episodes": args.demos,
            "audit_starts_after": args.audit_start, "eval": learner.evaluations,
            "train_full_after_demos": sum(r["oracle_success"] for r in online),
            "issued_positive_after_demos": sum(r["issued_reward"] for r in online),
            "issued_fp_after_demos": sum(r["issued_fp"] for r in online),
            "final_replay_fp": rows[-1]["replay_fp"],
            "takeover_steps_after_demos": sum(r["takeover_steps"] for r in online),
            "audit_queries": sum(r["query_kind"] not in ("", "oracle_control", "scripted_demo_label") for r in rows),
            "historical_queries": sum(r["historical_label"] is not None for r in rows),
            "rewards_revoked": sum(r["revoked"] for r in rows),
            "offline_copies_corrected": sum(r["mirrored"] for r in rows),
            "online_transitions": len(learner.online), "offline_transitions": len(learner.offline),
            "sac_updates": learner.algorithm.optimization_step,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--arms", nargs="+", choices=("raw", "oracle", "cover", "future_only", "static_classifier"),
        default=["raw", "cover"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[29])
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--demos", type=int, default=6)
    parser.add_argument("--audit-start", type=int, default=30)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--cover-source", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--static-dataset", type=Path, help="USB grid cached with ResNet-10 features")
    args = parser.parse_args()
    if not 1 <= args.demos < args.audit_start < args.episodes or args.updates < 1:
        parser.error("Require 1 <= demos < audit-start < episodes and at least one update per rollout")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.ERROR)
    scorer = embed = calibration = None
    static = None
    if any(arm in ("raw", "cover", "future_only") for arm in args.arms):
        if not (args.cover_source and args.model_path and args.dataset):
            parser.error("VLM arms require --cover-source, --model-path and --dataset")
        sys.path.insert(0, str(args.cover_source.resolve()))
        from policy_study import calibrate, load_dataset
        from usb_perception import USBScorer
        from visual_features import DINOv2VideoFeatures

        calibration = calibrate(load_dataset(args.dataset))
        scorer = USBScorer(args.model_path, torch.device("cuda"))
        embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")
    if "static_classifier" in args.arms:
        if not args.cover_source or not args.static_dataset:
            parser.error("Static classifier requires --cover-source and --static-dataset")
        sys.path.insert(0, str(args.cover_source.resolve()))
        from lighting_utils import StaticResNetClassifier
        from policy_study import load_dataset
        from visual_features import FrozenVideoFeatures

        data = load_dataset(args.static_dataset)
        cal = data.splits == "cal"
        x = data.features[cal].reshape(-1, data.features.shape[-1])
        y = (data.outcomes[cal].flatten() == "full").astype(int)
        classifier = StaticResNetClassifier(x.shape[-1])
        classifier.fit(x, y)
        static = classifier, FrozenVideoFeatures()
        print(f"Static HIL-SERL classifier fitted on {len(y)} calibration clips.", flush=True)
    results = [run(args, seed, arm, scorer, embed, calibration, static) for seed in args.seeds for arm in args.arms]
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
