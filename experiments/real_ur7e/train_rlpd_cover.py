#!/usr/bin/env python3
"""CoVeR-enabled RLPD Actor/Learner for UR7e Cube Lift (runs in hilserl conda env)."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import glob
import os
from pathlib import Path
import pickle as pkl
from tempfile import NamedTemporaryFile
import time

from absl import app, flags
from flax.training import checkpoints
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
import jax
import jax.numpy as jnp
from natsort import natsorted
import numpy as np
import tqdm

from cube_lift_cover_config import (  # noqa: E402
    CubeLiftCoverConfig,
    ensure_hil_serl_on_path,
)

ensure_hil_serl_on_path()

from agentlace.data.data_store import QueuedDataStore  # type: ignore  # noqa: E402
from agentlace.trainer import TrainerClient, TrainerServer  # type: ignore  # noqa: E402
from serl_launcher.agents.continuous.sac import SACAgent  # type: ignore  # noqa: E402
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore  # type: ignore  # noqa: E402
from serl_launcher.utils.launcher import (  # type: ignore  # noqa: E402
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_sac_pixel_agent_hybrid_single_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.utils.timer_utils import Timer  # type: ignore  # noqa: E402
from serl_launcher.utils.train_utils import concat_batches  # type: ignore  # noqa: E402

from cover.real_robot import blind_eval
from cover.real_robot.hilserl_bridge import (  # noqa: E402
    CoVeRHTTPClient, apply_feedback, bootstrap_mask, poll_feedback,
    make_relabelable_datastore_class,
)

RelabelableMemoryEfficientReplayBufferDataStore = make_relabelable_datastore_class(
    MemoryEfficientReplayBufferDataStore
)

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", "cube_lift", "Experiment name.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Run learner process.")
flags.DEFINE_boolean("actor", False, "Run actor process.")
flags.DEFINE_string("ip", "127.0.0.1", "Learner IP address.")
flags.DEFINE_multi_string("demo_path", None, "Path(s) to demo PKL.")
flags.DEFINE_string("checkpoint_path", None, "Checkpoint directory.")
flags.DEFINE_boolean("auto_resume", False, "Resume latest checkpoint automatically.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Checkpoint step to evaluate.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of evaluation trajectories.")
flags.DEFINE_boolean("save_video", False, "Save raw camera video.")
flags.DEFINE_boolean("debug", False, "Disable wandb logging.")

flags.DEFINE_string("cover_url", "http://127.0.0.1:5055", "CoVeR verification server URL.")
flags.DEFINE_boolean("cover_shadow_mode", False, "Log CoVeR scores while keeping baseline rewards/termination.")
flags.DEFINE_float("cover_timeout_s", 15.0, "Timeout in seconds for the end-of-episode scoring request.", lower_bound=0.01)
flags.DEFINE_string("baseline_classifier_path", None, "Flax reward-classifier directory for shadow mode.")
flags.DEFINE_boolean("cover_two_view", True, "Pack side+wrist two-view video for CoVeR.")
flags.DEFINE_integer("cover_max_frames", 16, "Max frames packed per episode for CoVeR.")
flags.DEFINE_integer("cover_frame_stride", 2, "Collect every Nth step for CoVeR video.")
flags.DEFINE_integer("cover_relabel_interval", 50, "Poll CoVeR relabel updates every N learner steps.")
flags.DEFINE_enum(
    "intvn_demo_policy",
    "confirmed_only",
    ["confirmed_only", "verifier_positive", "legacy"],
    "Policy gating automatic insertion of intervened episodes into demo_buffer.",
)

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(msg: str) -> None:
    print(f"\033[92m {msg}\033[00m", flush=True)


def save_actor_buffer(directory: str, step: int, transitions: list) -> None:
    os.makedirs(directory, exist_ok=True)
    with NamedTemporaryFile(dir=directory, prefix=".pending-", delete=False) as stream:
        try:
            pkl.dump(transitions, stream, protocol=pkl.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, os.path.join(directory, f"transitions_{step}.pkl"))
        finally:
            if os.path.exists(stream.name):
                os.unlink(stream.name)


def _normalize_loaded_grasp_penalty(
    transition,
    target_penalty: float,
    empty_closed_threshold: float = 0.35,
) -> bool:
    if target_penalty is None or not isinstance(transition, dict):
        return False
    old_penalty = transition.get("grasp_penalty", None)
    infos = transition.get("infos")
    if old_penalty is None and isinstance(infos, dict):
        old_penalty = infos.get("grasp_penalty", None)
    if old_penalty is None:
        return False
    old_penalty_val = float(old_penalty)
    if old_penalty_val == 0.0:
        return False

    obs = transition.get("observations")
    obs_grip = None
    if isinstance(obs, dict):
        if "gripper_pose" in obs:
            obs_grip = float(np.asarray(obs["gripper_pose"]).reshape(-1)[-1])
        elif "state" in obs:
            obs_grip = float(np.asarray(obs["state"]).reshape(-1)[-1])
    actions = transition.get("actions")
    act_grip = float(np.asarray(actions).reshape(-1)[-1]) if actions is not None else None

    if (
        obs_grip is not None
        and act_grip is not None
        and obs_grip <= float(empty_closed_threshold)
        and act_grip > 0.5
    ):
        new_penalty_val = 0.0
    else:
        new_penalty_val = float(target_penalty)

    if abs(old_penalty_val - new_penalty_val) <= 1e-8:
        return False
    transition["grasp_penalty"] = new_penalty_val
    if isinstance(infos, dict) and "grasp_penalty" in infos:
        infos["grasp_penalty"] = new_penalty_val
    return True


def actor(agent, data_store, intvn_data_store, env, sampling_rng, config, *, cleanup=None) -> None:
    if FLAGS.eval_checkpoint_step:
        directory = Path(FLAGS.checkpoint_path) / "blind_eval" / str(FLAGS.eval_checkpoint_step)
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)
        def act(obs):
            nonlocal sampling_rng
            sampling_rng, key = jax.random.split(sampling_rng)
            actions = agent.sample_actions(observations=jax.device_put(obs), argmax=True, seed=key)
            return np.asarray(jax.device_get(actions))

        for episode in range(FLAGS.eval_n_trajs):
            row = blind_eval.collect(env, act, directory)
            print(f"[Blind eval {episode+1}/{FLAGS.eval_n_trajs}] {row['episode_id']} saved to {directory}")
        return

    saved_online_buffers = (
        natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")))
        if FLAGS.checkpoint_path
        else []
    )
    start_step = int(os.path.basename(saved_online_buffers[-1])[12:-4]) + 1 if saved_online_buffers else 0

    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores={"actor_env": data_store, "actor_env_intvn": intvn_data_store},
        wait_for_server=True,
        timeout_ms=3000,
    )
    if cleanup is not None:
        cleanup.callback(client.stop)

    def update_params(payload):
        nonlocal agent
        if isinstance(payload, dict) and "params" in payload:
            state_updates = {"params": payload["params"]}
            if payload.get("target_params") is not None:
                state_updates["target_params"] = payload["target_params"]
            agent = agent.replace(state=agent.state.replace(**state_updates))
        else:
            agent = agent.replace(state=agent.state.replace(params=payload))

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []
    episode_intvn_transitions = []
    obs, _ = env.reset()
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0

    for step in tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True):
        timer.tick("total")
        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs), seed=key, argmax=False
                )
                actions = np.asarray(jax.device_get(actions))

        with timer.context("step_env"):
            next_obs, reward, done, truncated, info = env.step(actions)
            info.pop("left", None)
            info.pop("right", None)

            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True
            else:
                already_intervened = False

            running_return += float(reward)
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=float(reward),
                masks=bootstrap_mask(done, truncated, FLAGS.cover_shadow_mode),
                dones=bool(done or truncated),
            )
            if "grasp_penalty" in info:
                transition["grasp_penalty"] = info["grasp_penalty"]
            if "cover_episode_id" in info and not info.get("cover_shadow_mode", FLAGS.cover_shadow_mode):
                transition["cover_episode_id"] = info["cover_episode_id"]
                transition["cover_reward_pending"] = bool(info.get("cover_reward_pending"))
                transition["cover_is_terminal"] = bool(info.get("cover_is_terminal", done or truncated))

            data_store.insert(transition)
            transitions.append(copy.deepcopy(transition))
            if already_intervened:
                episode_intvn_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            if done or truncated:
                should_push_intvn = False
                if episode_intvn_transitions:
                    if FLAGS.intvn_demo_policy == "legacy":
                        should_push_intvn = bool(info.get("succeed") or running_return > 0.0)
                    elif FLAGS.intvn_demo_policy == "verifier_positive":
                        should_push_intvn = bool(info.get("succeed"))
                    elif FLAGS.intvn_demo_policy == "confirmed_only":
                        # Active copies are staged but excluded from sampling until explicit Y.
                        if FLAGS.cover_shadow_mode:
                            should_push_intvn = bool(info.get("succeed") or running_return > 0.)
                        else:
                            should_push_intvn = True
                            for tr in episode_intvn_transitions:
                                tr["cover_requires_confirmation"] = True

                if should_push_intvn:
                    for intvn_tr in episode_intvn_transitions:
                        intvn_data_store.insert(intvn_tr)
                        demo_transitions.append(copy.deepcopy(intvn_tr))

                episode_intvn_transitions = []
                if isinstance(info.get("episode"), dict):
                    info["episode"]["intervention_count"] = intervention_count
                    info["episode"]["intervention_steps"] = intervention_steps

                ep_id = info.get("cover_episode_id", "?")
                print(
                    f"[CoVeR Actor] ep={ep_id} ret={running_return:.1f} "
                    f"vlm={info.get('cover_vlm_score')} ver={info.get('cover_verifier_reward')} "
                    f"audit={info.get('cover_suggest_audit')} intvn={intervention_count} "
                    f"score_s={info.get('cover_score_latency_s')} error={info.get('cover_error')}",
                    flush=True,
                )
                client.request("send-stats", {"environment": info})
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                client.update()
                obs, _ = env.reset()

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
            save_actor_buffer(buffer_path, step, transitions)
            save_actor_buffer(demo_buffer_path, step, demo_transitions)
            transitions = []
            demo_transitions = []

        timer.tock("total")
        if step % config.log_period == 0:
            client.request("send-stats", {"timer": timer.get_average_times()})


def learner(
    rng,
    agent,
    replay_buffer: RelabelableMemoryEfficientReplayBufferDataStore,
    demo_buffer: RelabelableMemoryEfficientReplayBufferDataStore,
    config,
    wandb_logger=None,
    *,
    start_step: int = 0,
) -> None:
    step = start_step
    cover_client = (
        CoVeRHTTPClient(FLAGS.cover_url, timeout_s=5.0)
        if FLAGS.cover_url and not FLAGS.cover_shadow_mode else None
    )
    relabel_version = 0

    def stats_callback(req_type: str, payload: dict) -> dict:
        if req_type == "send-stats":
            if wandb_logger is not None:
                wandb_logger.log(payload, step=step)
            return {}
        if req_type == "cover-relabel":
            if FLAGS.cover_shadow_mode:
                return {"disabled_in_shadow_mode": True}
            return apply_feedback(replay_buffer, demo_buffer, payload)
        raise ValueError(f"Unsupported request type: {req_type!r}")

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)
    pbar.close()

    server.publish_network({"params": agent.state.params, "target_params": agent.state.target_params})
    print_green("sent initial network to actor")

    replay_iterator = replay_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs_and_next_obs": True},
        device=sharding.replicate(), queue_size=1,
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs_and_next_obs": True},
        device=sharding.replicate(), queue_size=1,
    )

    if isinstance(agent, SACAgent):
        train_critic_networks = frozenset({"critic"})
        train_networks = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks = frozenset({"critic", "grasp_critic"})
        train_networks = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    timer = Timer()
    for step in tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"):
        if cover_client is not None and FLAGS.cover_relabel_interval > 0 and (step == start_step or step % FLAGS.cover_relabel_interval == 0):
            try:
                new_ver, rel_stats = poll_feedback(cover_client, replay_buffer, demo_buffer, relabel_version)
                if new_ver != relabel_version or rel_stats["replay"]["applied"]:
                    print_green(f"[CoVeR Learner] relabel v{relabel_version}->{new_ver}: {rel_stats}")
                relabel_version = new_ver
            except Exception as exc:
                if step % (FLAGS.cover_relabel_interval * 10) == 0:
                    print(f"[CoVeR Learner] relabel poll warning: {exc}", flush=True)

        for _ in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = concat_batches(next(replay_iterator), next(demo_iterator), axis=0)
            with timer.context("train_critics"):
                agent, _ = agent.update(batch, networks_to_update=train_critic_networks)

        with timer.context("train"):
            batch = concat_batches(next(replay_iterator), next(demo_iterator), axis=0)
            agent, update_info = agent.update(batch, networks_to_update=train_networks)

        if step > 0 and step % config.steps_per_update == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network({"params": agent.state.params, "target_params": agent.state.target_params})

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0:
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100
            )


def main(_) -> None:
    if FLAGS.eval_checkpoint_step:
        if FLAGS.learner or not FLAGS.actor:
            raise ValueError("Use only the actor for blind evaluation")
        blind_eval.validate_checkpoint(FLAGS.checkpoint_path, FLAGS.eval_checkpoint_step, FLAGS.eval_n_trajs)
    if not FLAGS.cover_url and not FLAGS.eval_checkpoint_step:
        raise ValueError("The CoVeR trainer needs a scoring service URL")
    config = CubeLiftCoverConfig()
    assert config.batch_size % num_devices == 0
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=FLAGS.cover_shadow_mode and not FLAGS.eval_checkpoint_step,
        cover_url="" if FLAGS.eval_checkpoint_step else FLAGS.cover_url,
        cover_shadow_mode=FLAGS.cover_shadow_mode,
        cover_two_view=FLAGS.cover_two_view,
        cover_max_frames=FLAGS.cover_max_frames,
        cover_frame_stride=FLAGS.cover_frame_stride,
        cover_timeout_s=FLAGS.cover_timeout_s,
        cover_pending_dir=str(Path(FLAGS.checkpoint_path) / "score_pending") if FLAGS.checkpoint_path else None,
        baseline_classifier_path=FLAGS.baseline_classifier_path,
    )
    env = RecordEpisodeStatistics(env)

    if config.setup_mode in ("single-arm-fixed-gripper", "dual-arm-fixed-gripper"):
        agent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == "single-arm-learned-gripper":
        agent = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            actor_lr=getattr(config, "actor_lr", 3e-4),
            critic_lr=getattr(config, "critic_lr", 3e-4),
            grasp_critic_lr=getattr(config, "grasp_critic_lr", 3e-4),
            use_ema_grasp_critic=getattr(config, "use_ema_grasp_critic", False),
        )
        include_grasp_penalty = True
    elif config.setup_mode == "dual-arm-learned-gripper":
        agent = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup_mode: {config.setup_mode}")

    agent = jax.device_put(jax.tree_map(jnp.array, agent), sharding.replicate())

    checkpoint_dir = os.path.abspath(FLAGS.checkpoint_path) if FLAGS.checkpoint_path else None
    latest_checkpoint = checkpoints.latest_checkpoint(checkpoint_dir) if checkpoint_dir else None
    start_step = 0
    if latest_checkpoint is not None and not FLAGS.eval_checkpoint_step:
        if not FLAGS.auto_resume:
            input("Checkpoint found. Press Enter to resume training.")
        checkpoint_step = int(os.path.basename(latest_checkpoint)[len("checkpoint_") :])
        ckpt = checkpoints.restore_checkpoint(checkpoint_dir, agent.state, step=checkpoint_step)
        agent = agent.replace(state=ckpt)
        start_step = checkpoint_step + 1
        print_green(f"Loaded previous checkpoint at step {checkpoint_step}.")

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer = RelabelableMemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        demo_buffer = RelabelableMemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        wandb_logger = make_wandb_logger(
            project="hil-serl-cover",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        target_grasp_penalty = getattr(config, "grasp_penalty", None) if include_grasp_penalty else None
        empty_closed_threshold = getattr(config, "empty_closed_gripper_threshold", 0.35)

        assert FLAGS.demo_path is not None
        for path in FLAGS.demo_path:
            with open(path, "rb") as fh:
                for transition in pkl.load(fh):
                    if "infos" in transition and "grasp_penalty" in transition["infos"]:
                        transition["grasp_penalty"] = transition["infos"]["grasp_penalty"]
                    if target_grasp_penalty is not None:
                        _normalize_loaded_grasp_penalty(transition, target_grasp_penalty, empty_closed_threshold)
                    demo_buffer.insert(transition)
        print_green(f"demo_buffer size: {len(demo_buffer)}")

        if checkpoint_dir and os.path.exists(os.path.join(checkpoint_dir, "buffer")):
            for file_path in natsorted(glob.glob(os.path.join(checkpoint_dir, "buffer/*.pkl"))):
                with open(file_path, "rb") as fh:
                    for transition in pkl.load(fh):
                        if target_grasp_penalty is not None:
                            _normalize_loaded_grasp_penalty(transition, target_grasp_penalty, empty_closed_threshold)
                        replay_buffer.insert(transition)

        if checkpoint_dir and os.path.exists(os.path.join(checkpoint_dir, "demo_buffer")):
            for file_path in natsorted(glob.glob(os.path.join(checkpoint_dir, "demo_buffer/*.pkl"))):
                with open(file_path, "rb") as fh:
                    for transition in pkl.load(fh):
                        if target_grasp_penalty is not None:
                            _normalize_loaded_grasp_penalty(transition, target_grasp_penalty, empty_closed_threshold)
                        demo_buffer.insert(transition)

        learner(
            sampling_rng,
            agent,
            replay_buffer,
            demo_buffer,
            config,
            wandb_logger=wandb_logger,
            start_step=start_step,
        )
    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(50000)
        intvn_data_store = QueuedDataStore(50000)
        with ExitStack() as cleanup:
            cleanup.callback(env.close)
            actor(agent, data_store, intvn_data_store, env, sampling_rng, config, cleanup=cleanup)
    else:
        raise NotImplementedError("Must specify --actor or --learner")


if __name__ == "__main__":
    app.run(main)
