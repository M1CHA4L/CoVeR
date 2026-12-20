"""Decoupled episode transition encoding and replay invariance checks."""

from collections.abc import Sequence

import torch


def record_decoupled_episode(
    raw_steps: Sequence[tuple],
    *,
    episode_reward: float,
    horizon: int,
    terminate_on_success: bool,
) -> list[tuple]:
    """Encode an episode while keeping terminated, truncated, and reward decoupled.

    Each element of ``raw_steps`` must be
    ``(st, act_t, nst, t, env_terminated, env_truncated, is_success)``.
    ``episode_reward`` is placed on the final transition and never alters
    ``terminated`` or ``truncated``.
    """
    if not raw_steps:
        raise ValueError("raw_steps must be non-empty")

    transitions: list[tuple] = []
    n_steps = len(raw_steps)
    for i, (st, act_t, nst, t, env_terminated, env_truncated, is_success) in enumerate(raw_steps):
        last = i == n_steps - 1
        terminated = bool(env_terminated or (terminate_on_success and is_success))
        truncated = bool((env_truncated or (last and int(t) >= int(horizon))) and not terminated)
        if not last and (terminated or truncated):
            raise ValueError(f"Non-terminal step {i} marked terminated={terminated}, truncated={truncated}")
        if last and not (terminated or truncated):
            raise ValueError(
                f"Final step {i} (t={t}, horizon={horizon}) must be either terminated or truncated"
            )
        reward = float(episode_reward if last else 0.0)
        transitions.append((st, act_t, reward, nst, terminated, truncated))
    return transitions


def assert_done_trunc_unchanged(
    replay,
    saved_dones: torch.Tensor,
    saved_truncateds: torch.Tensor,
    length: int,
) -> None:
    """Assert that replay done/truncated flags across ``[:length]`` are unaltered."""
    if not torch.equal(replay.dones[:length], saved_dones):
        raise AssertionError("replay.dones changed unexpectedly")
    if not torch.equal(replay.truncateds[:length], saved_truncateds):
        raise AssertionError("replay.truncateds changed unexpectedly")


def summarize_replay_decoupling(
    replay,
    end_indices: list[int],
    truths: list[int],
    *,
    reward_threshold: float = 0.5,
) -> dict:
    """Audit terminal reward vs. done/truncated independence across episode ends."""
    done_count = truncated_count = both_count = neither_count = 0
    pos_reward_count = neg_reward_count = 0
    fp_with_done_count = fn_with_done_count = tp_with_done_count = tn_with_done_count = 0
    reward_done_mismatch_count = 0

    for idx, truth_val in zip(end_indices, truths, strict=True):
        done = bool(replay.dones[idx].item())
        trunc = bool(replay.truncateds[idx].item())
        rew_pos = float(replay.rewards[idx].item()) >= reward_threshold
        truth = bool(truth_val)

        done_count += int(done)
        truncated_count += int(trunc)
        both_count += int(done and trunc)
        neither_count += int((not done) and (not trunc))

        pos_reward_count += int(rew_pos)
        neg_reward_count += int(not rew_pos)

        if done:
            if rew_pos and not truth:
                fp_with_done_count += 1
            elif (not rew_pos) and truth:
                fn_with_done_count += 1
            elif rew_pos and truth:
                tp_with_done_count += 1
            else:
                tn_with_done_count += 1

        if rew_pos != done:
            reward_done_mismatch_count += 1

    return {
        "n_trajs": len(end_indices),
        "done_count": done_count,
        "truncated_count": truncated_count,
        "both_done_and_trunc_count": both_count,
        "neither_done_nor_trunc_count": neither_count,
        "pos_reward_count": pos_reward_count,
        "neg_reward_count": neg_reward_count,
        "fp_with_done_count": fp_with_done_count,
        "fn_with_done_count": fn_with_done_count,
        "tp_with_done_count": tp_with_done_count,
        "tn_with_done_count": tn_with_done_count,
        "reward_done_mismatch_count": reward_done_mismatch_count,
    }
