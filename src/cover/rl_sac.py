"""Multi-step SAC learner with epistemic TD weighting and fresh Bellman target masking."""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from lerobot.rl.buffer import ReplayBuffer

OBS_KEY = "observation.state"


class MultiStepSAC(SACAlgorithm):
    """LeRobot SAC subclass supporting epistemic per-sample TD weighting and fresh Bellman targets."""

    def __init__(self, *args, bootstrap_on_trunc: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.bootstrap_on_trunc = bool(bootstrap_on_trunc)

    def _init_critics(self, action_dim):
        super()._init_critics(action_dim)
        self.critic_target.encoder = deepcopy(self.critic_ensemble.encoder)

    def _prepare_forward_batch(self, batch, *, include_complementary_info: bool = True):
        forward_batch = super()._prepare_forward_batch(
            batch, include_complementary_info=include_complementary_info
        )
        for key in ("truncated", "td_weight", "fresh_target_mask"):
            if key in batch:
                forward_batch[key] = batch[key]
        return forward_batch

    def _compute_loss_critic(self, batch):
        observations = batch["state"]
        actions = batch["action"]
        observation_features = batch.get("observation_feature")
        rewards = batch["reward"]
        next_observations = batch["next_state"]
        done = batch["done"]
        next_observation_features = batch.get("next_observation_feature")

        with torch.no_grad():
            next_action_preds, next_log_probs, _ = self.policy.actor(next_observations, next_observation_features)
            q_targets = self._critic_forward(
                observations=next_observations,
                actions=next_action_preds,
                use_target=True,
                observation_features=next_observation_features,
            )
            min_q, _ = q_targets.min(dim=0)
            fresh_mask = batch.get("fresh_target_mask")
            if fresh_mask is not None and bool(fresh_mask.any()):
                q_online_next = self._critic_forward(
                    observations=next_observations,
                    actions=next_action_preds,
                    use_target=False,
                    observation_features=next_observation_features,
                )
                min_q_online, _ = q_online_next.min(dim=0)
                refreshed = torch.minimum(min_q, min_q_online.clamp_min(0.0))
                min_q = torch.where(fresh_mask.to(min_q.device) > 0.5, refreshed, min_q)
            if self.config.use_backup_entropy:
                min_q = min_q - (self.temperature * next_log_probs)
            if not self.bootstrap_on_trunc:
                if "truncated" not in batch:
                    raise KeyError("bootstrap_on_trunc=False requires 'truncated' in batch")
                trunc = batch["truncated"].to(device=done.device, dtype=done.dtype)
                episode_end = torch.clamp(done + trunc, max=1.0)
            else:
                episode_end = done
            td_target = rewards + (1 - episode_end) * self.config.discount * min_q

        q_preds = self._critic_forward(
            observations=observations,
            actions=actions,
            use_target=False,
            observation_features=observation_features,
        )
        td_target_duplicate = td_target.unsqueeze(0).expand_as(q_preds)
        per_critic = F.mse_loss(input=q_preds, target=td_target_duplicate, reduction="none")
        w = batch.get("td_weight")
        if w is not None:
            w = w.to(per_critic.device).unsqueeze(0)
            return ((per_critic * w).sum(dim=1) / w.sum().clamp_min(1e-6)).sum()
        return per_critic.mean(dim=1).sum()

    def update_critic_only(self, batch_iterator):
        """Step only the critic & target EMA while Actor/temperature stay frozen during reverse sweeps."""
        batch = next(batch_iterator)
        fb = self._prepare_forward_batch(batch, include_complementary_info=True)
        loss_critic = self._compute_loss_critic(fb)
        self.optimizers["critic"].zero_grad()
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_ensemble.parameters(), max_norm=self.config.grad_clip_norm)
        self.optimizers["critic"].step()
        self._update_target_networks()
        self._optimization_step += 1
        return loss_critic.item()


def new_sac_learner(
    state_dim: int,
    action_dim: int,
    seed: int,
    *,
    discount: float = 0.97,
    temperature_init: float = 0.01,
    target_entropy: float | None = None,
    bootstrap_on_trunc: bool = True,
):
    """Instantiate a CPU RLPD MultiStepSAC actor/learner pair."""
    torch.manual_seed(seed)
    cfg = GaussianActorConfig(
        input_features={OBS_KEY: PolicyFeature(FeatureType.STATE, (state_dim,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (action_dim,))},
        device="cpu",
        latent_dim=128,
    )
    policy = GaussianActorPolicy(cfg)
    sac = SACAlgorithmConfig.from_policy_config(cfg)
    sac.discount = discount
    sac.critic_lr = 1e-3
    sac.actor_lr = 3e-4
    sac.critic_target_update_weight = 0.02
    sac.temperature_init = temperature_init
    sac.use_backup_entropy = False
    learner = MultiStepSAC(policy, sac, bootstrap_on_trunc=bootstrap_on_trunc)
    learner.make_optimizers_and_scheduler()
    if target_entropy is not None:
        learner.target_entropy = target_entropy
    return policy, learner


def make_rlpd_uniform_iter(
    demo_buf: ReplayBuffer,
    replay: ReplayBuffer,
    rng: np.random.Generator,
    batch_size: int = 64,
    obs_key: str = OBS_KEY,
    observer=None,
    *,
    online_prefix=(),
):
    """50/50 RLPD when ``demo_buf`` is non-empty, or pure online SAC when ``demo_buf.size == 0``."""
    half = batch_size // 2
    schedule = iter(online_prefix)
    while True:
        prefix = next(schedule, ())
        if demo_buf.size == 0:
            o_idx = rng.integers(0, replay.size, size=batch_size)
            if len(prefix):
                ids = np.asarray(prefix)
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) > batch_size
                        or ids.min() < 0 or ids.max() >= replay.size):
                    raise ValueError("Invalid targeted replay indices")
                o_idx[:len(ids)] = ids
            if observer is not None:
                observer(o_idx, replay.rewards)
            yield {
                "state": {obs_key: replay.states[obs_key][o_idx]},
                "action": replay.actions[o_idx],
                "reward": replay.rewards[o_idx],
                "next_state": {obs_key: replay.next_states[obs_key][o_idx]},
                "done": replay.dones[o_idx].float(),
                "truncated": replay.truncateds[o_idx].float(),
                "td_weight": torch.ones(batch_size, dtype=torch.float32),
                "fresh_target_mask": torch.zeros(batch_size, dtype=torch.float32),
            }
            continue
        d_idx = rng.integers(0, demo_buf.size, size=half)
        o_idx = rng.integers(0, replay.size, size=half)
        if len(prefix):
            ids = np.asarray(prefix)
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) > half
                    or ids.min() < 0 or ids.max() >= replay.size):
                raise ValueError("Invalid targeted replay indices")
            o_idx[:len(ids)] = ids
        if observer is not None:
            observer(o_idx, replay.rewards)
        yield {
            "state": {obs_key: torch.cat([demo_buf.states[obs_key][d_idx], replay.states[obs_key][o_idx]], dim=0)},
            "action": torch.cat([demo_buf.actions[d_idx], replay.actions[o_idx]], dim=0),
            "reward": torch.cat([demo_buf.rewards[d_idx], replay.rewards[o_idx]], dim=0),
            "next_state": {
                obs_key: torch.cat(
                    [demo_buf.next_states[obs_key][d_idx], replay.next_states[obs_key][o_idx]], dim=0
                )
            },
            "done": torch.cat([demo_buf.dones[d_idx].float(), replay.dones[o_idx].float()], dim=0),
            "truncated": torch.cat([demo_buf.truncateds[d_idx].float(), replay.truncateds[o_idx].float()], dim=0),
            "td_weight": torch.ones(batch_size, dtype=torch.float32),
            "fresh_target_mask": torch.zeros(batch_size, dtype=torch.float32),
        }
