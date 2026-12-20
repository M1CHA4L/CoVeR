"""Real-robot-like dual-camera visual SAC (RGB + robot proprioception only, zero object coords)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from cover.envs import TASK_SPECS
from cover.envs.tabletop_envs import expert_action
from cover.rl_sac import (
    FeatureType,
    GaussianActorConfig,
    GaussianActorPolicy,
    MultiStepSAC,
    OBS_KEY,
    PolicyFeature,
    SACAlgorithmConfig,
)
from cover.usb_rollouts import EVAL_SEEDS, TRAIN_SEEDS

VIEWS = ("front", "side")
IMAGE_KEYS = tuple(f"observation.images.{v}" for v in VIEWS)
STATE_KEY = OBS_KEY
IMAGE_SIZE = 128

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def visual_schedule(seed: int, episodes: int, mode: str = "fresh") -> list[int]:
    """Paired draws outside the evaluation, calibration and demonstration seed ranges."""
    rng = random.Random(seed)
    if mode == "fresh":
        return rng.sample(range(100000, 2**31), episodes)
    if mode != "legacy":
        raise ValueError(f"Unknown schedule {mode}")
    out = []
    while len(out) < episodes:
        block = list(TRAIN_SEEDS)
        rng.shuffle(block)
        out.extend(block)
    return out[:episodes]


def proprio_dim_for_task(task: str) -> int:
    """7 qpos + 7 qvel + 3 tcp_xyz (FK) + 1 gripper + action_dim + 1 clock."""
    action_dim = int(TASK_SPECS[task]["action_dim"])
    return 7 + 7 + 3 + 1 + action_dim + 1


def pixel_obs_from_env(
    task: str,
    env_w,
    prev_act: np.ndarray,
    step: int,
    horizon: int,
) -> dict[str, torch.Tensor]:
    """Build real-robot-like observation: dual 128x128 RGB + robot proprioception ONLY."""
    env = env_w.unwrapped if hasattr(env_w, "unwrapped") else env_w
    qpos = np.asarray(env.data.qpos[env._arm_dofs], dtype=np.float32)
    qvel = np.clip(np.asarray(env.data.qvel[env._arm_dofs], dtype=np.float32), -2.0, 2.0)
    tcp = (np.asarray(env.data.site_xpos[env._pinch], dtype=np.float32) * 5.0)
    grip = np.array([float(env.data.ctrl[env._gripper]) / 255.0], dtype=np.float32)
    pa = np.asarray(prev_act, dtype=np.float32).reshape(-1)
    clk = np.array([float(step) / float(horizon)], dtype=np.float32)
    state = np.concatenate([qpos, qvel, tcp, grip, pa, clk]).astype(np.float32)

    views = env.render_views()
    obs: dict[str, torch.Tensor] = {STATE_KEY: torch.from_numpy(state)}
    for k, name in zip(IMAGE_KEYS, VIEWS, strict=True):
        im = views[name]
        if im.ndim != 3 or im.shape[-1] != 3 or im.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB for {name}, got {im.shape} {im.dtype}")
        x = torch.from_numpy(im).permute(2, 0, 1).contiguous()
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            # The live reward camera may render at a higher resolution.
            x = F.interpolate(x[None], (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                              antialias=True, align_corners=False)[0]
        obs[k] = x
    return obs


def clip_from_pixel_obs(obs_seq: list[dict[str, torch.Tensor]], horizon: int) -> np.ndarray:
    """Build (T, 128, 256, 3) uint8 two-view clip from already-rendered episode observations."""
    frames = []
    for t, obs in enumerate(obs_seq):
        if t == 0 or t % 6 == 0 or t == horizon or t == len(obs_seq) - 1:
            pair = torch.cat([obs[k] for k in IMAGE_KEYS], dim=2).permute(1, 2, 0).numpy()
            frames.append(pair)
    return np.stack(frames)


def random_shift_aug(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-style vectorized per-sample random shift crop on (B, C, H, W) float tensor."""
    if pad <= 0:
        return img
    b, c, h, w = img.shape
    padded = F.pad(img, (pad, pad, pad, pad), mode="replicate")
    ph, pw = h + 2 * pad, w + 2 * pad
    eps_h = torch.randint(0, 2 * pad + 1, (b, 1, 1), device=img.device)
    eps_w = torch.randint(0, 2 * pad + 1, (b, 1, 1), device=img.device)
    base_h = torch.arange(h, device=img.device).view(1, h, 1) + eps_h
    base_w = torch.arange(w, device=img.device).view(1, 1, w) + eps_w
    idx = (base_h * pw + base_w).unsqueeze(1).expand(b, c, h, w).reshape(b, c, h * w)
    flat = padded.reshape(b, c, ph * pw)
    return torch.gather(flat, 2, idx).reshape(b, c, h, w)


def normalize_pixel_obs(
    obs: dict[str, torch.Tensor],
    device: torch.device | str,
    *,
    aug_pad: int = 0,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {STATE_KEY: obs[STATE_KEY].to(device, dtype=torch.float32)}
    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    for k in IMAGE_KEYS:
        x = obs[k].to(device, dtype=torch.float32) / 255.0
        if aug_pad > 0:
            x = random_shift_aug(x, pad=aug_pad)
        out[k] = (x - mean_t) / std_t
    return out


class PixelReplayBuffer:
    """Fixed-horizon host-memory replay storing uint8 RGB frames and proprioception."""

    def __init__(self, capacity_episodes: int, horizon: int, proprio_dim: int, action_dim: int):
        self.capacity = int(capacity_episodes)
        self.horizon = int(horizon)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.size = 0  # episodes stored
        self.obs: dict[str, torch.Tensor] = {
            STATE_KEY: torch.empty(self.capacity * (self.horizon + 1), self.proprio_dim, dtype=torch.float32)
        }
        for k in IMAGE_KEYS:
            self.obs[k] = torch.empty(
                self.capacity * (self.horizon + 1), 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8
            )
        self.actions = torch.empty(self.capacity * self.horizon, self.action_dim, dtype=torch.float32)
        self.rewards = torch.zeros(self.capacity * self.horizon, dtype=torch.float32)

    @property
    def num_transitions(self) -> int:
        return self.size * self.horizon

    def terminal_index(self, ep_idx: int) -> int:
        return (ep_idx + 1) * self.horizon - 1

    def append(self, observations: list[dict[str, torch.Tensor]], actions: np.ndarray, reward: float) -> int:
        if self.size >= self.capacity:
            raise ValueError("PixelReplayBuffer capacity exceeded")
        if len(observations) != self.horizon + 1:
            raise ValueError(f"Expected {self.horizon + 1} observations, got {len(observations)}")
        acts = np.asarray(actions, dtype=np.float32)
        if acts.shape != (self.horizon, self.action_dim):
            raise ValueError(f"Expected actions shape {(self.horizon, self.action_dim)}, got {acts.shape}")
        ep_idx = self.size
        first = ep_idx * (self.horizon + 1)
        for k, buf in self.obs.items():
            buf[first : first + self.horizon + 1] = torch.stack([o[k] for o in observations])
        t0 = ep_idx * self.horizon
        self.actions[t0 : t0 + self.horizon] = torch.from_numpy(acts)
        self.rewards[t0 : t0 + self.horizon] = 0.0
        self.rewards[t0 + self.horizon - 1] = float(reward)
        self.size += 1
        return ep_idx

    def relabel_terminal(self, ep_idx: int, reward: float) -> None:
        if not 0 <= ep_idx < self.size:
            raise IndexError(f"Episode index {ep_idx} out of bounds for size {self.size}")
        self.rewards[self.terminal_index(ep_idx)] = float(reward)

    def clone(self) -> "PixelReplayBuffer":
        copy_buf = PixelReplayBuffer(self.capacity, self.horizon, self.proprio_dim, self.action_dim)
        copy_buf.size = self.size
        n_obs = self.size * (self.horizon + 1)
        n_tr = self.size * self.horizon
        for k in self.obs:
            copy_buf.obs[k][:n_obs].copy_(self.obs[k][:n_obs])
        copy_buf.actions[:n_tr].copy_(self.actions[:n_tr])
        copy_buf.rewards[:n_tr].copy_(self.rewards[:n_tr])
        return copy_buf

    def fetch(self, indices: np.ndarray) -> dict:
        ids = torch.as_tensor(indices, dtype=torch.long)
        if len(ids) == 0 or int(ids.min()) < 0 or int(ids.max()) >= self.num_transitions:
            raise ValueError("Fetch indices out of bounds")
        frames = ids + torch.div(ids, self.horizon, rounding_mode="floor")
        return {
            "state": {k: v[frames] for k, v in self.obs.items()},
            "next_state": {k: v[frames + 1] for k, v in self.obs.items()},
            "action": self.actions[ids],
            "reward": self.rewards[ids],
            "done": torch.zeros(len(ids), dtype=torch.float32),
            "truncated": ((ids % self.horizon) == (self.horizon - 1)).float(),
        }


class LivePixelReplay:
    """Transition-indexed replay for early resets and sparse promoted interventions.

    Frames are immutable CPU tensors already owned by the episode record. Reuse
    references rather than duplicating both cameras at each (s, s') boundary.
    Only complete successful initial demonstrations are eligible for cloning.
    """
    def __init__(self, capacity: int, horizon: int, action_dim: int):
        self.capacity = capacity
        self.horizon = horizon
        self.frames = []
        self.actions = torch.empty(capacity, action_dim)
        self.rewards = torch.zeros(capacity)
        self.dones = torch.zeros(capacity, dtype=torch.bool)
        self.truncateds = torch.zeros_like(self.dones)
        self.imitate = torch.zeros_like(self.dones)

    @property
    def size(self):
        return len(self.frames)

    @property
    def position(self):
        return self.size

    @property
    def num_transitions(self):
        return self.size

    def add(self, state, action, reward, next_state, done, truncated, *, imitate=False):
        slot = self.size
        if slot >= self.capacity:
            raise IndexError("Live replay exhausted. Refusing to overwrite pending label slots.")
        self.actions[slot] = action.reshape(-1)
        self.rewards[slot] = float(reward)
        self.dones[slot], self.truncateds[slot] = bool(done), bool(truncated)
        self.imitate[slot] = imitate
        self.frames.append((state, next_state))

    def fetch(self, indices):
        ids = torch.as_tensor(indices, dtype=torch.long)
        if ids.numel() == 0 or ids.min() < 0 or ids.max() >= self.size:
            raise ValueError("Invalid live replay indices")
        pairs = [self.frames[i] for i in ids.tolist()]

        def view(index):
            return {key: torch.stack([pair[index][key] for pair in pairs])
                    for key in (STATE_KEY, *IMAGE_KEYS)}

        return {"state": view(0), "next_state": view(1), "action": self.actions[ids],
                "reward": self.rewards[ids], "done": self.dones[ids].float(),
                "truncated": self.truncateds[ids].float(), "imitate": self.imitate[ids]}


def make_pixel_batches(
    demo_buf: PixelReplayBuffer | LivePixelReplay | None,
    online_buf: PixelReplayBuffer | LivePixelReplay,
    rng: np.random.Generator,
    device: torch.device | str,
    *,
    batch_size: int = 64,
    demo_pct: int = 50,
    use_drq: bool = True,
    aug_pad: int = 4,
    observer=None,
) -> Iterator[dict]:
    """Yield GPU-ready mixed demo/online batches with optional DrQ random shift."""
    residual = 50
    pad = int(aug_pad) if use_drq else 0
    while True:
        use_demos = demo_buf is not None and demo_buf.size > 0 and demo_pct > 0
        if use_demos and demo_pct >= 100:
            n_demo = batch_size
            n_online = 0
        elif use_demos:
            n_demo, residual = divmod(residual + batch_size * demo_pct, 100)
            n_online = batch_size - n_demo
        else:
            n_demo = 0
            n_online = batch_size

        parts = []
        if n_demo > 0:
            di = rng.integers(0, demo_buf.num_transitions, size=n_demo)
            parts.append(demo_buf.fetch(di))
        if n_online > 0:
            oi = rng.integers(0, online_buf.num_transitions, size=n_online)
            if observer is not None:
                observer(oi, online_buf.rewards)
            parts.append(online_buf.fetch(oi))

        if len(parts) == 1:
            merged = parts[0]
        else:
            merged = {
                "state": {k: torch.cat([p["state"][k] for p in parts], dim=0) for k in parts[0]["state"]},
                "next_state": {k: torch.cat([p["next_state"][k] for p in parts], dim=0) for k in parts[0]["next_state"]},
                "action": torch.cat([p["action"] for p in parts], dim=0),
                "reward": torch.cat([p["reward"] for p in parts], dim=0),
                "done": torch.cat([p["done"] for p in parts], dim=0),
                "truncated": torch.cat([p["truncated"] for p in parts], dim=0),
            }

        demo_mask = torch.arange(batch_size, device=device) < n_demo
        if n_demo and "imitate" in parts[0]:
            demo_mask[:n_demo] &= parts[0]["imitate"].to(device)
        yield {
            "state": normalize_pixel_obs(merged["state"], device, aug_pad=pad),
            "next_state": normalize_pixel_obs(merged["next_state"], device, aug_pad=pad),
            "action": merged["action"].to(device),
            "reward": merged["reward"].to(device),
            "done": merged["done"].to(device),
            "truncated": merged["truncated"].to(device),
            "demo_mask": demo_mask,
            "td_weight": torch.ones(batch_size, device=device, dtype=torch.float32),
            "fresh_target_mask": torch.zeros(batch_size, device=device, dtype=torch.float32),
        }


def new_pixel_sac_learner(
    task: str,
    seed: int,
    device: torch.device | str,
    *,
    vision_encoder_name: str = "lerobot/resnet10",
    freeze_vision_encoder: bool = True,
    latent_dim: int = 48,
    num_critics: int = 2,
    critic_lr: float = 5e-4,
    actor_lr: float = 3e-5,
    encoder_lr: float = 3e-5,
    tau: float = 0.02,
    utd_ratio: int = 1,
) -> MultiStepSAC:
    """Create a real-robot-like dual-camera SAC learner using frozen ResNet10 + SpatialLearnedEmbeddings."""
    torch.manual_seed(seed)
    spec = TASK_SPECS[task]
    proprio_dim = proprio_dim_for_task(task)
    action_dim = int(spec["action_dim"])

    cfg = GaussianActorConfig(
        input_features={
            STATE_KEY: PolicyFeature(FeatureType.STATE, (proprio_dim,)),
            **{k: PolicyFeature(FeatureType.VISUAL, (3, IMAGE_SIZE, IMAGE_SIZE)) for k in IMAGE_KEYS},
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (action_dim,))},
        device=str(device),
        latent_dim=int(latent_dim),
        shared_encoder=True,
        freeze_vision_encoder=bool(freeze_vision_encoder),
        vision_encoder_name=vision_encoder_name,
        image_embedding_pooling_dim=8,
    )
    policy = GaussianActorPolicy(cfg)
    sac_cfg = SACAlgorithmConfig.from_policy_config(cfg)
    sac_cfg.num_critics = int(num_critics)
    sac_cfg.discount = float(spec["discount"])
    sac_cfg.critic_lr = float(critic_lr)
    sac_cfg.actor_lr = float(actor_lr)
    sac_cfg.temperature_lr = 3e-4
    sac_cfg.critic_target_update_weight = float(tau)
    sac_cfg.temperature_init = float(spec["temp_init"])
    sac_cfg.target_entropy = spec["target_entropy"]
    sac_cfg.use_backup_entropy = False
    sac_cfg.utd_ratio = int(utd_ratio)
    sac_cfg.policy_update_freq = 1

    agent = MultiStepSAC(policy, sac_cfg, bootstrap_on_trunc=False)
    agent.make_optimizers_and_scheduler()
    enc_params, head_params = [], []
    for name, p in agent.critic_ensemble.named_parameters():
        if not p.requires_grad:
            continue
        (enc_params if name.startswith("encoder.") else head_params).append(p)
    agent.optimizers["critic"] = torch.optim.Adam(
        [{"params": head_params, "lr": float(critic_lr)}, {"params": enc_params, "lr": float(encoder_lr)}]
    )
    return agent


def bc_warmstart(
    agent: MultiStepSAC,
    demo_buf: PixelReplayBuffer | LivePixelReplay,
    *,
    steps: int = 300,
    batch_size: int = 64,
    lr: float = 3e-4,
    seed: int = 0,
    device: torch.device | str = "cuda",
    use_drq: bool = True,
    aug_pad: int = 4,
    target_log_std: float = -1.8,
) -> dict[str, float]:
    """Warm-start actor (mean + sensible log_std) + trainable spatial pooling on demos (ResNet10 frozen)."""
    if steps <= 0 or demo_buf.size == 0:
        return {"steps": 0, "final_loss": 0.0}
    rng = np.random.default_rng(seed + 55109)
    pad = int(aug_pad) if use_drq else 0
    actor = agent.policy.actor
    trainable = [p for p in actor.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=float(lr))

    was_shared = actor.encoder_is_shared
    was_training = agent.policy.training
    agent.policy.train()
    actor.encoder_is_shared = False  # allow BC gradients into spatial_embeddings & post_encoders
    last_loss = 0.0
    try:
        for _ in range(int(steps)):
            idx = rng.integers(0, demo_buf.num_transitions, size=int(batch_size))
            raw = demo_buf.fetch(idx)
            obs = normalize_pixel_obs(raw["state"], device, aug_pad=pad)
            target_act = raw["action"].to(device)
            obs_enc = actor.encoder(obs, detach=False)
            h_out = actor.network(obs_enc)
            pred_act = actor.mean_layer(h_out).tanh()
            loss = F.mse_loss(pred_act, target_act)
            if actor.fixed_std is None:
                log_std = actor.std_layer(h_out)
                loss = loss + 0.05 * F.mse_loss(log_std, torch.full_like(log_std, float(target_log_std)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            opt.step()
            last_loss = float(loss.item())
    finally:
        actor.encoder_is_shared = was_shared
        agent.policy.train(was_training)

    # Keep critic target encoder synced with newly warmed spatial embeddings
    agent.critic_target.encoder.load_state_dict(agent.critic_ensemble.encoder.state_dict())
    return {"steps": int(steps), "final_loss": last_loss}


def critic_warmstart(
    agent: MultiStepSAC,
    demo_buf: PixelReplayBuffer | LivePixelReplay,
    *,
    steps: int = 250,
    batch_size: int = 64,
    seed: int = 0,
    device: torch.device | str = "cuda",
    use_drq: bool = True,
    aug_pad: int = 4,
    ood_weight: float = 0.50,
) -> dict[str, float]:
    """Fit twin Critics to exact demo MC returns + smooth OOD pushdown while visual encoder stays frozen."""
    if steps <= 0 or demo_buf.size == 0:
        return {"steps": 0, "final_loss": 0.0}
    rng = np.random.default_rng(seed + 77109)
    pad = int(aug_pad) if use_drq else 0
    gamma = float(agent.config.discount)
    enc = agent.critic_ensemble.encoder
    saved_req = {n: p.requires_grad for n, p in enc.named_parameters()}
    for p in enc.parameters():
        p.requires_grad = False
    last_loss = 0.0
    try:
        for _ in range(int(steps)):
            idx = rng.integers(0, demo_buf.num_transitions, size=int(batch_size))
            raw = demo_buf.fetch(idx)
            ep_ids = idx // demo_buf.horizon
            step_in_ep = idx % demo_buf.horizon
            term_r = demo_buf.rewards[(ep_ids + 1) * demo_buf.horizon - 1].numpy()
            mc_ret_np = term_r * (gamma ** (demo_buf.horizon - 1 - step_in_ep))
            mc_ret = torch.as_tensor(mc_ret_np, device=device, dtype=torch.float32)

            obs = normalize_pixel_obs(raw["state"], device, aug_pad=pad)
            act = raw["action"].to(device)
            with torch.no_grad():
                obs_feats = enc.get_cached_image_features(obs)

            q_demo = agent._critic_forward(obs, act, use_target=False, observation_features=obs_feats)
            loss_demo = F.mse_loss(q_demo, mc_ret.unsqueeze(0).expand_as(q_demo))
            if ood_weight > 0.0:
                a_rand = torch.empty_like(act).uniform_(-1.0, 1.0)
                q_rand = agent._critic_forward(obs, a_rand, use_target=False, observation_features=obs_feats)
                loss_rand = (q_rand ** 2).mean()

                a_pert = (act + torch.randn_like(act) * 0.45).clamp(-1.0, 1.0)
                dist_sq = ((a_pert - act) ** 2).mean(dim=-1)
                pert_target = mc_ret * torch.exp(-4.0 * dist_sq)
                q_pert = agent._critic_forward(obs, a_pert, use_target=False, observation_features=obs_feats)
                loss_pert = F.mse_loss(q_pert, pert_target.unsqueeze(0).expand_as(q_pert))
                loss = loss_demo + float(ood_weight) * (loss_rand + loss_pert)
            else:
                loss = loss_demo

            agent.optimizers["critic"].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                agent.critic_ensemble.parameters(), max_norm=agent.config.grad_clip_norm
            )
            agent.optimizers["critic"].step()
            agent._optimization_step += 1
            val = float(loss.item())
            if not math.isfinite(val):
                raise ValueError(f"Nonfinite critic_warmstart loss: {val}")
            last_loss = val
    finally:
        for n, p in enc.named_parameters():
            p.requires_grad = saved_req[n]
    agent.critic_target.load_state_dict(agent.critic_ensemble.state_dict())
    return {"steps": int(steps), "final_loss": last_loss}


@torch.no_grad()
def rollout_pixel_episode(
    task: str,
    env_w,
    reset_seed: int,
    agent: MultiStepSAC | None,
    device: torch.device | str,
    *,
    options: dict | None = None,
    deterministic: bool = False,
    expert_rng: np.random.Generator | None = None,
    intervene: Callable[[int, dict], np.ndarray | None] | None = None,
) -> tuple[list[dict[str, torch.Tensor]], np.ndarray, dict]:
    """Optionally replace actions at one-based training steps. Log zero-based replay indices."""
    if intervene is not None and (deterministic or expert_rng is not None):
        raise ValueError("Interventions require an online rollout, never evaluation or demonstrations")
    override_indices = []
    spec = TASK_SPECS[task]
    h = int(spec["horizon"])
    act_dim = int(spec["action_dim"])
    _, info = env_w.reset(seed=reset_seed, options=options)
    pa = np.zeros(act_dim, dtype=np.float32)
    obs_seq = [pixel_obs_from_env(task, env_w, pa, 0, h)]
    acts = []
    ever = False
    tail: list[bool] = []

    was_training = agent.policy.training if agent is not None else False
    if agent is not None and deterministic:
        agent.policy.eval()
    try:
        for t in range(1, h + 1):
            if expert_rng is not None:
                a = expert_action(task, info, t, expert_rng)
            else:
                assert agent is not None
                inp = normalize_pixel_obs({k: v.unsqueeze(0) for k, v in obs_seq[-1].items()}, device, aug_pad=0)
                if deterministic:
                    a = agent.policy.actor(inp)[2].tanh().squeeze(0).cpu().numpy()
                else:
                    a = agent.policy.select_action(inp).squeeze(0).cpu().numpy()
            if intervene is not None:
                override = intervene(t, info)
                if override is not None:
                    a = np.asarray(override, dtype=np.float32).copy()
                    if a.shape != (act_dim,) or not np.isfinite(a).all():
                        raise ValueError("Invalid intervention action")
                    override_indices.append(t - 1)
            _, _, _, _, info = env_w.step(a)
            obs_seq.append(pixel_obs_from_env(task, env_w, a, t, h))
            acts.append(a.astype(np.float32))
            succ = bool(info["is_success"])
            ever = ever or succ
            tail.append(succ)
    finally:
        if agent is not None and deterministic:
            agent.policy.train(was_training)

    term = bool(tail[-1])
    held3 = bool(len(tail) >= 3 and all(tail[-3:]))
    ep_info = {
        "is_success": term,
        "terminal_success": term,
        "held3": held3,
        "ever_success": ever,
        "outcome": info.get("outcome"),
    }
    if intervene is not None:
        ep_info["interventions"] = override_indices
    return obs_seq, np.stack(acts), ep_info


@torch.no_grad()
def evaluate_pixel_policy(
    task: str,
    env_w,
    agent: MultiStepSAC,
    device: torch.device | str,
    *,
    seeds=EVAL_SEEDS,
    options: dict | None = None,
) -> dict:
    term = held3 = ever = 0
    for s in seeds:
        _, _, info = rollout_pixel_episode(
            task, env_w, s, agent, device, options=options, deterministic=True
        )
        term += int(info["terminal_success"])
        held3 += int(info["held3"])
        ever += int(info["ever_success"])
    n = len(seeds)
    return {"terminal": term, "held3": held3, "ever": ever, "n": n, "rate": float(term / n)}


def collect_pixel_demos_and_anchors(
    task: str,
    env_w,
    seed: int,
    *,
    demo_count: int = 15,
    anchor_count: int = 5,
    options: dict | None = None,
) -> tuple[PixelReplayBuffer, list[np.ndarray], list[int]]:
    spec = TASK_SPECS[task]
    h = int(spec["horizon"])
    buf = PixelReplayBuffer(
        capacity_episodes=max(1, demo_count),
        horizon=h,
        proprio_dim=proprio_dim_for_task(task),
        action_dim=int(spec["action_dim"]),
    )
    rng = np.random.default_rng(seed)
    anchors: list[np.ndarray] = []
    demo_seeds: list[int] = []
    for s in range(9101, 9450):
        if buf.size >= demo_count and len(anchors) >= anchor_count:
            break
        obs_seq, acts, info = rollout_pixel_episode(
            task, env_w, s, None, "cpu", options=options, expert_rng=rng
        )
        if not info["terminal_success"]:
            continue
        if len(anchors) < anchor_count:
            anchors.append(clip_from_pixel_obs(obs_seq, h))
        if buf.size < demo_count:
            buf.append(obs_seq, acts, 1.0)
            demo_seeds.append(s)
    if buf.size < demo_count or len(anchors) < anchor_count:
        raise RuntimeError(f"Insufficient pixel demos ({buf.size}/{demo_count}) or anchors ({len(anchors)}/{anchor_count}) on {task}")
    return buf, anchors, demo_seeds


def _critic_step_with_ood(agent: MultiStepSAC, batch: dict, ood_weight: float) -> tuple[dict, float]:
    fb = agent._prepare_forward_batch(batch, include_complementary_info=True)
    loss_td = agent._compute_loss_critic(fb)
    if ood_weight > 0.0:
        a_rand = torch.empty_like(fb["action"]).uniform_(-1.0, 1.0)
        q_rand = agent._critic_forward(
            observations=fb["state"],
            actions=a_rand,
            use_target=False,
            observation_features=fb["observation_feature"],
        )
        loss = loss_td + float(ood_weight) * (q_rand ** 2).mean()
    else:
        loss = loss_td
    agent.optimizers["critic"].zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.critic_ensemble.parameters(), max_norm=agent.config.grad_clip_norm)
    agent.optimizers["critic"].step()
    return fb, float(loss.item())


@dataclass(frozen=True)
class OnlineTuning:
    """Online-only parameters. BC decay counts actor updates, excluding warmup."""
    bc_weight: float = 5.0
    bc_decay_steps: int = 1000
    freeze_encoder: bool = False
    ood_weight: float = 0.05

    def __post_init__(self):
        if self.bc_decay_steps <= 0 or not all(
            math.isfinite(x) and x >= 0 for x in (self.bc_weight, self.ood_weight)
        ):
            raise ValueError("Invalid online BC/OOD schedule")

    def weight(self, actor_steps: int) -> float:
        return self.bc_weight * max(0.0, 1.0 - actor_steps / self.bc_decay_steps)


ONLINE_PROFILES = {
    "rlpd": OnlineTuning(bc_weight=0.0, ood_weight=0.0),
    "original": OnlineTuning(bc_weight=0.0),
    "bc": OnlineTuning(),
    "frozen_encoder": OnlineTuning(bc_weight=0.0, freeze_encoder=True),
    "bc_low_ood": OnlineTuning(ood_weight=0.01),
}


def visual_setup(profile, bc_steps=None, critic_steps=None, demo_pct=None):
    """Resolve warmup and replay budgets. RLPD is the no-BC simulation control."""
    if profile not in ONLINE_PROFILES:
        raise ValueError(f"Unknown visual profile {profile}")
    pure = profile == "rlpd"
    if pure and (bc_steps or critic_steps):
        raise ValueError("rlpd starts without supervised warmup. Select original or bc to use warmup.")
    bc = (0 if pure else 150) if bc_steps is None else bc_steps
    critic = (0 if pure else 250) if critic_steps is None else critic_steps
    pct = (50 if pure else 25) if demo_pct is None else demo_pct
    if min(bc, critic) < 0 or not 0 <= pct <= 100:
        raise ValueError("Invalid visual warmup or demonstration percentage")
    return bc, critic, pct


def demo_bc_error(means: torch.Tensor, actions: torch.Tensor, demo_mask: torch.Tensor) -> torch.Tensor:
    """Per-demo MSE on the squashed mean. Zero for an all-online minibatch."""
    errors = (means.tanh() - actions).square().mean(dim=-1)
    return (errors * demo_mask).sum() / demo_mask.sum().clamp_min(1)


def _actor_loss_with_bc(agent, fb, demo_mask, weight):
    # Same policy sample and dropout realization for the SAC and BC objectives.
    obs, feats = fb["state"], fb["observation_feature"]
    actions, log_probs, means = agent.policy.actor(obs, feats)
    q = agent._critic_forward(obs, actions, use_target=False, observation_features=feats)
    sac = (agent.temperature * log_probs - q.min(dim=0).values).mean()
    bc = demo_bc_error(means, fb["action"], demo_mask)
    return sac + weight * bc, bc


def train_pixel_updates(
    agent: MultiStepSAC,
    batches: Iterator[dict],
    n_updates: int,
    *,
    critic_only: bool = False,
    actor_every: int = 4,
    online_ood_weight: float | None = None,
    tuning: OnlineTuning = ONLINE_PROFILES["original"],
) -> dict[str, float]:
    """Keep the pretrained backbone frozen. Optionally hold the shared projections fixed."""
    params = []
    if tuning.freeze_encoder:
        params = [p for p in agent.critic_ensemble.encoder.parameters() if p.requires_grad]
    try:
        for p in params:
            p.requires_grad_(False)
        return _train_pixel_updates(
            agent, batches, n_updates, critic_only, actor_every, tuning,
            tuning.ood_weight if online_ood_weight is None else online_ood_weight,
        )
    finally:
        for p in params:
            p.requires_grad_(True)


def _train_pixel_updates(agent, batches, n_updates, critic_only, actor_every, tuning, online_ood_weight):
    last_losses: dict[str, float] = {}
    clip = agent.config.grad_clip_norm
    if actor_every < 1:
        raise ValueError("actor_every must be positive")
    for _ in range(int(n_updates)):
        batch = next(batches)
        fb, loss_c = _critic_step_with_ood(agent, batch, online_ood_weight)
        if not math.isfinite(loss_c):
            raise ValueError(f"Nonfinite visual critic loss: {loss_c}")
        last_losses["loss_critic"] = loss_c

        if not critic_only:
            agent.pixel_policy_clock = getattr(agent, "pixel_policy_clock", 0) + 1
        if not critic_only and agent.pixel_policy_clock % actor_every == 0:
            steps = getattr(agent, "pixel_actor_steps", 0)
            weight = tuning.weight(steps)
            if weight:
                loss_actor, bc = _actor_loss_with_bc(agent, fb, batch["demo_mask"], weight)
                last_losses["loss_bc"] = float(bc.detach())
            else:
                loss_actor = agent._compute_loss_actor(fb)
            last_losses["bc_weight"] = weight
            agent.optimizers["actor"].zero_grad()
            loss_actor.backward()
            torch.nn.utils.clip_grad_norm_(agent.policy.actor.parameters(), max_norm=clip)
            agent.optimizers["actor"].step()
            agent.pixel_actor_steps = steps + 1

            loss_temp = agent._compute_loss_temperature(fb)
            agent.optimizers["temperature"].zero_grad()
            loss_temp.backward()
            torch.nn.utils.clip_grad_norm_([agent.log_alpha], max_norm=clip)
            agent.optimizers["temperature"].step()

            la = float(loss_actor.item())
            lt = float(loss_temp.item())
            if not (math.isfinite(la) and math.isfinite(lt)):
                raise ValueError(f"Nonfinite visual actor/temp loss: {la}, {lt}")
            last_losses["loss_actor"] = la
            last_losses["loss_temperature"] = lt

        agent._update_target_networks()
        agent._optimization_step += 1
    return last_losses
