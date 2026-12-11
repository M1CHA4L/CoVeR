"""Frozen TOPReward score for synchronized USB front and side views."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.lerobot_types import TransitionKey
from lerobot.rewards.topreward.configuration_topreward import TOPRewardConfig
from lerobot.rewards.topreward.modeling_topreward import TOPRewardModel
from lerobot.rewards.topreward.processor_topreward import TOPRewardEncoderProcessorStep

INSTRUCTION = (
    "Fully insert the metal USB plug into the socket. At the end of the video the plug "
    "must be seated all the way in, not hovering, partly inserted, or pressed against the rim."
)
VIDEO_KEY = "observation.images.paired_views"
VALID_FEATURE_MODES = ("visual", "llm_hidden", "visual_llm")


def _l2_unit_float32(arr: np.ndarray) -> np.ndarray:
    vec = np.asarray(arr, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def pool_qwen_visual(pooler_output: torch.Tensor, grid_thw: torch.Tensor) -> np.ndarray:
    """Pool terminal two-view Qwen3-VL visual patch embeddings into a unit-norm feature."""
    t_dim, h_raw, w_raw = [int(x) for x in grid_thw[0].tolist()]
    h_dim, w_dim = h_raw // 2, w_raw // 2
    grid = pooler_output.float().reshape(t_dim, h_dim, w_dim, -1)[-1]
    half_w = w_dim // 2
    left = grid[:, :half_w, :].permute(2, 0, 1).unsqueeze(0)
    right = grid[:, half_w:, :].permute(2, 0, 1).unsqueeze(0)
    pooled = [
        F.normalize(F.adaptive_avg_pool2d(view, (2, 2)).flatten(), dim=0)
        for view in (left, right)
    ]
    return F.normalize(torch.cat(pooled, dim=0), dim=0).cpu().numpy().astype(np.float32)


def pool_qwen_single_view(pooler_output: torch.Tensor, grid_thw: torch.Tensor) -> np.ndarray:
    """Pool terminal single-view Qwen3-VL visual patch embeddings into a unit-norm feature."""
    t_dim, h_raw, w_raw = [int(x) for x in grid_thw[0].tolist()]
    h_dim, w_dim = h_raw // 2, w_raw // 2
    grid = pooler_output.float().reshape(t_dim, h_dim, w_dim, -1)[-1]
    pooled = F.adaptive_avg_pool2d(grid.permute(2, 0, 1).unsqueeze(0), (2, 2)).flatten()
    return F.normalize(pooled, dim=0).cpu().numpy().astype(np.float32)


def combine_qwen_features(
    visual_feat: np.ndarray | None,
    llm_hidden: torch.Tensor | np.ndarray | None,
    feature_mode: str,
) -> np.ndarray:
    """Build unit-norm float32 feature for Qwen3-VL visual, decoder hidden state, or balanced concat."""
    if feature_mode not in VALID_FEATURE_MODES:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")
    if feature_mode == "visual":
        if visual_feat is None:
            raise ValueError("visual_feat is required when feature_mode='visual'")
        return _l2_unit_float32(visual_feat)

    if llm_hidden is None:
        raise ValueError(f"llm_hidden is required when feature_mode={feature_mode!r}")
    if isinstance(llm_hidden, torch.Tensor):
        if llm_hidden.ndim == 2 and llm_hidden.shape[0] == 1:
            hid_t = llm_hidden[0]
        elif llm_hidden.ndim == 1:
            hid_t = llm_hidden
        else:
            raise ValueError(f"Expected 1-D or batch-1 2-D llm_hidden tensor, got shape {tuple(llm_hidden.shape)}")
        hid_np = hid_t.detach().float().cpu().numpy()
    else:
        hid_arr = np.asarray(llm_hidden, dtype=np.float32)
        if hid_arr.ndim == 2 and hid_arr.shape[0] == 1:
            hid_np = hid_arr[0]
        elif hid_arr.ndim == 1:
            hid_np = hid_arr
        else:
            raise ValueError(f"Expected 1-D or batch-1 2-D llm_hidden array, got shape {hid_arr.shape}")
    hid_unit = _l2_unit_float32(hid_np)
    if feature_mode == "llm_hidden":
        return hid_unit

    if visual_feat is None:
        raise ValueError("visual_feat is required when feature_mode='visual_llm'")
    vis_unit = _l2_unit_float32(visual_feat)
    return _l2_unit_float32(np.concatenate([vis_unit, hid_unit], axis=0))


class USBScorer:
    def __init__(self, model_path, device):
        config = TOPRewardConfig(
            vlm_name=str(model_path), image_key=VIDEO_KEY, device=str(device),
            torch_dtype="bfloat16", fps=5,
        )
        self.encoder = TOPRewardEncoderProcessorStep(
            vlm_name=str(model_path), image_key=VIDEO_KEY, default_task=INSTRUCTION, max_frames=16, fps=5,
        )
        self.model = TOPRewardModel(config).eval().to(device)
        self._last_pooler_output = None
        self._last_llm_hidden = None
        self.model.model.model.visual.register_forward_hook(self._cache_visual_hook)
        self.model.model.model.language_model.norm.register_forward_hook(self._cache_llm_hidden_hook)

    def _cache_visual_hook(self, _module, _inputs, output):
        if hasattr(output, "pooler_output"):
            self._last_pooler_output = output.pooler_output.detach()
        elif isinstance(output, (tuple, list)):
            self._last_pooler_output = output[0].detach()
        else:
            self._last_pooler_output = output.detach()

    def _cache_llm_hidden_hook(self, _module, _inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if hidden.ndim >= 3 and hidden.shape[1] >= 2:
            self._last_llm_hidden = hidden[0, -2, :].detach()
        elif hidden.ndim == 2 and hidden.shape[0] >= 2:
            self._last_llm_hidden = hidden[-2, :].detach()
        else:
            self._last_llm_hidden = None

    @torch.inference_mode()
    def score_and_feature(
        self,
        video,
        instruction: str | None = None,
        *,
        feature_mode: str = "visual",
        two_view: bool = True,
    ):
        if feature_mode not in VALID_FEATURE_MODES:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")
        frames = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0)
        payload = {TransitionKey.OBSERVATION: {VIDEO_KEY: frames}}
        if instruction is not None:
            payload[TransitionKey.COMPLEMENTARY_DATA] = {"task": instruction}
        inputs = self.encoder(payload)
        obs = inputs[TransitionKey.OBSERVATION]
        self._last_pooler_output = None
        self._last_llm_hidden = None
        value = self.model.compute_reward(obs).item()
        if not math.isfinite(value):
            raise ValueError("Non-finite TOPReward score")
        vis_feat = None
        if feature_mode in ("visual", "visual_llm"):
            if self._last_pooler_output is None:
                raise RuntimeError("Visual hook did not capture Qwen3-VL pooler_output")
            grid = obs["observation.topreward.video_grid_thw"]
            vis_feat = pool_qwen_visual(self._last_pooler_output, grid) if two_view else pool_qwen_single_view(self._last_pooler_output, grid)
        if feature_mode in ("llm_hidden", "visual_llm") and self._last_llm_hidden is None:
            raise RuntimeError("LLM norm hook did not capture Qwen3-VL token -2 hidden state")
        feature = combine_qwen_features(vis_feat, self._last_llm_hidden, feature_mode)
        return value, feature

    @torch.inference_mode()
    def extract_feature(self, video):
        clip = video[-2:] if len(video) >= 2 else video
        frames = torch.from_numpy(clip.copy()).permute(0, 3, 1, 2).unsqueeze(0)
        obs = self.encoder({TransitionKey.OBSERVATION: {VIDEO_KEY: frames}})[TransitionKey.OBSERVATION]
        device = next(self.model.parameters()).device
        pv = obs["observation.topreward.pixel_values_videos"].to(device)
        grid = obs["observation.topreward.video_grid_thw"].to(device)
        out = self.model.model.model.visual(pv, grid_thw=grid)
        pooler = out.pooler_output if hasattr(out, "pooler_output") else out
        return pool_qwen_visual(pooler.detach(), grid)

    @torch.inference_mode()
    def __call__(self, video):
        frames = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0)
        inputs = self.encoder({TransitionKey.OBSERVATION: {VIDEO_KEY: frames}})
        value = self.model.compute_reward(inputs[TransitionKey.OBSERVATION]).item()
        if not math.isfinite(value):
            raise ValueError("Non-finite TOPReward score")
        return value
