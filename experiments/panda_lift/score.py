import argparse
import csv
import math
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F

from lerobot.lerobot_types import TransitionKey
from lerobot.rewards.topreward.configuration_topreward import TOPRewardConfig
from lerobot.rewards.topreward.modeling_topreward import TOPRewardModel
from lerobot.rewards.topreward.processor_topreward import TOPRewardEncoderProcessorStep


from cover.paths import MODEL_PATH, PANDA_LIFT_CLIPS_DIR as ROOT

INSTRUCTION = "Hold the cube at least 10 centimeters above its starting height at the end of the video."
VIDEO_KEY = "observation.images.paired_views"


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


class VideoScorer:
    def __init__(self, device):
        config = TOPRewardConfig(
            vlm_name=str(MODEL_PATH), image_key=VIDEO_KEY, torch_dtype="bfloat16", fps=5
        )
        self.encoder = TOPRewardEncoderProcessorStep(
            vlm_name=str(MODEL_PATH), image_key=VIDEO_KEY, default_task=INSTRUCTION, max_frames=16, fps=5
        )
        self.model = TOPRewardModel(config).eval().to(device)
        self._last_pooler_output = None
        self.model.model.model.visual.register_forward_hook(self._cache_visual_hook)

    def _cache_visual_hook(self, _module, _inputs, output):
        if hasattr(output, "pooler_output"):
            self._last_pooler_output = output.pooler_output.detach()
        elif isinstance(output, (tuple, list)):
            self._last_pooler_output = output[0].detach()
        else:
            self._last_pooler_output = output.detach()

    @torch.inference_mode()
    def score_and_feature(self, frames: np.ndarray) -> tuple[float, np.ndarray]:
        video = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).unsqueeze(0)
        encoded = self.encoder({TransitionKey.OBSERVATION: {VIDEO_KEY: video}})
        obs = encoded[TransitionKey.OBSERVATION]
        self._last_pooler_output = None
        score = self.model.compute_reward(obs).item()
        assert math.isfinite(score)
        if self._last_pooler_output is None:
            raise RuntimeError("Visual hook did not capture Qwen3-VL pooler_output")
        feature = pool_qwen_visual(self._last_pooler_output, obs["observation.topreward.video_grid_thw"])
        return score, feature

    @torch.inference_mode()
    def extract_feature(self, frames: np.ndarray) -> np.ndarray:
        clip = frames[-2:] if len(frames) >= 2 else frames
        video = torch.from_numpy(clip.copy()).permute(0, 3, 1, 2).unsqueeze(0)
        obs = self.encoder({TransitionKey.OBSERVATION: {VIDEO_KEY: video}})[TransitionKey.OBSERVATION]
        device = next(self.model.parameters()).device
        pv = obs["observation.topreward.pixel_values_videos"].to(device)
        grid = obs["observation.topreward.video_grid_thw"].to(device)
        out = self.model.model.model.visual(pv, grid_thw=grid)
        pooler = out.pooler_output if hasattr(out, "pooler_output") else out
        return pool_qwen_visual(pooler.detach(), grid)

    def __call__(self, frames: np.ndarray) -> float:
        video = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).unsqueeze(0)
        encoded = self.encoder({TransitionKey.OBSERVATION: {VIDEO_KEY: video}})
        score = self.model.compute_reward(encoded[TransitionKey.OBSERVATION]).item()
        assert math.isfinite(score)
        return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(8)
    scorer = VideoScorer(device)

    with (ROOT / "clips.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        start = time.perf_counter()
        frames = iio.imread(ROOT / row["clip"], index=None)
        score = scorer(frames)
        row["topreward_log_p_true"] = round(score, 6)
        row["seconds"] = round(time.perf_counter() - start, 3)
        print(row["clip"], row["oracle_success"], row["topreward_log_p_true"], row["seconds"], flush=True)

    with (ROOT / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, lineterminator="\n", fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "instruction.txt").write_text(INSTRUCTION + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
