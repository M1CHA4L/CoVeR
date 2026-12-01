import argparse
import csv
import math
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from lerobot.lerobot_types import TransitionKey
from lerobot.rewards.topreward.configuration_topreward import TOPRewardConfig
from lerobot.rewards.topreward.modeling_topreward import TOPRewardModel
from lerobot.rewards.topreward.processor_topreward import TOPRewardEncoderProcessorStep


ROOT = Path(__file__).parent
INSTRUCTION = "Hold the cube at least 10 centimeters above its starting height at the end of the video."
VIDEO_KEY = "observation.images.paired_views"
MODEL_PATH = ROOT / "Qwen3-VL-2B-Instruct"


class VideoScorer:
    def __init__(self, device):
        config = TOPRewardConfig(
            vlm_name=str(MODEL_PATH), image_key=VIDEO_KEY, torch_dtype="bfloat16", fps=5
        )
        self.encoder = TOPRewardEncoderProcessorStep(
            vlm_name=str(MODEL_PATH), image_key=VIDEO_KEY, default_task=INSTRUCTION, max_frames=16, fps=5
        )
        self.model = TOPRewardModel(config).eval().to(device)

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
