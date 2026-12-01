import csv

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel


class FrozenVideoFeatures:
    def __init__(self):
        self.model = AutoModel.from_pretrained(
            "lerobot/resnet10", revision="60e4365989619db6365ba92b1169d5dcc143d165", trust_remote_code=True
        ).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, frames):
        front, wrist = np.split(frames[-3:], 2, axis=2)
        views = np.concatenate((front, wrist))
        tensor = torch.from_numpy(views).permute(0, 3, 1, 2).float() / 255
        hidden = self.model((tensor - self.mean) / self.std, output_hidden_states=True).hidden_states[-3]
        spatial = F.adaptive_avg_pool2d(hidden, (6, 6)).reshape(2, 3, -1).mean(dim=1)
        return F.normalize(F.normalize(spatial, dim=1).flatten(), dim=0).numpy()


def positive_anchors(root, embed):
    with (root / "clips.csv").open(newline="") as file:
        return [
            embed(iio.imread(root / row["clip"], index=None))
            for row in csv.DictReader(file)
            if row["case"] == "held"
        ]
