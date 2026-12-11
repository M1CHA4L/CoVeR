import csv
import math

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel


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


class _ViTPairedViewFeatures:
    """Paired-view terminal visual feature extractor for frozen ViT backbones."""

    def __init__(self, model, processor, device="cuda", pool_mode="spatial"):
        if pool_mode not in ("spatial", "cls"):
            raise ValueError(f"Unsupported pool_mode: {pool_mode}")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.pool_mode = pool_mode
        self.model = model.eval().to(device=self.device, dtype=self.dtype)
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0))
        mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(processor.image_std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.mean = mean
        self.std = std

    @torch.inference_mode()
    def __call__(self, frames):
        last = frames[-1]
        half_w = last.shape[1] // 2
        pair = np.stack((last[:, :half_w], last[:, half_w:]))
        tensor = torch.from_numpy(pair).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        resized = F.interpolate(tensor, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        pixel_values = ((resized - self.mean) / self.std).to(self.dtype)
        hidden = self.model(pixel_values=pixel_values).last_hidden_state
        cls = F.normalize(hidden[:, 0, :].float(), dim=-1)
        if self.pool_mode == "cls":
            view_feat = cls
        else:
            patches = hidden[:, 1 + self.n_reg :, :].float()
            grid_size = math.isqrt(patches.shape[1])
            grid = patches.reshape(2, grid_size, grid_size, -1).permute(0, 3, 1, 2)
            spatial = F.normalize(F.adaptive_avg_pool2d(grid, (2, 2)).flatten(1), dim=-1)
            view_feat = F.normalize(torch.cat((cls, spatial), dim=-1), dim=-1)
        return F.normalize(view_feat.flatten(), dim=0).cpu().numpy().astype(np.float32)


class DINOv2VideoFeatures(_ViTPairedViewFeatures):
    """Frozen DINOv2-Small paired-view visual feature extractor."""

    def __init__(self, device="cuda", pool_mode="spatial", model_id="facebook/dinov2-small"):
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id)
        super().__init__(model, processor, device=device, pool_mode=pool_mode)


class CLIPVideoFeatures(_ViTPairedViewFeatures):
    """Frozen CLIP-ViT-B/16 vision encoder paired-view feature extractor."""

    def __init__(self, device="cuda", pool_mode="spatial", model_id="openai/clip-vit-base-patch16"):
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = CLIPVisionModel.from_pretrained(model_id)
        super().__init__(model, processor, device=device, pool_mode=pool_mode)


def build_feature_backbone(name: str, device: str = "cuda"):
    if name == "resnet10":
        return FrozenVideoFeatures()
    if name == "dinov2":
        return DINOv2VideoFeatures(device=device, pool_mode="spatial")
    if name == "dinov2_cls":
        return DINOv2VideoFeatures(device=device, pool_mode="cls")
    if name == "clip":
        return CLIPVideoFeatures(device=device, pool_mode="spatial")
    if name == "clip_cls":
        return CLIPVideoFeatures(device=device, pool_mode="cls")
    raise ValueError(f"Unsupported feature backbone: {name}")
