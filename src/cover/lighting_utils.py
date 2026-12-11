import csv
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn as nn


def capture_base_lighting(model):
    """Snapshot the default MuJoCo scene and headlight parameters."""
    return {
        "light_pos": model.light_pos.copy(),
        "light_dir": model.light_dir.copy(),
        "light_diffuse": model.light_diffuse.copy(),
        "light_ambient": model.light_ambient.copy(),
        "light_specular": model.light_specular.copy(),
        "headlight_ambient": np.array(model.vis.headlight.ambient, dtype=np.float32, copy=True),
        "headlight_diffuse": np.array(model.vis.headlight.diffuse, dtype=np.float32, copy=True),
        "headlight_specular": np.array(model.vis.headlight.specular, dtype=np.float32, copy=True),
        "mat_specular": model.mat_specular.copy(),
        "mat_shininess": model.mat_shininess.copy(),
        "mat_reflectance": model.mat_reflectance.copy(),
    }


def apply_lighting(model, base, mode: str, rng=None):
    """Apply a named lighting condition to a MuJoCo model in place."""
    model.light_pos[:] = base["light_pos"]
    model.light_dir[:] = base["light_dir"]
    model.light_diffuse[:] = base["light_diffuse"]
    model.light_ambient[:] = base["light_ambient"]
    model.light_specular[:] = base["light_specular"]
    model.vis.headlight.ambient[:] = base["headlight_ambient"]
    model.vis.headlight.diffuse[:] = base["headlight_diffuse"]
    if "headlight_specular" in base:
        model.vis.headlight.specular[:] = base["headlight_specular"]
    if len(model.mat_specular) > 0 and "mat_specular" in base:
        model.mat_specular[:] = base["mat_specular"]
        model.mat_shininess[:] = base["mat_shininess"]
        model.mat_reflectance[:] = base["mat_reflectance"]

    if mode in ("none", "normal"):
        return
    if mode == "dim_cool":
        model.light_diffuse[0] = [0.30, 0.40, 0.62]
        model.light_diffuse[1] = [0.22, 0.30, 0.48]
        model.vis.headlight.ambient[:] = [0.16, 0.20, 0.28]
        model.vis.headlight.diffuse[:] = [0.18, 0.22, 0.32]
    elif mode == "bright_warm":
        model.light_pos[0] = [1.2, 0.8, 2.2]
        model.light_diffuse[0] = [1.35, 1.02, 0.68]
        model.light_diffuse[1] = [0.65, 0.52, 0.38]
        model.vis.headlight.ambient[:] = [0.62, 0.52, 0.38]
        model.vis.headlight.diffuse[:] = [0.55, 0.45, 0.32]
    elif mode == "side_shadow":
        model.light_diffuse[0] = [0.05, 0.05, 0.05]
        model.light_pos[1] = [-0.9, -0.7, 0.7]
        model.light_diffuse[1] = [1.45, 1.35, 1.15]
        model.vis.headlight.ambient[:] = [0.14, 0.14, 0.14]
        model.vis.headlight.diffuse[:] = [0.15, 0.15, 0.15]
    elif mode == "specular_glare":
        model.light_pos[0] = [0.46, 0.14, 0.16]
        model.light_dir[0] = [0.15, -0.75, -0.65]
        model.light_diffuse[0] = [2.4, 2.3, 2.1]
        model.light_specular[0] = [4.0, 4.0, 3.8]
        if len(model.light_pos) > 1:
            model.light_pos[1] = [0.58, -0.14, 0.14]
            model.light_dir[1] = [-0.50, 0.70, -0.50]
            model.light_diffuse[1] = [2.1, 2.0, 1.85]
            model.light_specular[1] = [3.8, 3.8, 3.5]
        model.vis.headlight.ambient[:] = [0.58, 0.56, 0.52]
        model.vis.headlight.diffuse[:] = [0.98, 0.95, 0.90]
        model.vis.headlight.specular[:] = [2.2, 2.2, 2.1]
        if len(model.mat_specular) > 0:
            model.mat_specular[:] = np.clip(np.maximum(base["mat_specular"] * 2.2, 0.85), 0.0, 1.0)
            model.mat_shininess[:] = np.clip(np.maximum(base["mat_shininess"] * 1.6, 0.88), 0.0, 1.0)
            metal_mask = base["mat_specular"] >= 0.4
            if np.any(metal_mask):
                model.mat_reflectance[metal_mask] = 0.35
    elif mode == "jitter":
        if rng is None:
            rng = np.random.default_rng()
        gain = float(rng.uniform(0.45, 1.45))
        tint = rng.uniform(0.75, 1.25, size=3).astype(np.float32)
        scale = gain * tint
        model.light_diffuse[:] = np.clip(base["light_diffuse"] * scale[None, :], 0.02, 2.0)
        model.vis.headlight.ambient[:] = np.clip(base["headlight_ambient"] * scale, 0.05, 1.0)
        model.vis.headlight.diffuse[:] = np.clip(base["headlight_diffuse"] * scale, 0.05, 1.0)
        model.light_pos[0, 0] = base["light_pos"][0, 0] + float(rng.uniform(-1.0, 1.0))
        model.light_pos[0, 1] = base["light_pos"][0, 1] + float(rng.uniform(-1.0, 1.0))
    else:
        raise ValueError(f"Unknown lighting mode: {mode}")


class StaticResNetClassifier:
    """HIL-SERL-style static binary classifier frozen after normal-lighting pretraining."""

    def __init__(self, feature_dim: int, lr: float = 5e-2, weight_decay: float = 1e-2, steps: int = 400):
        self.feature_dim = feature_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.steps = steps
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.head = nn.Linear(feature_dim, 1)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> float:
        x = torch.as_tensor(features, dtype=torch.float32)
        y = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(-1)
        pos = float((y > 0.5).sum().item())
        neg = float((y <= 0.5).sum().item())
        pos_weight = torch.tensor([max(1.0, neg / max(pos, 1.0))], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.head.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.head.train()
        for _ in range(self.steps):
            opt.zero_grad()
            loss = criterion(self.head(x), y)
            loss.backward()
            opt.step()
        self.head.eval()
        with torch.no_grad():
            preds = (self.head(x).squeeze(-1) >= 0.0).float()
            acc = float((preds == y.squeeze(-1)).float().mean().item())
        return acc

    @torch.inference_mode()
    def predict_proba(self, feature: np.ndarray) -> float:
        x = torch.as_tensor(feature, dtype=torch.float32).unsqueeze(0)
        return float(torch.sigmoid(self.head(x)).item())


def load_normal_clip_dataset(root: Path, embed):
    """Load existing normal-lighting demonstration clips and oracle labels from clips.csv."""
    features, labels = [], []
    with (root / "clips.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            clip_path = root / row["clip"]
            if clip_path.is_file():
                features.append(embed(iio.imread(clip_path, index=None)))
                labels.append(int(row["oracle_success"]))
    if not features:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.stack(features), np.asarray(labels, dtype=np.int64)


class _ScriptedLiftAction:
    def __init__(self, lift: float, release: float):
        self.logits = torch.tensor([[lift, release]], dtype=torch.float32)

    def actor(self, state):
        return None, None, self.logits


CANONICAL_SCENARIOS = {
    "held": (2.0, -2.0),
    "dropped": (2.0, 2.0),
    "partial": (0.0, -2.0),
    "no_lift": (-2.0, -2.0),
}


def fit_normal_classifier(root: Path, env, base_lighting, run_rollout_fn, positions, embed):
    """Collect normal-lighting rollouts across canonical outcomes and fit StaticResNetClassifier."""
    apply_lighting(env.model, base_lighting, "normal")
    clip_feats, clip_labels = load_normal_clip_dataset(root, embed)
    feats, labels = [], []
    for position in positions:
        for scenario, logits in CANONICAL_SCENARIOS.items():
            _, outcomes, feat = run_rollout_fn(
                env, position, _ScriptedLiftAction(*logits), None, None, embed=embed, deterministic=True
            )
            feats.append(feat)
            labels.append(outcomes["oracle_success"])
    feat_arr = np.stack(feats)
    label_arr = np.asarray(labels, dtype=np.int64)
    if len(clip_labels) > 0:
        feat_arr = np.concatenate([clip_feats, feat_arr], axis=0)
        label_arr = np.concatenate([clip_labels, label_arr], axis=0)
    clf = StaticResNetClassifier(feature_dim=feat_arr.shape[1])
    acc = clf.fit(feat_arr, label_arr)
    return clf, acc, len(label_arr)
