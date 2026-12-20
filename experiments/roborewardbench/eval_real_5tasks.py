"""Evaluate CoVeR 1.0/2.0/3.0 and 4 frozen visual backbones across 5 real-world RoboRewardBench tasks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
from functools import partial
import json
import math
from pathlib import Path
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pilot import grouped_split, video_frames  # noqa: E402

from cover.online_head_verify import DualSpeedCoVeR, FastDualKernelEnsemble
from cover.paths import (
    MODEL_PATH,
    ROBOREWARD_5TASKS_CACHE,
    ROBOREWARD_PILOT_CACHE as PILOT_CACHE,
)
from cover.risk_verify import RiskAwareRewards
from cover.usb_perception import USBScorer, VIDEO_KEY

TASKS = {
    "austin_sirius_dataset_converted_externally_to_rlds": "insert the blue gear onto the right peg, followed by the red gear.",
    "berkeley_autolab_ur5": "put the ranch bottle into the pot",
    "stanford_hydra_dataset_converted_externally_to_rlds": "make a piece of toast with the oven.",
    "ucsd_pick_and_place_dataset_converted_externally_to_rlds": "place the pot in the sink",
    "roboturk": "layout laundry",
}
SHORT_NAME = {
    "austin_sirius_dataset_converted_externally_to_rlds": "austin_franka_gear",
    "berkeley_autolab_ur5": "berkeley_ur5_bottle",
    "stanford_hydra_dataset_converted_externally_to_rlds": "stanford_hydra_toast",
    "ucsd_pick_and_place_dataset_converted_externally_to_rlds": "ucsd_pick_pot_sink",
    "roboturk": "roboturk_laundry",
}


def read_url(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read()


def prepare_5tasks(out_root: Path):
    """Fetch metadata for the 5 real tasks, reuse pilot videos, and download missing videos."""
    out_root.mkdir(parents=True, exist_ok=True)
    pilot_manifest = json.loads((PILOT_CACHE / "manifest.json").read_text())
    repo = pilot_manifest["repo"]
    revision = pilot_manifest["revision"]
    manifest_path = out_root / "manifest.json"
    if manifest_path.is_file():
        rows = json.loads(manifest_path.read_text())["rows"]
    else:
        prefix = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/test/"
        metadata = [json.loads(line) for line in read_url(prefix + "metadata.jsonl").splitlines()]
        rows = []
        for row in metadata:
            source = row["file_name"].split("/")[0]
            if TASKS.get(source) != row["task"].strip().lower():
                continue
            rows.append({"source": source, **{k: row[k] for k in ("file_name", "task", "reward")}})
        manifest_path.write_text(
            json.dumps({"repo": repo, "revision": revision, "rows": rows}, indent=2) + "\n", encoding="utf-8"
        )

    prefix = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/test/"
    for row in rows:
        key = row["file_name"]
        dst = out_root / "videos" / key
        src = PILOT_CACHE / "videos" / key
        if not dst.is_file() and src.is_file() and src.stat().st_size > 0:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)

    missing = [r for r in rows if not ((out_root / "videos" / r["file_name"]).is_file() and (out_root / "videos" / r["file_name"]).stat().st_size > 0)]
    if missing:
        print(f"Downloading {len(missing)} new real-world videos into {out_root / 'videos'}...", flush=True)

        def download(row):
            key = row["file_name"]
            path = out_root / "videos" / key
            if path.is_file() and path.stat().st_size > 0:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            for attempt in range(3):
                try:
                    with urlopen(prefix + quote(key, safe="/"), timeout=25) as resp, part.open("wb") as out:
                        shutil.copyfileobj(resp, out)
                    break
                except (TimeoutError, URLError) as exc:
                    if (isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429) or attempt == 2:
                        raise
                    time.sleep(1 + attempt)
            if not part.stat().st_size:
                raise RuntimeError(f"Empty video: {key}")
            part.replace(path)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for n, _ in enumerate(pool.map(download, missing), start=1):
                if n % 25 == 0 or n == len(missing):
                    print(f"Downloaded {n}/{len(missing)}", flush=True)
    print("Task counts:", Counter(SHORT_NAME[r["source"]] for r in rows), flush=True)
    return rows


class SingleViewViT:
    """Single-view frozen ViT feature extractor (CLS + 2x2 spatial patch pool)."""

    def __init__(self, kind: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if kind == "dinov2":
            model_id = "facebook/dinov2-small"
            proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
            model = AutoModel.from_pretrained(model_id, local_files_only=True)
        elif kind == "clip":
            model_id = "openai/clip-vit-base-patch16"
            proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
            model = CLIPVisionModel.from_pretrained(model_id, local_files_only=True)
        else:
            raise ValueError(kind)
        self.model = model.eval().to(device=self.device, dtype=self.dtype)
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0))
        self.mean = torch.tensor(proc.image_mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        last = frames[-1]
        tensor = torch.from_numpy(last).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        resized = F.interpolate(tensor, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        px = ((resized - self.mean) / self.std).to(self.dtype)
        hidden = self.model(pixel_values=px).last_hidden_state
        cls = F.normalize(hidden[:, 0, :].float(), dim=-1)
        patches = hidden[:, 1 + self.n_reg :, :].float()
        g = math.isqrt(patches.shape[1])
        grid = patches.reshape(1, g, g, -1).permute(0, 3, 1, 2)
        sp = F.normalize(F.adaptive_avg_pool2d(grid, (2, 2)).flatten(1), dim=-1)
        feat = F.normalize(torch.cat((cls, sp), dim=-1).squeeze(0), dim=0)
        return feat.cpu().numpy().astype(np.float32)


class SingleViewResNet10:
    """Single-view frozen ResNet-10 extractor (last 3 frames, 6x6 spatial pool)."""

    def __init__(self):
        self.model = AutoModel.from_pretrained(
            "lerobot/resnet10",
            revision="60e4365989619db6365ba92b1169d5dcc143d165",
            trust_remote_code=True,
            local_files_only=True,
        ).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        clip = frames[-3:]
        t = torch.from_numpy(clip.copy()).permute(0, 3, 1, 2).float() / 255.0
        hidden = self.model((t - self.mean) / self.std, output_hidden_states=True).hidden_states[-3]
        spatial = F.adaptive_avg_pool2d(hidden, (6, 6)).mean(dim=0).flatten()
        return F.normalize(spatial, dim=0).cpu().numpy().astype(np.float32)


def bench_fn(fn, sample_clip: np.ndarray, *, gpu_sync: bool = True) -> dict:
    for _ in range(8):
        fn(sample_clip)
    ts = []
    for _ in range(40):
        if gpu_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(sample_clip)
        if gpu_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {"mean_ms": float(np.mean(ts)), "p95_ms": float(np.percentile(ts, 95))}


def extract_all_features(out_root: Path, rows: list[dict]):
    feat_path = out_root / "features_all.npz"
    lat_path = out_root / "backbone_latency.json"
    if feat_path.is_file() and lat_path.is_file():
        with np.load(feat_path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        return data, json.loads(lat_path.read_text())

    pilot_rows = json.loads((PILOT_CACHE / "manifest.json").read_text())["rows"]
    with np.load(PILOT_CACHE / "scores.npz", allow_pickle=False) as pf:
        pilot_map = {r["file_name"]: (float(pf["scores"][i]), pf["features"][i]) for i, r in enumerate(pilot_rows)}

    print(f"Decoding {len(rows)} real robot videos...", flush=True)
    clips = [video_frames(out_root / "videos" / r["file_name"]) for r in rows]
    sample_clip = clips[0]

    # 1. Qwen3-VL TOPReward scores + single-view 8192-D visual features
    from lerobot.lerobot_types import TransitionKey

    scorer = USBScorer(MODEL_PATH, torch.device("cuda"))
    scores = np.empty(len(rows), dtype=np.float64)
    f_qwen = np.empty((len(rows), 8192), dtype=np.float32)

    @torch.inference_mode()
    def run_qwen_visual_only(vid, vlm):
        clip = vid[-2:] if len(vid) >= 2 else vid
        frames = torch.from_numpy(clip.copy()).permute(0, 3, 1, 2).unsqueeze(0)
        obs = vlm.encoder({TransitionKey.OBSERVATION: {VIDEO_KEY: frames}})[TransitionKey.OBSERVATION]
        pv = obs["observation.topreward.pixel_values_videos"].to("cuda")
        grid = obs["observation.topreward.video_grid_thw"].to("cuda")
        out = vlm.model.model.model.visual(pv, grid_thw=grid)
        pooler = out.pooler_output if hasattr(out, "pooler_output") else out
        t, h, w = grid[0].tolist()
        last = pooler.float().reshape(int(t), int(h) // 2, int(w) // 2, -1)[-1]
        pooled = F.adaptive_avg_pool2d(last.permute(2, 0, 1), (2, 2)).flatten()
        return F.normalize(pooled, dim=0).cpu().numpy().astype(np.float32)

    latencies = {"qwen_vl_visual": bench_fn(partial(run_qwen_visual_only, vlm=scorer), sample_clip, gpu_sync=True)}
    with torch.inference_mode():
        need = [i for i, r in enumerate(rows) if r["file_name"] not in pilot_map]
        print(f"Scoring {len(need)} new videos with Qwen3-VL-2B (reusing {len(rows)-len(need)})...", flush=True)
        for i, r in enumerate(rows):
            if r["file_name"] in pilot_map:
                scores[i], f_qwen[i] = pilot_map[r["file_name"]]
                continue
            frames = torch.from_numpy(clips[i]).permute(0, 3, 1, 2).unsqueeze(0)
            obs = scorer.encoder({
                TransitionKey.OBSERVATION: {VIDEO_KEY: frames},
                TransitionKey.COMPLEMENTARY_DATA: {"task": r["task"]},
            })[TransitionKey.OBSERVATION]
            scorer._last_pooler_output = None
            scores[i] = float(scorer.model.compute_reward(obs).item())
            og = scorer._last_pooler_output
            t, h, w = obs["observation.topreward.video_grid_thw"][0].tolist()
            last = og.float().reshape(int(t), int(h) // 2, int(w) // 2, -1)[-1]
            pooled = F.adaptive_avg_pool2d(last.permute(2, 0, 1), (2, 2)).flatten()
            f_qwen[i] = F.normalize(pooled, dim=0).cpu().numpy().astype(np.float32)
    del scorer
    gc.collect()
    torch.cuda.empty_cache()

    # 2. DINOv2-Small, CLIP-ViT-B/16, ResNet-10
    bb_dino = SingleViewViT("dinov2", "cuda")
    latencies["dinov2"] = bench_fn(bb_dino, sample_clip, gpu_sync=True)
    f_dino = np.stack([bb_dino(c) for c in clips]).astype(np.float32)
    del bb_dino
    gc.collect()
    torch.cuda.empty_cache()

    bb_clip = SingleViewViT("clip", "cuda")
    latencies["clip"] = bench_fn(bb_clip, sample_clip, gpu_sync=True)
    f_clip = np.stack([bb_clip(c) for c in clips]).astype(np.float32)
    del bb_clip
    gc.collect()
    torch.cuda.empty_cache()

    bb_r10 = SingleViewResNet10()
    latencies["resnet10"] = bench_fn(bb_r10, sample_clip, gpu_sync=False)
    f_r10 = np.stack([bb_r10(c) for c in clips]).astype(np.float32)
    del bb_r10

    data = {"scores": scores, "qwen_vl": f_qwen, "dinov2": f_dino, "clip": f_clip, "resnet10": f_r10}
    np.savez_compressed(feat_path, **data)
    lat_path.write_text(json.dumps(latencies, indent=2) + "\n", encoding="utf-8")
    return data, latencies


class ReplayArray:
    def __init__(self, size: int):
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.ones(size, dtype=bool)
        self.truncateds = np.zeros(size, dtype=bool)


def conformal_threshold(head: DualSpeedCoVeR, alpha: float = 0.05) -> float:
    if head.head.alphas is None:
        return 0.15
    neg_scores = []
    for feat, lbl in zip(head.head.features, head.head.labels, strict=True):
        if lbl == 0:
            mean, std, _ = head.head.predict(feat)
            neg_scores.append(mean - head.lcb_beta * std)
    if len(neg_scores) < 3:
        return 0.15
    neg_scores.sort()
    k = min(len(neg_scores), math.ceil((1.0 - alpha) * (len(neg_scores) + 1)))
    return max(0.0, float(neg_scores[k - 1]))


def conformal_purify(head: DualSpeedCoVeR, replay: ReplayArray) -> int:
    q_conf = conformal_threshold(head)
    nov_thr = head.effective_novelty_threshold()
    revoked = 0
    for term in head.terminals.values():
        old = float(replay.rewards[term.index])
        if term.confirmed_label is not None:
            new_r = float(term.confirmed_label)
        elif head.head.alphas is None:
            continue
        else:
            mean, std, nov = head.head.predict(term.feature)
            pess = mean - head.lcb_beta * std
            if nov > nov_thr or pess <= q_conf:
                new_r = 0.0
            else:
                new_r = old
        if old >= 0.5 and new_r < 0.5:
            replay.rewards[term.index] = new_r
            revoked += 1
        elif term.confirmed_label == 1 and old < 0.5:
            replay.rewards[term.index] = 1.0
    return revoked


def predict_conformal(head: DualSpeedCoVeR, feat: np.ndarray, score: float, threshold: float) -> bool:
    if head.head.alphas is None or head.n_neg < 3:
        return bool(head.propose(feat, score, threshold)[0])
    q_conf = conformal_threshold(head)
    mean, std, nov = head.head.predict(feat)
    return bool((mean - head.lcb_beta * std) > q_conf and nov <= head.effective_novelty_threshold())


def clf_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    acc = float((pred == truth).mean())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if (tp > 0) else 0.0
    return {"acc": acc, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "true_pos": int(truth.sum())}


def run_benchmark_a(rows, data, latencies):
    """4-backbone comparison across all 5 real-world tasks."""
    labels = np.array([r["reward"] == 5 for r in rows])
    near_mask = np.array([r["reward"] == 4 for r in rows])
    scores = data["scores"]
    per_task = defaultdict(dict)

    for src in sorted(TASKS):
        indices = [i for i, r in enumerate(rows) if r["source"] == src]
        anchors, stream, held = grouped_split(rows, indices)
        threshold = float(np.nextafter(scores[anchors].min(), -np.inf))

        for bb in ("dinov2", "clip", "qwen_vl", "resnet10"):
            F_mat = data[bb]
            # 1. Full-stream upper bound
            head = FastDualKernelEnsemble(seed=0)
            for idx in anchors + stream:
                head.add_label(F_mat[idx], int(labels[idx]))
            preds = np.array([head.predict(F_mat[i])[0] > 0.0 for i in held], dtype=bool)
            novs = np.array([head.predict(F_mat[i])[2] for i in held])
            m_full = clf_metrics(preds, labels[held])
            m_full["near_miss_fp"] = int((preds & near_mask[held]).sum())
            m_full["near_misses"] = int(near_mask[held].sum())
            m_full["novelty_p95"] = float(np.percentile(novs, 95))

            # 2. Online DualSpeedCoVeR targeted_history @ B=16 (10 seeds)
            e = F_mat[anchors]
            dmat = np.maximum(0.0, 1.0 - e @ e.T)
            np.fill_diagonal(dmat, np.inf)
            radius = float(np.median(dmat.min(axis=1)) / 2)
            seed_rows = []
            for seed in range(19, 29):
                rng = np.random.default_rng(seed)
                order = rng.permutation(stream)
                slots = set(rng.choice(len(order), 16, replace=False).tolist())
                cov = DualSpeedCoVeR(radius, 0.1, seed=seed)
                for a_vec in e:
                    cov.add_label(a_vec, 1)
                rep = ReplayArray(len(order))
                iss = np.zeros(len(order), dtype=bool)
                for t, idx in enumerate(order):
                    pr = cov.propose(F_mat[idx], scores[idx], threshold)[0]
                    conf = None
                    if t in slots:
                        cand = cov.history_candidate(rep)
                        if cand is None:
                            conf = int(labels[idx])
                            cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                            pr = conf
                        else:
                            cov.confirm_history(cand, int(labels[order[cand.index]]))
                        cov.relabel(rep)
                    rep.rewards[t] = pr
                    cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
                    iss[t] = bool(pr)
                h_pred = np.array([cov.propose(F_mat[i], scores[i], threshold)[0] for i in held], dtype=bool)
                hm = clf_metrics(h_pred, labels[held])
                hm["replay_fp"] = clf_metrics(rep.rewards >= 0.5, labels[order])["fp"]
                hm["issued_fp"] = clf_metrics(iss, labels[order])["fp"]
                hm["near_miss_fp"] = int((h_pred & near_mask[held]).sum())
                seed_rows.append(hm)

            per_task[SHORT_NAME[src]][bb] = {
                "dim": int(F_mat.shape[1]),
                "latency_ms": latencies[bb if bb != "qwen_vl" else "qwen_vl_visual"],
                "full_stream_holdout": m_full,
                "online_b16_10seeds": {k: float(np.mean([r[k] for r in seed_rows])) for k in seed_rows[0]},
            }
    return dict(per_task)


def run_benchmark_b(rows, data):
    """6-method algorithm ablation across all 5 real-world tasks."""
    labels = np.array([r["reward"] == 5 for r in rows])
    near_mask = np.array([r["reward"] == 4 for r in rows])
    scores = data["scores"]
    arms = (
        "raw_vlm",
        "knn_cover_v1",
        "cover_v2_current",
        "cover_v2_targeted",
        "cover_v3_active_conformal",
        "cover_v3_delayed10",
    )
    all_rows = []
    for bb in ("dinov2", "qwen_vl"):
        F_mat = data[bb]
        for src in sorted(TASKS):
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            threshold = float(np.nextafter(scores[anchors].min(), -np.inf))
            e = F_mat[anchors]
            dmat = np.maximum(0.0, 1.0 - e @ e.T)
            np.fill_diagonal(dmat, np.inf)
            radius = float(np.median(dmat.min(axis=1)) / 2)

            for seed in range(19, 29):
                for budget in (8, 16):
                    rng = np.random.default_rng(seed)
                    order = rng.permutation(stream)
                    slots = set(rng.choice(len(order), budget, replace=False).tolist())
                    for arm in arms:
                        if arm == "cover_v3_delayed10" and budget != 16:
                            continue
                        rep = ReplayArray(len(order))
                        iss = np.zeros(len(order), dtype=bool)
                        queries = hist_q = revoked = peak_rfp = 0

                        if arm == "raw_vlm":
                            for t, idx in enumerate(order):
                                r = int(scores[idx] > threshold)
                                rep.rewards[t] = r
                                iss[t] = bool(r)
                            h_pred = np.array([scores[i] > threshold for i in held], dtype=bool)
                        elif arm == "knn_cover_v1":
                            cov = RiskAwareRewards(radius, 0.1, gray_width=0.5, gray_probability=1.0)
                            for a_vec in e:
                                cov.add_label(a_vec, 1)
                            for t, idx in enumerate(order):
                                pr = cov.propose(F_mat[idx], scores[idx], threshold)[0]
                                conf = None
                                if t in slots:
                                    queries += 1
                                    cand = cov.history_candidate(rep)
                                    if cand is None:
                                        conf = int(labels[idx])
                                        cov.add_label(F_mat[idx], conf)
                                        pr = conf
                                    else:
                                        cov.confirm_history(cand, int(labels[order[cand.index]]))
                                        hist_q += 1
                                    rv, _ = cov.relabel(rep)
                                    revoked += rv
                                rep.rewards[t] = pr
                                cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
                                iss[t] = bool(pr)
                            h_pred = np.array([cov.propose(F_mat[i], scores[i], threshold)[0] for i in held], dtype=bool)
                        elif arm in ("cover_v2_current", "cover_v2_targeted"):
                            cov = DualSpeedCoVeR(radius, 0.1, seed=seed)
                            for a_vec in e:
                                cov.add_label(a_vec, 1)
                            for t, idx in enumerate(order):
                                pr = cov.propose(F_mat[idx], scores[idx], threshold)[0]
                                conf = None
                                if t in slots:
                                    queries += 1
                                    cand = cov.history_candidate(rep) if arm == "cover_v2_targeted" else None
                                    if cand is None:
                                        conf = int(labels[idx])
                                        cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                                        pr = conf
                                    else:
                                        cov.confirm_history(cand, int(labels[order[cand.index]]))
                                        hist_q += 1
                                    rv, _ = cov.relabel(rep)
                                    revoked += rv
                                rep.rewards[t] = pr
                                cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
                                iss[t] = bool(pr)
                            h_pred = np.array([cov.propose(F_mat[i], scores[i], threshold)[0] for i in held], dtype=bool)
                        else:
                            # cover_v3_active_conformal (delay=0) or cover_v3_delayed10 (delay=10)
                            delay = 10 if arm == "cover_v3_delayed10" else 0
                            cov = DualSpeedCoVeR(radius, 0.1, seed=seed)
                            for a_vec in e:
                                cov.add_label(a_vec, 1)
                            pending = []  # (deliver_t, replay_t, feat, truth, is_hist, prov)
                            pending_idx = set()
                            hist_interval = max(2, len(order) // max(1, budget // 2))
                            for t, idx in enumerate(order):
                                due = [p for p in pending if p[0] <= t]
                                pending = [p for p in pending if p[0] > t]
                                for _, r_t, fv, tr_lbl, is_h, pr_was in due:
                                    pending_idx.discard(r_t)
                                    cov.terminals[r_t].confirmed_label = tr_lbl
                                    if is_h:
                                        cov.confirm_history(cov.terminals[r_t], tr_lbl)
                                    else:
                                        cov.add_label(fv, tr_lbl, hard=(pr_was != tr_lbl))
                                    revoked += conformal_purify(cov, rep)

                                pr, prob, _ = cov.propose(F_mat[idx], scores[idx], threshold)
                                conf = None
                                want_cur = (prob >= 0.99 or (pr == 1 and rng.random() < prob))
                                if queries < budget and want_cur:
                                    queries += 1
                                    if delay == 0:
                                        conf = int(labels[idx])
                                        cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                                        pr = conf
                                        revoked += conformal_purify(cov, rep)
                                    else:
                                        pending.append((t + delay, t, F_mat[idx], int(labels[idx]), False, pr))
                                        pending_idx.add(t)
                                elif queries < budget and (t % hist_interval == 0):
                                    cand = cov.history_candidate(rep)
                                    if cand is not None and cand.index not in pending_idx:
                                        queries += 1
                                        hist_q += 1
                                        h_truth = int(labels[order[cand.index]])
                                        if delay == 0:
                                            cov.confirm_history(cand, h_truth)
                                            revoked += conformal_purify(cov, rep)
                                        else:
                                            pending.append((t + delay, cand.index, cand.feature, h_truth, True, 1))
                                            pending_idx.add(cand.index)
                                rep.rewards[t] = pr
                                cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
                                iss[t] = bool(pr)
                                cur_rfp = int(np.count_nonzero((rep.rewards[: t + 1] >= 0.5) & ~labels[order[: t + 1]]))
                                peak_rfp = max(peak_rfp, cur_rfp)

                            for _, r_t, fv, tr_lbl, is_h, pr_was in pending:
                                cov.terminals[r_t].confirmed_label = tr_lbl
                                if is_h:
                                    cov.confirm_history(cov.terminals[r_t], tr_lbl)
                                else:
                                    cov.add_label(fv, tr_lbl, hard=(pr_was != tr_lbl))
                            if pending:
                                revoked += conformal_purify(cov, rep)
                            h_pred = np.array([predict_conformal(cov, F_mat[i], scores[i], threshold) for i in held], dtype=bool)

                        m_iss = clf_metrics(iss, labels[order])
                        m_rep = clf_metrics(rep.rewards >= 0.5, labels[order])
                        m_hld = clf_metrics(h_pred, labels[held])
                        all_rows.append({
                            "backbone": bb,
                            "task": SHORT_NAME[src],
                            "seed": seed,
                            "budget": budget,
                            "arm": arm,
                            "queries": queries,
                            "history_queries": hist_q,
                            "revoked": revoked,
                            "peak_replay_fp": peak_rfp if peak_rfp else m_rep["fp"],
                            "issued_fp": m_iss["fp"],
                            "issued_tp": m_iss["tp"],
                            "replay_fp": m_rep["fp"],
                            "replay_tp": m_rep["tp"],
                            "replay_true": m_rep["true_pos"],
                            "holdout_acc": m_hld["acc"],
                            "holdout_f1": m_hld["f1"],
                            "holdout_fp": m_hld["fp"],
                            "holdout_tp": m_hld["tp"],
                            "holdout_true": m_hld["true_pos"],
                            "holdout_near_miss_fp": int((h_pred & near_mask[held]).sum()),
                            "holdout_near_misses": int(near_mask[held].sum()),
                        })
    return all_rows


def save_real_examples_montage(out_root: Path, rows: list[dict], data: dict):
    """Create 5-task x 2-col visual montage showing true success vs VLM false-positive blocked by CoVeR."""
    labels = np.array([r["reward"] == 5 for r in rows])
    scores = data["scores"]
    tile_rows = []
    for src in sorted(TASKS):
        indices = [i for i, r in enumerate(rows) if r["source"] == src]
        anchors, stream, held = grouped_split(rows, indices)
        threshold = float(np.nextafter(scores[anchors].min(), -np.inf))
        F_mat = data["dinov2"]
        head = FastDualKernelEnsemble(seed=0)
        for i in anchors + stream:
            head.add_label(F_mat[i], int(labels[i]))

        pos_idx = next((i for i in held if labels[i]), anchors[0])
        # Pick failure/near-miss in held (or stream) where raw VLM wrongly fired > threshold while CoVeR rejected
        fp_cands = [i for i in held if (not labels[i]) and (scores[i] > threshold) and (head.predict(F_mat[i])[0] <= 0.0)]
        if not fp_cands:
            fp_cands = [i for i in indices if (not labels[i]) and (scores[i] > threshold)]
        neg_idx = max(fp_cands, key=lambda i: (rows[i]["reward"], scores[i])) if fp_cands else held[0]

        pair = []
        for tag, idx, is_pos in (("SUCCESS (r=5)", pos_idx, True), (f"VLM FP FAIL (r={rows[neg_idx]['reward']})", neg_idx, False)):
            clip = video_frames(out_root / "videos" / rows[idx]["file_name"])
            frame = cv2.resize(clip[-1], (480, 270), interpolation=cv2.INTER_AREA)
            h_pred = head.predict(F_mat[idx])[0] > 0.0
            v_pred = scores[idx] > threshold
            bar = np.full((52, 480, 3), (18, 22, 32), dtype=np.uint8)
            col = (52, 211, 153) if is_pos else (248, 113, 113)
            cv2.putText(bar, f"{SHORT_NAME[src]} | {tag}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
            cv2.putText(
                bar,
                f"VLM:{'POS' if v_pred else 'NEG'}({scores[idx]:.2f}) | DINOv2 CoVeR:{'PASS(1)' if h_pred else 'BLOCK(0)'}",
                (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (235, 240, 248),
                1,
                cv2.LINE_AA,
            )
            pair.append(np.concatenate((bar, frame), axis=0))
        tile_rows.append(np.concatenate(pair, axis=1))
    imageio.imwrite(out_root / "real_dataset_examples.png", np.concatenate(tile_rows, axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROBOREWARD_5TASKS_CACHE)
    args = parser.parse_args()

    rows = prepare_5tasks(args.output)
    data, latencies = extract_all_features(args.output, rows)
    bench_a = run_benchmark_a(rows, data, latencies)
    bench_b_rows = run_benchmark_b(rows, data)
    save_real_examples_montage(args.output, rows, data)

    with (args.output / "real_benchmark_rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tuple(bench_b_rows[0]))
        w.writeheader()
        w.writerows(bench_b_rows)

    # Aggregate Benchmark B across all 5 tasks
    agg_b = defaultdict(list)
    for r in bench_b_rows:
        agg_b[(r["backbone"], r["budget"], r["arm"])].append(r)
    summary_b = {}
    for (bb, b, arm), grp in sorted(agg_b.items()):
        summary_b[f"{bb}_B{b}_{arm}"] = {
            k: float(np.mean([x[k] for x in grp]))
            for k in (
                "queries",
                "history_queries",
                "revoked",
                "peak_replay_fp",
                "issued_fp",
                "replay_fp",
                "replay_tp",
                "replay_true",
                "holdout_acc",
                "holdout_f1",
                "holdout_fp",
                "holdout_tp",
                "holdout_true",
                "holdout_near_miss_fp",
            )
        }

    out = {"total_videos": len(rows), "latencies_ms": latencies, "benchmark_a_backbones": bench_a, "benchmark_b_algorithms": summary_b}
    (args.output / "real_benchmark_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Benchmark A (4 Backbones across 5 Real Tasks: Online B=16 Mean / Full-Stream Holdout Acc) ===", flush=True)
    for tname, bdict in bench_a.items():
        line = " | ".join(
            f"{bb}: full_acc={v['full_stream_holdout']['acc']:.3f} b16_acc={v['online_b16_10seeds']['acc']:.3f}(fp={v['online_b16_10seeds']['fp']:.1f},repFP={v['online_b16_10seeds']['replay_fp']:.1f})"
            for bb, v in bdict.items()
        )
        print(f"{tname:22s} | {line}", flush=True)

    print("\n=== Benchmark B (Aggregated over 5 Real Tasks x 10 Seeds) ===", flush=True)
    for key, vals in sorted(summary_b.items()):
        print(
            f"{key:42s} | q={vals['queries']:4.1f} rev={vals['revoked']:4.1f} | "
            f"issFP={vals['issued_fp']:4.1f} repFP={vals['replay_fp']:4.1f} (tp={vals['replay_tp']:.1f}/{vals['replay_true']:.0f}) | "
            f"hldAcc={vals['holdout_acc']:.3f} hldF1={vals['holdout_f1']:.3f} hldFP={vals['holdout_fp']:4.1f} nearFP={vals['holdout_near_miss_fp']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
