"""Extract single-pass Qwen3-VL final-decoder hidden states for all 679 RoboRewardBench videos."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pilot import video_frames  # noqa: E402

from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.rewards.topreward.processor_topreward import (  # noqa: E402
    TOPREWARD_FEATURE_PREFIX,
    TOPREWARD_VLM_INPUT_KEYS,
)

from cover.paths import MODEL_PATH, RESULTS_DIR, ROBOREWARD_ALL13_CACHE  # noqa: E402
from cover.usb_perception import USBScorer, VIDEO_KEY, pool_qwen_single_view  # noqa: E402


def _build_model_inputs(scorer: USBScorer, video: np.ndarray, instruction: str, device: torch.device) -> tuple[dict, dict]:
    frames = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0)
    obs = scorer.encoder({
        TransitionKey.OBSERVATION: {VIDEO_KEY: frames},
        TransitionKey.COMPLEMENTARY_DATA: {"task": instruction},
    })[TransitionKey.OBSERVATION]
    inp = {
        key: obs[f"{TOPREWARD_FEATURE_PREFIX}{key}"].to(device)
        if hasattr(obs[f"{TOPREWARD_FEATURE_PREFIX}{key}"], "to")
        else obs[f"{TOPREWARD_FEATURE_PREFIX}{key}"]
        for key in TOPREWARD_VLM_INPUT_KEYS
        if f"{TOPREWARD_FEATURE_PREFIX}{key}" in obs
    }
    inp["logits_to_keep"] = 2
    return obs, inp


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROBOREWARD_ALL13_CACHE)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "vlm_rigor_ablation" / "qwen_llm_hidden_all13.npz")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.is_file() and not args.overwrite:
        print(f"Found existing {args.output}; skipping extraction (pass --overwrite to regenerate).", flush=True)
        return

    manifest = json.loads((args.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["rows"]
    n = len(rows)
    for row in rows:
        vpath = args.cache_dir / "videos" / row["file_name"]
        if not vpath.is_file() or vpath.stat().st_size == 0:
            raise FileNotFoundError(f"Missing local RoboRewardBench video: {vpath}")

    with np.load(args.cache_dir / "features_all13.npz", allow_pickle=False) as f:
        cached_scores = np.asarray(f["scores"], dtype=np.float64)
        cached_qwen0 = np.asarray(f["qwen_vl"][0], dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = USBScorer(MODEL_PATH, device)
    try:
        # Sample-0 alignment parity verification
        clip0 = video_frames(args.cache_dir / "videos" / rows[0]["file_name"])
        score0, comb0 = scorer.score_and_feature(
            clip0, instruction=rows[0]["task"], feature_mode="visual_llm", two_view=False
        )
        obs0, inp0 = _build_model_inputs(scorer, clip0, rows[0]["task"], device)
        direct_out0 = scorer.model.model(**inp0)
        direct_logits0 = direct_out0.logits[0, -2, :].float()
        hid0 = scorer._last_llm_hidden
        assert hid0 is not None
        hook_logits0 = scorer.model.model.lm_head(hid0.unsqueeze(0).unsqueeze(0))[0, 0].float()
        lm_head_parity_max_diff = float(torch.max(torch.abs(hook_logits0 - direct_logits0)).item())

        vis0 = pool_qwen_single_view(scorer._last_pooler_output, obs0["observation.topreward.video_grid_thw"])
        visual_parity_cos = float(np.dot(vis0, cached_qwen0) / max(np.linalg.norm(vis0) * np.linalg.norm(cached_qwen0), 1e-12))
        print(
            f"Sample-0 parity: score={score0:.5f} (cached={cached_scores[0]:.5f}) | "
            f"lm_head_max_diff={lm_head_parity_max_diff:.6f} | visual_cos={visual_parity_cos:.6f} | "
            f"comb0_dim={comb0.shape[0]}",
            flush=True,
        )
        assert lm_head_parity_max_diff < 0.05, f"lm_head parity failed: {lm_head_parity_max_diff}"
        assert visual_parity_cos > 0.999, f"visual parity cosine too low: {visual_parity_cos}"

        hidden_dim = int(hid0.shape[-1])
        llm_hidden = np.empty((n, hidden_dim), dtype=np.float16)
        scores = np.empty(n, dtype=np.float64)

        t0 = time.perf_counter()
        for i, row in enumerate(rows):
            clip = clip0 if i == 0 else video_frames(args.cache_dir / "videos" / row["file_name"])
            sc, feat = scorer.score_and_feature(
                clip, instruction=row["task"], feature_mode="llm_hidden", two_view=False
            )
            scores[i] = float(sc)
            llm_hidden[i] = feat.astype(np.float16)
            if (i + 1) % 100 == 0 or i + 1 == n:
                dt = time.perf_counter() - t0
                print(f"Extracted qwen_llm_hidden {i + 1}/{n} in {dt:.1f}s", flush=True)
        wall_s = float(time.perf_counter() - t0)
    finally:
        del scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    hid32 = llm_hidden.astype(np.float32)
    assert np.isfinite(hid32).all() and np.isfinite(scores).all(), "Non-finite extracted values"
    norms = np.linalg.norm(hid32, axis=1)
    assert float(norms.min()) >= 0.99 and float(norms.max()) <= 1.01, (
        f"Unexpected norm range: [{norms.min():.4f}, {norms.max():.4f}]"
    )
    max_score_diff = float(np.max(np.abs(scores - cached_scores)))
    print(f"679-video max(|scores - cached_scores|) = {max_score_diff:.6f} | total_wall={wall_s:.1f}s", flush=True)
    assert max_score_diff < 0.05, f"Score mismatch too large: {max_score_diff}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        llm_hidden=llm_hidden,
        scores=scores,
        hidden_dim=np.int64(hidden_dim),
        max_score_diff=np.float64(max_score_diff),
        lm_head_parity_max_diff=np.float64(lm_head_parity_max_diff),
        visual_parity_cos=np.float64(visual_parity_cos),
        wall_s=np.float64(wall_s),
    )
    tmp.replace(args.output)
    print(f"Saved {args.output} ({args.output.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
