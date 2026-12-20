#!/usr/bin/env python3
"""Offline Qwen3-VL-2B / mock scorer audit and anchor uploader for HiL-SERL PKL demos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle as pkl
from typing import Any

import numpy as np

from cover.paths import MODEL_PATH as DEFAULT_MODEL_PATH
from cover.real_robot.hilserl_bridge import CoVeRHTTPClient
from cover.real_robot.protocol import (
    DEFAULT_CUBE_LIFT_INSTRUCTION,
    extract_obs_frame,
    pack_hilserl_frames,
    resolve_camera_keys,
)


def segment_pkl_episodes(
    transitions: list[dict[str, Any]],
    *,
    preferred_keys: tuple[str, ...],
    fallback_keys: tuple[str, ...],
    max_frames: int = 16,
    target_height: int = 128,
    bgr_to_rgb: bool = False,
) -> list[dict[str, Any]]:
    """Segment a HiL-SERL transition list into packed episode video clips by 'dones'."""
    episodes: list[dict[str, Any]] = []
    cur_frames: list[tuple[np.ndarray, ...]] = []
    cur_rewards: list[float] = []
    active_keys: tuple[str, ...] | None = None

    for idx, tr in enumerate(transitions):
        obs = tr.get("observations")
        if not isinstance(obs, dict):
            continue
        if active_keys is None:
            active_keys = resolve_camera_keys(obs, preferred_keys, fallback_keys)
        if not cur_frames:
            cur_frames.append(tuple(extract_obs_frame(obs, k, bgr_to_rgb=bgr_to_rgb) for k in active_keys))

        next_obs = tr.get("next_observations")
        if isinstance(next_obs, dict) and all(k in next_obs for k in active_keys):
            cur_frames.append(
                tuple(extract_obs_frame(next_obs, k, bgr_to_rgb=bgr_to_rgb) for k in active_keys)
            )
        cur_rewards.append(float(tr.get("rewards", 0.0)))

        is_done = bool(tr.get("dones", False)) or (idx == len(transitions) - 1)
        if is_done and cur_frames:
            video = pack_hilserl_frames(cur_frames, max_frames=max_frames, target_height=target_height)
            episodes.append(
                {
                    "episode_index": len(episodes) + 1,
                    "n_steps": len(cur_rewards),
                    "total_reward": float(sum(cur_rewards)),
                    "video": video,
                }
            )
            cur_frames = []
            cur_rewards = []
    return episodes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit HiL-SERL PKL demos with CoVeR visual scorer")
    parser.add_argument("--demo-path", nargs="+", required=True, help="One or more HiL-SERL .pkl paths")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--instruction", default=DEFAULT_CUBE_LIFT_INSTRUCTION)
    parser.add_argument("--single-view", action="store_true")
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--mock-scorer", action="store_true")
    parser.add_argument("--seed-server-url", default=None, help="Optional CoVeR HTTP server URL for /add_anchor")
    parser.add_argument("--label", type=int, choices=(0, 1), default=1, help="Anchor label when seeding server")
    parser.add_argument("--out-json", default=None, help="Optional output summary JSON path")
    args = parser.parse_args(argv)

    if args.mock_scorer:
        from cover.real_robot.cover_server import MockVideoScorer

        scorer = MockVideoScorer()
    else:
        from cover.real_robot.cover_server import QwenVisualVideoScorer

        scorer = QwenVisualVideoScorer(
            args.model_path,
            device=args.device,
            instruction=args.instruction,
            two_view=not args.single_view,
        )

    pref_keys = ("side_classifier",) if args.single_view else ("side_classifier", "wrist_1")
    fb_keys = ("side_policy",) if args.single_view else ("side_policy", "wrist_1")
    client = CoVeRHTTPClient(args.seed_server_url) if args.seed_server_url else None

    summary: list[dict[str, Any]] = []
    for pkl_path_str in args.demo_path:
        pkl_path = Path(pkl_path_str)
        with pkl_path.open("rb") as fh:
            transitions = pkl.load(fh)
        eps = segment_pkl_episodes(
            transitions,
            preferred_keys=pref_keys,
            fallback_keys=fb_keys,
            max_frames=args.max_frames,
        )
        for ep in eps:
            score, _feat = scorer(ep["video"])
            ep_id = f"{pkl_path.stem}_ep_{ep['episode_index']:04d}"
            row = {
                "episode_id": ep_id,
                "file": str(pkl_path),
                "n_steps": ep["n_steps"],
                "total_reward": ep["total_reward"],
                "vlm_score": float(score),
                "video_shape": list(ep["video"].shape),
            }
            if client is not None:
                resp = client.add_anchor(
                    ep["video"],
                    args.label,
                    episode_id=ep_id,
                    source=pkl_path.name,
                )
                row["anchor_response"] = resp
            summary.append(row)
            print(
                f"{ep_id} | steps={row['n_steps']:3d} | total_rew={row['total_reward']:.2f} "
                f"| vlm_score={row['vlm_score']:+6.3f} | shape={row['video_shape']}",
                flush=True,
            )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
