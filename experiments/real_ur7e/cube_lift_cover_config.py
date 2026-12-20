"""CoVeR-enabled Cube Lift configuration built on top of read-only hil-serl-main."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def ensure_hil_serl_on_path(hil_serl_root: str | Path | None = None) -> Path:
    """Append read-only hil-serl-main subpackages to sys.path if not already importable."""
    root = Path(hil_serl_root or os.environ.get("HIL_SERL_ROOT", str(Path.home() / "hil-serl-main"))).resolve()
    candidates = [
        root / "serl_robot_infra",
        root / "serl_launcher",
        root / "examples",
    ]
    for path in candidates:
        s_path = str(path)
        if path.is_dir() and s_path not in sys.path:
            sys.path.append(s_path)
    return root


HIL_SERL_ROOT = ensure_hil_serl_on_path()

from experiments.cube_lift.config import EnvConfig, TrainConfig  # type: ignore  # noqa: E402
from experiments.cube_lift.wrapper import (  # type: ignore  # noqa: E402
    CubeLiftActionWrapper,
    CubeLiftEnv,
    CubeLiftRewardWrapper,
    GripperPenaltyWrapper,
)
from ur_env.intervention import URSpaceMouseIntervention  # type: ignore  # noqa: E402

from cover.real_robot.hilserl_bridge import CoVeREpisodeRewardWrapper, CoVeRHTTPClient  # noqa: E402


class CubeLiftCoverConfig(TrainConfig):
    """UR7e Cube Lift config with decoupled termination and CoVeR HTTP verification."""

    def get_environment(
        self,
        fake_env: bool = False,
        save_video: bool = False,
        classifier: bool = False,
        *,
        cover_url: str = "http://127.0.0.1:5055",
        cover_shadow_mode: bool = False,
        cover_two_view: bool = True,
        cover_max_frames: int = 16,
        cover_frame_stride: int = 2,
        cover_timeout_s: float = 15.0,
        cover_pending_dir: str | None = None,
        baseline_classifier_path: str | None = None,
    ):
        env_cfg = EnvConfig()
        raw_env = CubeLiftEnv(
            fake_env=fake_env,
            save_video=save_video,
            config=env_cfg,
            use_geometric_reward=False,
        )
        env = self.wrap_observations(raw_env)
        if not fake_env:
            env = URSpaceMouseIntervention(env)
        env = CubeLiftActionWrapper(env, active_indices=env_cfg.ACTIVE_ACTION_INDICES)

        if not fake_env and cover_shadow_mode and classifier:
            from flax.training import checkpoints

            checkpoint_dir = Path(
                baseline_classifier_path or HIL_SERL_ROOT / "examples/experiments/cube_lift/classifier_ckpt"
            ).expanduser().resolve()
            if checkpoints.latest_checkpoint(str(checkpoint_dir)) is None:
                raise FileNotFoundError(f"No baseline classifier checkpoint in {checkpoint_dir}")
            vision_score = self.load_vision_score(env.observation_space, checkpoint_path=str(checkpoint_dir))
            env = CubeLiftRewardWrapper(env, raw_env, vision_score, report=True)

        if not fake_env and cover_url:
            cam_keys = ("side_classifier", "wrist_1") if cover_two_view else ("side_classifier",)
            fb_keys = ("side_policy", "wrist_1") if cover_two_view else ("side_policy",)
            client = CoVeRHTTPClient(base_url=cover_url, timeout_s=cover_timeout_s, pending_dir=cover_pending_dir)
            env = CoVeREpisodeRewardWrapper(
                env,
                client,
                camera_keys=cam_keys,
                fallback_camera_keys=fb_keys,
                max_frames=cover_max_frames,
                frame_stride=cover_frame_stride,
                robot_env=raw_env,
                shadow_mode=cover_shadow_mode,
                decouple_termination=not cover_shadow_mode,
                bgr_to_rgb=False,
            )

        env = GripperPenaltyWrapper(
            env,
            penalty=env_cfg.GRASP_PENALTY,
            missed_grasp_penalty=env_cfg.MISSED_GRASP_PENALTY,
            empty_closed_threshold=env_cfg.EMPTY_CLOSED_GRIPPER_THRESHOLD,
        )
        return env
