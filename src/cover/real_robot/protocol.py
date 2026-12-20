"""Pure-NumPy frame packing and JSON transport protocol for UR7e HiL-SERL + CoVeR."""
from __future__ import annotations

import base64
from typing import Any
import zlib

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional fast path
    cv2 = None

DEFAULT_CUBE_LIFT_INSTRUCTION = (
    "Grasp the cube on the table with the gripper and lift it clearly above the table surface. "
    "At the end of the video the cube must be securely held in the gripper fingers and lifted in "
    "the air, not resting on the table or held with empty closed fingers."
)


def extract_obs_frame(obs: dict[str, Any], key: str, *, bgr_to_rgb: bool = False) -> np.ndarray:
    """Extract an (H, W, 3) contiguous uint8 RGB frame from a HiL-SERL observation dict."""
    if key not in obs:
        raise KeyError(f"Camera key {key!r} not in observation keys {sorted(obs.keys())}")
    arr = np.asarray(obs[key])
    if arr.ndim == 4:
        arr = arr[-1]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 3-D or 4-D image for key {key!r}, got shape {arr.shape}")
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected 3 color channels at last axis for {key!r}, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0 + 1e-6:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if bgr_to_rgb:
        arr = arr[..., ::-1]
    return np.ascontiguousarray(arr, dtype=np.uint8)


def resolve_camera_keys(
    obs: dict[str, Any],
    preferred: tuple[str, ...],
    fallback: tuple[str, ...],
) -> tuple[str, ...]:
    """Return preferred camera keys if all exist in obs, else fallback keys."""
    if preferred and all(k in obs for k in preferred):
        return tuple(preferred)
    if fallback and all(k in obs for k in fallback):
        return tuple(fallback)
    raise KeyError(
        f"Neither preferred camera keys {preferred!r} nor fallback {fallback!r} "
        f"matched observation keys {sorted(obs.keys())}"
    )


def resize_rgb(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize an (H, W, 3) uint8 image using cv2 when available or pure-NumPy nearest-neighbor."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr
    if cv2 is not None:
        resized = cv2.resize(arr, (int(width), int(height)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(resized, dtype=np.uint8)
    y_idx = np.clip(
        np.floor(np.linspace(0, arr.shape[0] - 1, height)).astype(np.int64),
        0,
        arr.shape[0] - 1,
    )
    x_idx = np.clip(
        np.floor(np.linspace(0, arr.shape[1] - 1, width)).astype(np.int64),
        0,
        arr.shape[1] - 1,
    )
    return np.ascontiguousarray(arr[np.ix_(y_idx, x_idx)], dtype=np.uint8)


def pack_hilserl_frames(
    frame_tuples: list[tuple[np.ndarray, ...]],
    *,
    max_frames: int = 16,
    target_height: int = 128,
) -> np.ndarray:
    """Subsample episode camera tuples and concatenate views horizontally into (T, H, W_total, 3)."""
    if not frame_tuples:
        raise ValueError("frame_tuples must be non-empty")
    if max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")
    if target_height <= 0:
        raise ValueError(f"target_height must be positive, got {target_height}")

    n = len(frame_tuples)
    if n > max_frames:
        indices = np.round(np.linspace(0, n - 1, max_frames)).astype(np.int64).tolist()
    else:
        indices = list(range(n))

    n_views = len(frame_tuples[0])
    if n_views == 0:
        raise ValueError("Each frame tuple must contain at least one camera view")

    packed_frames: list[np.ndarray] = []
    for idx in indices:
        views = frame_tuples[idx]
        if len(views) != n_views:
            raise ValueError(f"Inconsistent number of views at index {idx}: {len(views)} != {n_views}")
        resized_views: list[np.ndarray] = []
        for view in views:
            arr = np.asarray(view, dtype=np.uint8)
            h, w = int(arr.shape[0]), int(arr.shape[1])
            new_w = max(1, int(round(w * (target_height / float(max(1, h))))))
            resized_views.append(resize_rgb(arr, target_height, new_w))
        if len(resized_views) == 1:
            packed_frames.append(resized_views[0])
        else:
            packed_frames.append(np.ascontiguousarray(np.concatenate(resized_views, axis=1), dtype=np.uint8))

    return np.ascontiguousarray(np.stack(packed_frames, axis=0), dtype=np.uint8)


def encode_video_b64(video: np.ndarray) -> dict[str, Any]:
    """Encode a contiguous uint8 (T, H, W, 3) video array into a zlib-compressed base64 dict."""
    arr = np.ascontiguousarray(video, dtype=np.uint8)
    compressed = zlib.compress(arr.tobytes(), level=1)
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "compression": "zlib",
        "data_b64": base64.b64encode(compressed).decode("ascii"),
    }


def decode_video_b64(payload: dict[str, Any]) -> np.ndarray:
    """Decode a payload created by encode_video_b64 back into an ndarray."""
    shape = tuple(int(dim) for dim in payload["shape"])
    dtype = np.dtype(payload.get("dtype", "uint8"))
    raw = base64.b64decode(payload["data_b64"])
    if payload.get("compression") == "zlib":
        raw = zlib.decompress(raw)
    arr = np.frombuffer(raw, dtype=dtype).reshape(shape)
    return np.array(arr, dtype=dtype, copy=True)
