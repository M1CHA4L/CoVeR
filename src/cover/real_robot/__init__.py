"""UR7e HiL-SERL real-robot integration utilities for CoVeR."""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_CUBE_LIFT_INSTRUCTION": ("cover.real_robot.protocol", "DEFAULT_CUBE_LIFT_INSTRUCTION"),
    "decode_video_b64": ("cover.real_robot.protocol", "decode_video_b64"),
    "encode_video_b64": ("cover.real_robot.protocol", "encode_video_b64"),
    "extract_obs_frame": ("cover.real_robot.protocol", "extract_obs_frame"),
    "pack_hilserl_frames": ("cover.real_robot.protocol", "pack_hilserl_frames"),
    "CoVeREpisodeRewardWrapper": ("cover.real_robot.hilserl_bridge", "CoVeREpisodeRewardWrapper"),
    "CoVeRHTTPClient": ("cover.real_robot.hilserl_bridge", "CoVeRHTTPClient"),
    "EpisodeRewardRelabeler": ("cover.real_robot.hilserl_bridge", "EpisodeRewardRelabeler"),
    "make_relabelable_datastore_class": (
        "cover.real_robot.hilserl_bridge",
        "make_relabelable_datastore_class",
    ),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _LAZY_EXPORTS[name]
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
