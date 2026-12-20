"""Local model, benchmark, and HIL-SERL paths with environment overrides."""
import os
from pathlib import Path

COVER_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(__file__).resolve().parent / "envs" / "assets"
RESULTS_DIR = COVER_ROOT / "results"


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default).expanduser()


def result_input(name: str, *, root: Path = RESULTS_DIR) -> Path:
    """Prefer new experiment data, falling back to the historical archive for reading."""
    current, archive = root / name, root / "archive" / name
    return archive if not current.exists() and archive.exists() else current


def hil_infra_dir() -> Path:
    return _path("HIL_SERL_ROOT", Path.home() / "hil-serl-main") / "serl_robot_infra"


# Support both the standalone checkout and the original sibling gym-hil cache.
_cache = _path("COVER_CACHE_DIR", COVER_ROOT / ".cache")
_sibling = COVER_ROOT.parent / "gym-hil" / ".cache"


def _cache_entry(name: str) -> Path:
    local = _cache / name
    old = _sibling / name
    return old if not os.environ.get("COVER_CACHE_DIR") and not local.exists() and old.exists() else local


_model = _cache / "Qwen3-VL-2B-Instruct"
if not _model.exists() and not os.environ.get("COVER_CACHE_DIR"):
    _model = _cache_entry("vlm_reward_pilot/Qwen3-VL-2B-Instruct")
MODEL_PATH = _path("COVER_MODEL_PATH", _model)
ROBOREWARD_ALL13_CACHE = _path("COVER_ROBOREWARD_CACHE", _cache_entry("roborewardbench-all13"))
ROBOREWARD_5TASKS_CACHE = _path("COVER_ROBOREWARD_5TASKS_CACHE", _cache_entry("roborewardbench-5tasks"))
ROBOREWARD_PILOT_CACHE = _path("COVER_ROBOREWARD_PILOT_CACHE", _cache_entry("roborewardbench-pilot"))
USB_DATASET_PATH = _path("COVER_USB_DATASET", _cache_entry("usb-study-qwen/data/dataset_dinov2.npz"))
PPL_LOGITS_PATH = _path("COVER_PPL_LOGITS", _cache_entry("ppl-ablation/logits_all13.npz"))
MULTITASK_SIM_CACHE = _path("COVER_MULTITASK_CACHE", RESULTS_DIR / "multitask_sim")
PPL_ABLATION_CACHE = _path("COVER_PPL_CACHE", RESULTS_DIR / "ppl_ablation")
PANDA_LIFT_CLIPS_DIR = _path("COVER_PANDA_LIFT_CLIPS", _cache_entry("panda_lift/clips"))
