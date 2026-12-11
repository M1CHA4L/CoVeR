"""Configurable CoVeR paths and portable MuJoCo scene assets."""

from functools import lru_cache
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

COVER_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(__file__).resolve().parent / "envs" / "assets"
RESULTS_DIR = COVER_ROOT / "results"
CACHE_DIR = Path(os.environ.get("COVER_CACHE_DIR", str(COVER_ROOT / ".cache")))

MODEL_PATH = Path(os.environ.get("COVER_MODEL_PATH", str(CACHE_DIR / "Qwen3-VL-2B-Instruct")))
ROBOREWARD_ALL13_CACHE = Path(os.environ.get("COVER_ROBOREWARD_CACHE", str(CACHE_DIR / "roborewardbench-all13")))
ROBOREWARD_5TASKS_CACHE = Path(os.environ.get("COVER_ROBOREWARD_5TASKS_CACHE", str(CACHE_DIR / "roborewardbench-5tasks")))
ROBOREWARD_PILOT_CACHE = Path(os.environ.get("COVER_ROBOREWARD_PILOT_CACHE", str(CACHE_DIR / "roborewardbench-pilot")))
USB_DATASET_PATH = Path(os.environ.get("COVER_USB_DATASET", str(CACHE_DIR / "usb-study-qwen/data/dataset_dinov2.npz")))
PPL_LOGITS_PATH = Path(os.environ.get("COVER_PPL_LOGITS", str(CACHE_DIR / "ppl-ablation/logits_all13.npz")))
MULTITASK_SIM_CACHE = Path(os.environ.get("COVER_MULTITASK_CACHE", str(RESULTS_DIR / "multitask_sim")))
PPL_ABLATION_CACHE = Path(os.environ.get("COVER_PPL_CACHE", str(RESULTS_DIR / "ppl_ablation")))
PANDA_LIFT_CLIPS_DIR = Path(os.environ.get("COVER_PANDA_LIFT_CLIPS", str(CACHE_DIR / "panda_lift")))
_GYM_SCENE_ASSETS = ("panda.xml", "franka_emika_panda", "robotiq_2f85")


@lru_cache(maxsize=1)
def _scene_bundle() -> TemporaryDirectory:
    """Stage the project scenes with meshes from the external Gym-HIL installation."""
    configured = os.environ.get("COVER_GYM_HIL_ASSETS")
    if configured:
        gym_assets = Path(configured).expanduser()
    else:
        spec = find_spec("gym_hil")
        if spec is None or not spec.origin:
            raise FileNotFoundError("Install gym_hil or set COVER_GYM_HIL_ASSETS to its assets directory")
        gym_assets = Path(spec.origin).parent / "assets"
    if missing := [name for name in _GYM_SCENE_ASSETS if not (gym_assets / name).exists()]:
        raise FileNotFoundError(f"Missing Gym-HIL assets in {gym_assets}: {', '.join(missing)}")
    bundle = TemporaryDirectory(prefix="cover-mujoco-assets-")
    target = Path(bundle.name)
    for scene in ASSETS_DIR.glob("*.xml"):
        shutil.copyfile(scene, target / scene.name)
    for name in _GYM_SCENE_ASSETS:
        (target / name).symlink_to((gym_assets / name).resolve())
    ur_dir = Path(os.environ.get("COVER_UR_SIM_ASSETS", str(ASSETS_DIR / "ur7e"))).expanduser()
    if ur_dir.is_dir():
        (target / "ur7e").symlink_to(ur_dir.resolve(), target_is_directory=True)
    return bundle


def sim_scene_path(name: str) -> Path:
    existing_assets = all((ASSETS_DIR / asset).exists() for asset in _GYM_SCENE_ASSETS)
    if existing_assets and (not name.startswith("ur7e") or (ASSETS_DIR / "ur7e/meshes").is_dir()):
        return ASSETS_DIR / name
    bundle = Path(_scene_bundle().name)
    if name.startswith("ur7e") and not (bundle / "ur7e/meshes").is_dir():
        raise FileNotFoundError("Set COVER_UR_SIM_ASSETS to the UR scene asset directory containing meshes/")
    return bundle / name
