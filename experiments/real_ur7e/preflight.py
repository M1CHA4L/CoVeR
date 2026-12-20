#!/usr/bin/env python3
"""Inspect an on-robot launch configuration without initializing the robot."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from cover.paths import MODEL_PATH as DEFAULT_MODEL  # noqa: E402


def _path(value):
    return Path(value).expanduser().resolve() if value else None


def _has_model(path):
    if not path or not (path / "config.json").is_file():
        return False
    if (path / "model.safetensors").is_file():
        return True
    index = path / "model.safetensors.index.json"
    try:
        names = set(json.loads(index.read_text())["weight_map"].values())
    except (OSError, KeyError, ValueError, TypeError):
        return False
    return bool(names) and all((path / name).is_file() for name in names)


def _check_policy_runtime(python, hserl_root):
    paths = [
        ROOT / "src",
        hserl_root / "serl_robot_infra",
        hserl_root / "serl_launcher",
        hserl_root / "examples",
    ]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths + [Path(p) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]))
    code = """
import importlib
import jax

for package in ('flax', 'optax', 'gymnasium', 'agentlace', 'serl_launcher', 'ur_env'):
    importlib.import_module(package)
if not hasattr(jax.sharding, 'PositionalSharding'):
    raise RuntimeError('JAX runtime must support PositionalSharding used by this learner')
print(f'JAX {jax.__version__}; devices: {jax.devices()}')
"""
    try:
        result = subprocess.run([str(python), "-c", code], env=env, cwd=ROOT, text=True,
                                capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    detail = result.stdout.strip() if result.returncode == 0 else result.stderr.strip().splitlines()[-1:]
    return result.returncode == 0, "; ".join(detail) if isinstance(detail, list) else detail


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("shadow", "active"), default="shadow")
    parser.add_argument("--hilserl-root", default=os.environ.get("HIL_SERL_ROOT", str(Path.home() / "hil-serl-main")))
    parser.add_argument("--policy-python", default=os.environ.get(
        "HILSERL_PYTHON", str(Path.home() / "miniconda3/envs/hilserl/bin/python")
    ))
    parser.add_argument("--model-path", default=os.environ.get("COVER_MODEL_PATH", str(DEFAULT_MODEL)))
    parser.add_argument("--demo-path", default=os.environ.get("DEMO_PATH"))
    parser.add_argument("--classifier-path", default=os.environ.get("BASELINE_CLASSIFIER_PATH"))
    parser.add_argument("--vlm-threshold", type=float)
    parser.add_argument("--cover-health-url", help="Optional loopback service URL, such as http://127.0.0.1:5055")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    entries = []

    def item(name, ok, detail, required=True):
        entries.append({"check": name, "ok": bool(ok), "detail": str(detail), "required": required})

    hil_root = _path(args.hilserl_root)
    cube = hil_root / "examples/experiments/cube_lift"
    project_found = (cube / "config.py").is_file() and (hil_root / "serl_robot_infra").is_dir()
    item("HIL-SERL cube-lift checkout", project_found, hil_root)
    policy_python = _path(args.policy_python)
    python_found = policy_python.is_file() and os.access(policy_python, os.X_OK)
    item("HIL-SERL Python", python_found, policy_python)
    if project_found and python_found:
        ok, detail = _check_policy_runtime(policy_python, hil_root)
        item("JAX / HIL-SERL policy runtime", ok, detail)

    demo = _path(args.demo_path)
    if demo is None:
        demo = max((hil_root / "examples/demo_data").glob("cube_lift_*_demos_*.pkl"),
                   key=lambda p: p.stat().st_mtime, default=None)
    item("Cube-lift demonstration", bool(demo and demo.is_file() and demo.stat().st_size),
         demo or "Set DEMO_PATH to a trusted cube-lift demonstration PKL.")

    checkpoint = _path(args.classifier_path) or cube / "classifier_ckpt"
    if args.mode == "shadow":
        item("Baseline Flax classifier", any(checkpoint.glob("checkpoint_*")), checkpoint)
    model = _path(args.model_path)
    item("Local Qwen weights", _has_model(model), model)
    if args.mode == "active":
        item("Explicit active threshold", args.vlm_threshold is not None and math.isfinite(args.vlm_threshold),
             args.vlm_threshold if args.vlm_threshold is not None else "Supply the held-out calibration protocol's threshold.")
    sm_calibration = _path(os.environ.get("SPACEMOUSE_CALIBRATION_PATH")) or hil_root / "config/spacemouse_calibration.json"
    item("SpaceMouse calibration file", sm_calibration.is_file(), sm_calibration, required=False)

    if args.cover_health_url:
        from urllib.parse import urlsplit
        host = urlsplit(args.cover_health_url).hostname
        if host not in {"127.0.0.1", "localhost", "::1"}:
            parser.error("--cover-health-url must point to a loopback address")
        try:
            with build_opener(ProxyHandler({})).open(args.cover_health_url.rstrip("/") + "/health", timeout=2) as response:
                status = json.load(response)
            item("CoVeR HTTP health", status.get("ok") is True, status)
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            item("CoVeR HTTP health", False, exc)

    report = {"mode": args.mode, "ready": all(row["ok"] or not row["required"] for row in entries),
              "checks": entries}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for row in entries:
            print(f"[{'OK' if row['ok'] else 'FAIL' if row['required'] else 'CHECK'}] {row['check']}: {row['detail']}")
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
