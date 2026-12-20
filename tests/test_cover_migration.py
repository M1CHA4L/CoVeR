"""Verify standalone CoVeR installation, imports, assets, compilation, and MuJoCo rollouts."""

from pathlib import Path
import py_compile
import unittest

import numpy as np

import cover
from cover import (
    ConformalPurifier,
    DualSpeedCoVeR,
    OODPerplexityGate,
    OnlineFalsePositiveRisk,
    binary_ppl,
    margin_for_ppl,
    paths,
)
from cover.envs import TASK_SPECS, make_task_env, two_view_frame

COVER_ROOT = Path(__file__).resolve().parents[1]


class CoverMigrationTest(unittest.TestCase):
    def test_package_resolves_to_standalone_cover_root(self):
        pkg_path = Path(cover.__file__).resolve()
        self.assertEqual(pkg_path.parent, COVER_ROOT / "src" / "cover")
        self.assertEqual(paths.ASSETS_DIR.resolve(), (COVER_ROOT / "src/cover/envs/assets").resolve())

    def test_robot_assets_do_not_depend_on_a_specific_home_directory(self):
        for name in ("panda.xml", "franka_emika_panda", "robotiq_2f85"):
            with self.subTest(name=name):
                asset = paths.ASSETS_DIR / name
                if asset.is_symlink():
                    self.assertFalse(asset.readlink().is_absolute())
                self.assertTrue(asset.exists(), f"Missing gym-hil asset: {asset}")

    def test_core_apis_and_perplexity_gate_smoke(self):
        self.assertAlmostEqual(binary_ppl(margin_for_ppl(1.65)), 1.65, places=5)
        ver = DualSpeedCoVeR(radius=0.15, audit_probability=0.1, seed=0)
        anchors = np.eye(5, 8, dtype=np.float32)
        for a in anchors:
            ver.add_label(a, 1)
        for k in range(3):
            neg = np.zeros(8, dtype=np.float32)
            neg[5 + k] = 1.0
            ver.add_label(neg, 0)
        risk = OnlineFalsePositiveRisk(-15.0, target=0.05, step=0.1, audit_floor=0.1)
        pur = ConformalPurifier(ver, replay_capacity=64, seed=0)
        gate = OODPerplexityGate(use_ood=True, use_relevance_gate=True, dynamic_tau=True, tau_init=1.65)
        res = gate.evaluate(ver, anchors[0], -13.0, risk.threshold, z_diff=2.0)
        self.assertIn("ppl_eff", res)
        self.assertGreater(pur.conformal_threshold(), -1.0)

    def test_all_five_mujoco_envs_load_step_and_render(self):
        for task, spec in TASK_SPECS.items():
            with make_task_env(task, render_size=128) as env_w:
                obs, info = env_w.reset(seed=19)
                self.assertIsNotNone(obs)
                self.assertIn("is_success", info)
                act = np.zeros(spec["action_dim"], dtype=np.float32)
                nobs, rew, term, trunc, ninfo = env_w.step(act)
                self.assertIsNotNone(nobs)
                self.assertIsInstance(float(rew), float)
                self.assertIsInstance(bool(term), bool)
                self.assertIsInstance(bool(trunc), bool)
                self.assertIn("is_success", ninfo)
                frame = two_view_frame(task, env_w)
                self.assertEqual(frame.shape, (128, 256, 3))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertGreater(float(np.std(frame)), 5.0)

    def test_all_python_files_compile_and_decoupled_from_gym_hil_experiments(self):
        py_files = sorted(COVER_ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 25)
        allowed = {
            (COVER_ROOT / "src/cover/paths.py").resolve(),
            Path(__file__).resolve(),
        }
        leaks = []
        for p in py_files:
            py_compile.compile(str(p), doraise=True)
            if p.resolve() not in allowed and str(Path.home() / "gym-hil") in p.read_text(encoding="utf-8"):
                leaks.append(str(p))
        self.assertEqual(leaks, [], f"Unexpected hardcoded gym-hil paths: {leaks}")
