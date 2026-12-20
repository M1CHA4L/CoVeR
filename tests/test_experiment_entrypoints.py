"""Exercise entry points and data contracts after the experiment tree migration."""
import importlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from cover import paths
from experiments.visual_audit import run_bidirectional_online as online


class ExperimentEntrypointsTest(unittest.TestCase):
    def test_plot_modules_can_render_a_legend_after_archiving_old_scripts(self):
        for module in (
            "benchmarks.decoupled_core_control.plot_decoupled_core_control",
            "benchmarks.decoupled_core_control.plot_decoupled_qwen_guarded",
            "benchmarks.ppl_ablation.plot_multitask_main_5x10",
            "benchmarks.ppl_ablation.plot_unified_oracle_uncapped",
            "roborewardbench.plot_guarded_residual_all13",
            "roborewardbench.plot_vlm_rigor_all13",
        ):
            with self.subTest(module=module):
                m = importlib.import_module("experiments." + module)
                canvas = Image.new("RGBA", (320, 96))
                font = m._load_font(15)
                self.assertGreater(m._text_size(ImageDraw.Draw(canvas), "example", font)[0], 0)
                m._draw_legend_row(canvas, [("model", (1, 2, 3), False)], 15, 320, font)
                self.assertIsNotNone(canvas.getbbox())

    def test_usb_learner_uses_shared_truncation_aware_implementation(self):
        from experiments.usb_sim import live_sac_multistep
        from cover.rl_sac import MultiStepSAC
        self.assertIs(live_sac_multistep.MultiStepSAC, MultiStepSAC)

    def test_legacy_modules_load_as_package_entry_points(self):
        for name in ("experiments.usb_sim.hilserl_integration", "experiments.roborewardbench.eval_vlm_rigor_all13"):
            with self.subTest(name=name):
                cmd = [sys.executable, "-m", name, "--help"]
                result = subprocess.run(cmd, cwd=paths.COVER_ROOT, capture_output=True, text=True,
                                        env=dict(os.environ, PYTHONPATH=str(paths.COVER_ROOT / "src")), timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr[-1000:])
                self.assertIn("usage:", result.stdout)

    def test_results_fallback_prefers_new_data_and_never_changes_write_root(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(paths.result_input("x", root=root), root / "x")
            (root / "archive" / "x").mkdir(parents=True)
            self.assertEqual(paths.result_input("x", root=root), root / "archive" / "x")
            (root / "x").mkdir()
            self.assertEqual(paths.result_input("x", root=root), root / "x")

    def test_float32_anchor_cache_reproduces_strict_threshold(self):
        anchors = np.array([-16.25, -17.25, -16.625, -17.375, -15.625], dtype=np.float32)
        self.assertEqual(online.anchor_cutoff(anchors), -17.325)

    def test_summary_rejects_swapped_seed_before_reading_metrics(self):
        row = dict(seed=3, protocol=dict(seed=7, source_sha256="abc"))
        with self.assertRaises(ValueError):
            online.summarize_runs([row])

    def test_source_checkout_launchers_respect_interpreter_override(self):
        with TemporaryDirectory() as tmp:
            for script in sorted((paths.COVER_ROOT / "scripts").glob("run_*.sh")):
                with self.subTest(script=script.name):
                    result = subprocess.run(["bash", str(script), "--help"], cwd=tmp, capture_output=True,
                                            text=True, env=dict(os.environ, COVER_PYTHON="/bin/echo"))
                    self.assertEqual(result.returncode, 0, result.stderr[-1000:])
                    self.assertIn("experiments/usb_sim/", result.stdout)
                    self.assertIn("--help", result.stdout)


if __name__ == "__main__":
    unittest.main()
