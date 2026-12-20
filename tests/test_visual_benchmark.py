"""Visual benchmark: denominators, history isolation and experiment identity."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from cover.online_head_verify import DualSpeedCoVeR
from experiments.visual_audit import run_visual_cover_benchmark as bench


class VisualBenchmarkTests(unittest.TestCase):
    def test_no_positives_do_not_cut_oracle_recall_in_half(self):
        empty = bench._cls_metrics([0]*9, [0]*9, [0]*9)
        self.assertIsNone(empty["recall"])
        self.assertIsNone(empty["precision"])
        one = bench._cls_metrics([1,0], [1,1], [1,0])
        pooled = bench._pooled_metrics([empty, one])
        self.assertEqual(pooled["fpr"], .1)
        self.assertEqual(pooled["recall"], 1.)
        self.assertEqual(pooled["added_fp"], 1)
        self.assertIsNone(bench._cls_metrics([1],[1],[1])["fpr"])
        with self.assertRaises(ValueError):
            bench._cls_metrics([0,1], [1], [1])

    def test_cache_requires_matching_protocol_and_complete_arms(self):
        self.assertTrue(hasattr(bench, "_load_cached"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.json"
            key = {"bc_steps":150, "arms":["zero"], "recovery_eps":5}
            trial = {"protocol":key, "arms":{"zero":{"curve":[{"rec_ep":5}]}}}
            path.write_text(json.dumps(trial))
            self.assertEqual(bench._load_cached(path, key), trial)
            with self.assertRaises(ValueError):
                bench._load_cached(path, dict(key, bc_steps=151))
            path.write_text(json.dumps({"arms":trial["arms"]}))
            with self.assertRaises(ValueError):
                bench._load_cached(path,key)
            path.write_text(json.dumps({"protocol":key, "arms":{}}))
            with self.assertRaises(ValueError):
                bench._load_cached(path,key)

    def test_relabel_differs_from_purge_and_never_reads_hidden_labels(self):
        self.assertTrue(hasattr(bench, "_history_rewards"))
        # A cold verifier falls back to the VLM. Only audited labels override it.
        ver = DualSpeedCoVeR.make_calibrated(.1)
        history = [dict(ep_idx=i, raw_rew=r, feat=np.eye(3)[i], score=float(r)) for i,r in enumerate([1,1,0])]
        confirmed = {0:0, 2:1}
        self.assertEqual(bench._history_rewards("keep", history, confirmed, ver, .5), [1,1,0])
        self.assertEqual(bench._history_rewards("purge", history, confirmed, ver, .5), [0,0,1])
        self.assertEqual(bench._history_rewards("relabel", history, confirmed, ver, .5), [0,1,1])

    def test_report_uses_recorded_parameters_and_fails_on_mixed_trials(self):
        self.assertTrue(hasattr(bench, "summarize_runs"))
        def run(seed):
            arm = dict(auc=0.,last2=0.,heldout=0.,held3=0.,sampled_fp=3,online_queries=1,
                       curve=[dict(rec_ep=7)],**bench._cls_metrics([0]*7,[0]*7,[0]*7))
            return dict(scenario="pick_cube", seed=seed, demo_pct=30, bc_steps=99, demo_count=5,
                        bc_eval_rate=.4, pre_eval_rate=0., p1_queries=8, arms={"zero":arm})
        with TemporaryDirectory() as tmp:
            summary = bench.summarize_runs([run(1),run(2)])
            self.assertIsNone(summary["overall"]["zero"]["recall"])
            self.assertEqual(summary["overall"]["zero"]["sampled_fp"],6)
            bench._write_readme(Path(tmp), summary)
            rendered = (Path(tmp)/"README.md").read_text()
            for s in ("99", "30%", "7", "—"):
                self.assertIn(s, rendered)
            with self.assertRaises(ValueError):
                bench.summarize_runs([run(1),dict(run(2),bc_steps=100)])
            with self.assertRaises(ValueError):
                bench.summarize_runs([run(1),run(1)])
