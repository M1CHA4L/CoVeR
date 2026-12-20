"""Behavioral checks for the controlled, paired CoVeR experiments."""
import unittest
from pathlib import Path
import numpy as np

from cover import bidirectional_audit as ba
from cover.online_head_verify import DualSpeedCoVeR
from experiments.visual_audit import run_bidirectional_online as rbo


def episode(ep, axis, raw=1, intervened=False):
    return ba.OnlineEpisodeRecord(ep, ep, np.eye(3)[axis], 1.0 if raw else -1.0,
                                  raw, raw, raw, "test", intervened=intervened)


def trained():
    v = DualSpeedCoVeR.make_calibrated(0.1, seed=9)
    for axis in [0, 0, 1, 1]:
        v.add_label(np.eye(3)[axis], int(axis == 0))
    return v


class ControlledAuditTests(unittest.TestCase):
    def test_recent_window_and_risk_are_independent_of_intervention_flag(self):
        v = trained()
        recs = [episode(1, 0), episode(2, 2, intervened=True)]
        ctrl = ba.BidirectionalAuditController(window_size=1, risk_threshold=0)
        chosen, _, _, diag = ctrl.select(v, 0, recs)
        self.assertEqual(chosen.ep, 2)
        self.assertEqual(diag['n_fp_cands'] + diag['n_fn_cands'], 1)
        recs[1].intervened = False
        self.assertEqual(ctrl.select(v, 0, recs)[3], diag)
        recs[1].intervened = True
        recs[1].confirmed = 0
        self.assertIsNone(ctrl.select(v, 0, recs))

    def test_controlled_forks_vary_only_one_setting(self):
        self.assertTrue({'gated_confirmed', 'gated_with_interventions', 'cf_gain_gated'} <= set(rbo.ARMS))
        base = rbo.arm_config('error_risk_gated', 'directional')
        self.assertEqual(rbo.arm_config('gated_confirmed', 'directional'),
                         dict(base, relabel_mode='confirmed_only'))
        self.assertTrue(base["include_intervened"])
        self.assertEqual(rbo.arm_config('gated_with_interventions', 'directional'), base)
        self.assertEqual(rbo.arm_config('gated_autonomous_only', 'directional'),
                         dict(base, include_intervened=False))
        self.assertEqual(rbo.arm_config('cf_gain_gated', 'directional'),
                         dict(base, strategy='cf_gain_gated'))

    def test_no_extra_calibration_needs_no_file_or_negative_examples(self):
        cutoff, source = rbo.cutoff_spec('usb_insertion', Path('/missing'), 'demo_anchors')
        self.assertIsNone(cutoff)
        self.assertEqual(source, 'demo_anchors')
        self.assertAlmostEqual(rbo.anchor_cutoff([-5.,-4.,-3.,-2.,-1.]), -4.6)
        with self.assertRaises(ValueError):
            rbo.anchor_cutoff([np.nan])

    def test_counterfactual_is_binary_order_invariant_and_does_not_train_live_head(self):
        v = trained()
        old = [episode(1,1,0), episode(2,1,0)]
        new = [episode(3,0), episode(4,0)]
        state = v.head.rng.bit_generator.state
        n = len(v.head.labels)
        scores = ba.counterfactual_gain(v, 0, old, new, new[0])
        self.assertEqual(scores['gain_before'], 1)
        self.assertGreater(scores['drop_if_no'], 0)
        self.assertEqual(scores['drop_if_yes'], 0)
        self.assertEqual(ba.counterfactual_gain(v, 0, old[::-1], new[::-1], new[0]), scores)
        self.assertEqual(v.head.rng.bit_generator.state, state)
        self.assertEqual(len(v.head.labels), n)
        self.assertEqual(v.predict_online(new[0].feat, 1, 0)[0], 1)
        ctrl = ba.BidirectionalAuditController(strategy='cf_gain_gated', window_size=2, risk_threshold=0)
        found = ctrl.select(v, 0, old + [episode(9, 1, intervened=True)] + new)
        self.assertGreater(found[3]['expected_gain_loss'], 0)
        self.assertEqual(found[3]['gain_before'], 1)

    def test_same_head_removes_progress_due_to_classifier_change(self):
        old = dict(ep=1, truths=[0], raw_preds=[1], ver_preds=[0])
        new = dict(ep=2, truths=[0], raw_preds=[1], ver_preds=[1], previous_rescored=[1])
        self.assertEqual(rbo._progress_faithfulness([old,new])['ver_false_progress'], 1)
        self.assertEqual(rbo._progress_faithfulness([old,new], same_head=True)['ver_false_progress'], 0)

    def test_summary_rejects_mixed_code_and_repeated_seeds(self):
        item = dict(protocol=dict(seed=1, source_sha256='a'), seed=1)
        for other in [item, dict(protocol=dict(seed=2, source_sha256='b'), seed=2)]:
            with self.assertRaises(ValueError):
                rbo.summarize_runs([item, other])


class ProtocolTests(unittest.TestCase):
    def test_historical_merge_requires_explicit_opt_in(self):
        from experiments.visual_audit import summarize_multitask_audit as sm
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'legacy'):
                sm._load_task_seed_docs(Path(tmp), 'pick_cube', [251])

    def test_protocol_isolation_catches_modified_prefix_and_revisions(self):
        from experiments.visual_audit import summarize_multitask_audit as sm
        from copy import deepcopy

        row = dict(ep=1, start=10, raw=1, truth=0, score=0.7, interventions=0)
        d = dict(task='push_cube', seed=1, prefix=1, protocol=dict(seed=1, task='push_cube',
                 prefix=1, source_sha256='A', risk_threshold=.35),
                 arms={a: dict(log=[dict(row)]) for a in sm.ARMS})
        other = deepcopy(d)
        other['seed'] = other['protocol']['seed'] = 2
        sm.validate_sources([d, other])
        for key, value in [('source_sha256','B'), ('risk_threshold',.20)]:
            broken = deepcopy(other)
            broken['protocol'][key] = value
            with self.assertRaises(ValueError):
                sm.validate_sources([d, broken])
        other['arms']['cover_orig']['log'][0]['start'] = 12
        with self.assertRaises(ValueError):
            sm.validate_sources([d, other])

    def test_resume_refuses_seed_protocol_drift(self):
        a = dict(seed=1, protocol=dict(seed=1, source_sha256='a'))
        b = dict(seed=2, protocol=dict(seed=1, source_sha256='a'))
        with self.assertRaises(ValueError):
            from experiments.visual_audit import summarize_multitask_audit as sm
            sm.validate_sources([a,b])


class CrossFitTests(unittest.TestCase):
    def test_evaluation_truth_never_changes_selection_or_virtual_scores(self):
        from experiments.visual_audit import audit_gain_probes as audit
        # Four matched starts, first two used only for ranking and the others for scoring.
        old = [episode(i, 1, 0) for i in range(4)]
        new = [episode(i+4, 0) for i in range(4)]
        v = trained()
        result = audit.evaluate_fold(v, 0, old, new, np.zeros((2,4),int), (0,1), (2,3), threshold=0)
        truth = np.zeros((2,4),int)
        truth[1,2:] = 1
        alt = audit.evaluate_fold(v, 0, old, new, truth, (0,1), (2,3), threshold=0)
        self.assertEqual(result['true_gain'], 0)
        self.assertEqual(alt['true_gain'], 1)
        self.assertEqual(result['gain_before'], 1)
        self.assertEqual(result['cf_gain_gated']['selection'], alt['cf_gain_gated']['selection'])
        self.assertIn(result['cf_gain_gated']['selection']['index'], [0,1])
        self.assertEqual(result['cf_gain_gated']['abs_error'], 0)
        self.assertEqual(alt['cf_gain_gated']['abs_error'], 1)
        self.assertEqual(len(v.head.labels), 4)
        with self.assertRaises(ValueError):
            audit.evaluate_fold(v, 0, old, new, truth, (0,1), (1,2))

    def test_abstentions_stay_in_comparison(self):
        from experiments.visual_audit import audit_gain_probes as audit
        old = [episode(i, 1, 0) for i in range(4)]
        new = [episode(i+4, 0) for i in range(4)]
        result = audit.evaluate_fold(trained(), 0, old, new, np.zeros((2,4),int), (0,1), (2,3), threshold=1)
        self.assertIsNone(result['cf_gain_gated']['selection'])
        totals = audit.summarize([result])
        self.assertEqual(totals['cf_gain_gated']['queries'], 0)
        self.assertEqual(totals['cf_gain_gated']['false_progress'], 1)
        self.assertEqual(totals['cf_gain_gated']['mae_pp'], 100)


class DemoCutoffTests(unittest.TestCase):
    def test_only_purchased_scores_used_in_order(self):
        from experiments.visual_audit import eval_demo_cutoff as ed
        # Correction for ep 2 is made at ep 4. Its label cannot enter the head at ep 3.
        doc = dict(prefix_audit_episodes=[1], arms=dict(error_risk_gated=dict(
            log=[dict(score=-2),dict(score=-1),dict(score=9),dict(score=8)],
            query_events=[dict(queried_ep=2,at_ep=4)])))
        self.assertEqual(ed.confirmed_scores(doc, 3), [-2])
        self.assertEqual(ed.confirmed_scores(doc, 4), [-2, -1])

    def test_refit_preserves_labels_and_recomputes_weight_for_new_cutoff(self):
        from experiments.visual_audit import eval_demo_cutoff as ed
        z = dict(seed=3, radius=.1, anchor_scores=np.array([1.,2.]),
                 ver_40_labels=np.array([1,1,0]), ver_40_features=np.eye(3),
                 ver_40_audit_probs=np.array([1.,1.,.5]))
        low = ed.refit(z, 40, [0.0], -1.0)
        high = ed.refit(z, 40, [0.0], 1.0)
        self.assertEqual(low.head.labels, [1,1,0])
        self.assertEqual(high.head.labels, [1,1,0])
        self.assertEqual(low.head.weights, [1.,1.,2.])
        self.assertEqual(high.head.weights, [1.,1.,1.])
        with self.assertRaises(ValueError):
            ed.refit(z, 40, [], 0.)
