from pathlib import Path
import tempfile
import unittest

import numpy as np
from cover.real_robot.cover_server import CoVeRRealRobotEngine
from cover.real_robot import hilserl_bridge as bridge
from test_real_ur7e_bridge import _FakeCubeLiftEnv, _MockMemoryEfficientBuffer


def score(video):
    return 1., np.array([1., 0.]) if video.mean() > 100 else np.array([0., 1.])


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.video = np.zeros((2, 24, 48, 3), dtype=np.uint8)

    def engine(self, **kw):
        return CoVeRRealRobotEngine(score, log_dir=self.path, state_path=self.path/'state.db', **kw)

    def test_correction_replaces_evidence_even_after_restart(self):
        e = self.engine()
        e.add_anchor(self.video+255, 1)
        e.score_episode("a", 1, self.video)
        e.score_episode("b", 2, self.video+255)
        e.confirm_episode("a", "failure")
        e.confirm_episode("a", "failure")
        e.confirm_episode("b", "failure")
        e.confirm_episode("a", "success")
        for x in (e, self.engine()):
            self.assertEqual((x.ver.n_pos, x.ver.n_neg), (2, 1))
            self.assertEqual(x.ver.head.labels, [1, 1, 0])
            self.assertEqual(x.get_relabel_updates()['updates'], {'a':1., 'b':0.})

    def test_same_reward_confirmation_is_published_and_can_be_revoked(self):
        e = self.engine()
        e.score_episode("a", 1, self.video)
        e.confirm_episode("a", "success")
        response = e.get_relabel_updates()
        self.assertEqual(response.get("confirmations"), {"a":1})
        e.confirm_episode("a", "failure")
        self.assertEqual(self.engine().get_relabel_updates(response["relabel_version"])["confirmations"], {"a":0})

    def test_score_retry_after_response_loss_is_idempotent(self):
        e = self.engine()
        e.score_episode("ep", 1, self.video)
        e.confirm_episode("ep", "failure")
        restored = self.engine()
        self.assertEqual(restored.score_episode("ep",1,self.video)["issued_reward"], 0.)
        self.assertEqual(len((self.path/"episodes.jsonl").read_text().splitlines()), 1)
        with self.assertRaises(ValueError):
            restored.score_episode("ep",1,self.video+1)

    def test_cold_positive_is_always_suggested(self):
        result = self.engine().score_episode("positive", 1, self.video)
        self.assertEqual(result["audit_prob"], 1.)
        self.assertTrue(result["suggest_audit"])

    def test_late_successful_response_can_resolve_unknown_reward(self):
        engine = self.engine()
        engine.score_episode("ep", 1, self.video)
        self.assertEqual(engine.resolve_scores(["ep","missing"]), {"ep":1.})

    def test_blind_eval_never_uses_positive_model_reward_or_intervention_as_gold(self):
        from cover.real_robot import blind_eval
        env = _FakeCubeLiftEnv(steps_to_done=2)
        def act(obs):
            return np.zeros(5)
        manifest = []
        for assisted in (False,False,False,True):
            env.intervene_next = assisted
            row = blind_eval.collect(env, act, self.path)
            manifest.append(row)
            self.assertNotIn("reward", row)
            self.assertEqual(row["assisted"], assisted)
            self.assertEqual(len(np.load(self.path / row["clip"])), 3)
        self.assertIsNone(blind_eval.summarize(manifest,{})["autonomous_success_rate"])
        labels = dict(zip([r["episode_id"] for r in manifest], ["failure","success","ambiguous","success"]))
        stats = blind_eval.summarize(manifest,labels)
        self.assertEqual(stats["autonomous_success_rate"],0.5)
        self.assertEqual((stats["assisted"],stats["unresolved"]), (1,1))

    def test_unknown_terminal_stays_unsampleable_until_resolved(self):
        class Offline:
            def score_episode(self,*args,**kw):
                raise TimeoutError("offline")
        env = bridge.CoVeREpisodeRewardWrapper(_FakeCubeLiftEnv(steps_to_done=1), Offline())
        env.reset()
        _, _, _, _, info = env.step(np.zeros(5))
        self.assertTrue(info.get("cover_reward_pending"))
        buf = bridge.make_relabelable_datastore_class(_MockMemoryEfficientBuffer)()
        buf.insert(dict(rewards=0., masks=0., dones=True, cover_episode_id="x",
                        cover_is_terminal=True,cover_reward_pending=True))
        self.assertFalse(buf.eligible_indices()[1])
        buf.apply_cover_relabel({"x":0.})
        self.assertTrue(buf.eligible_indices()[1])
        self.assertEqual(buf.dataset_dict["masks"][1], 0.)

    def test_late_confirmation_controls_all_intervention_steps_and_both_reward_copies(self):
        factory = bridge.make_relabelable_datastore_class(_MockMemoryEfficientBuffer)
        replay, demo = factory(), factory()
        for last in (False, True):
            tr = dict(rewards=float(last), masks=float(not last), dones=last, cover_episode_id="x",
                      cover_is_terminal=last)
            replay.insert(tr)
            demo.insert({**tr,"cover_requires_confirmation":True})
        self.assertFalse(demo.eligible_indices().any())
        bridge.apply_feedback(replay,demo,{"updates":{},"confirmations":{"x":1}})
        self.assertEqual(np.flatnonzero(demo.eligible_indices()).tolist(), [1,2])
        bridge.apply_feedback(replay,demo,{"updates":{"x":0.},"confirmations":{"x":0}})
        for buf in (demo,replay):
            self.assertEqual(buf.dataset_dict["rewards"][1:3].tolist(),[0.,0.])
            self.assertEqual(buf.dataset_dict["masks"][1:3].tolist(),[1.,0.])
        self.assertFalse(demo.eligible_indices().any())
        self.assertTrue(replay.eligible_indices()[2])

    def test_audit_floor_does_not_just_appear_in_logs(self):
        e = CoVeRRealRobotEngine(lambda v:(-5., np.array([1.,0.])), log_dir=self.path,seed=19)
        res=[e.score_episode(str(i),i,self.video) for i in range(200)]
        self.assertTrue(all(r["audit_prob"]==.1 for r in res))
        n=sum(r["suggest_audit"] for r in res)
        self.assertGreater(n,0)
        self.assertLess(n,50)

    def test_lost_request_recovered_from_disk_and_in_both_buffers(self):
        class BrokenClient(bridge.CoVeRHTTPClient):
            def _request_json(self,*args):
                raise TimeoutError("service unavailable")
        folder = self.path/"pending"
        client = BrokenClient(pending_dir=folder)
        with self.assertRaises(TimeoutError):
            client.score_episode("offline", 1, self.video)
        engine = self.engine()
        factory = bridge.make_relabelable_datastore_class(_MockMemoryEfficientBuffer)
        replay, demo = factory(), factory()
        for buf in (replay, demo):
            buf.insert(dict(rewards=0., masks=0., dones=True, cover_episode_id="offline",
                            cover_is_terminal=True, cover_reward_pending=True))
        self.assertEqual(bridge.retry_pending_scores(engine,folder), 1)
        self.assertEqual(bridge.retry_pending_scores(engine,folder), 0)
        bridge.poll_feedback(engine, replay, demo, 0)
        for buf in (replay,demo):
            self.assertTrue(buf.eligible_indices()[1])
            self.assertEqual(buf.dataset_dict["rewards"][1], 1.)

    def test_alt_confirmations_use_same_misclassification_weight_as_sim(self):
        e = CoVeRRealRobotEngine(lambda v:(-5., np.array([1.,0.])), log_dir=self.path)
        e.score_episode("ep",1,self.video)
        e.confirm_episode("ep","failure")
        self.assertEqual(e.ver.hard_negatives,0)
        e.confirm_episode("ep","success")
        self.assertEqual(e.ver.hard_positives,1)
        e.confirm_episode("ep","failure")
        self.assertEqual(e.ver.hard_positives,0)

    def test_mask_applies_at_sample_and_releases_on_eviction(self):
        class Sampler(_MockMemoryEfficientBuffer):
            def sample(self):
                return self.dataset_dict["rewards"][self._is_correct_index].tolist()
        demo = bridge.make_relabelable_datastore_class(Sampler)(capacity=8)
        replay = bridge.make_relabelable_datastore_class(Sampler)(capacity=8)
        tr = dict(rewards=0., masks=0., dones=True)
        demo.insert(tr)
        demo.insert({**tr,"cover_episode_id":"x","cover_is_terminal":True,
                     "cover_requires_confirmation":True,"rewards":1.})
        self.assertEqual(demo.sample(),[0.])
        bridge.apply_feedback(replay,demo,{"confirmations":{"x":1}})
        self.assertEqual(demo.sample(),[0.,1.])
        for _ in range(6):
            demo.insert(tr)
        before = demo.sample()
        bridge.apply_feedback(replay,demo,{"confirmations":{"x":0}})
        self.assertEqual(demo.sample(),before)

    def test_random_stream_is_logged_and_operator_delay_is_not_assumed_zero(self):
        import json
        e = self.engine()
        for i in range(60):
            e.score_episode(str(i), i, self.video)
        e.confirm_episode("1","success")
        records = [json.loads(s) for s in (self.path/"episodes.jsonl").read_text().splitlines()]
        self.assertTrue(0 < sum(r["random_audit"] for r in records) < len(records))
        self.assertTrue(all(r["random_audit"] == (r["audit_draw"] < r["random_audit_prob"])
                            and r["suggest_audit"] for r in records))
        ev = json.loads((self.path/"events.jsonl").read_text())
        self.assertEqual(ev["observed_episode_index"],59)
        self.assertEqual(ev["delay_episodes"],58)
        self.assertFalse(e.ver.gate_use_ipw)

    def test_pending_and_truncation_masks(self):
        for done,truncated,shadow,mask in [(1,0,False,0.),(0,1,False,0.),(0,1,True,1.),(0,0,False,1.)]:
            self.assertEqual(bridge.bootstrap_mask(done,truncated,shadow), mask)

    def test_blind_eval_requires_an_existing_checkpoint_before_reset(self):
        from cover.real_robot import blind_eval
        with self.assertRaises(FileNotFoundError):
            blind_eval.validate_checkpoint(self.path, 400, 10)
        (self.path/"checkpoint_400").mkdir()
        with self.assertRaises(ValueError):
            blind_eval.validate_checkpoint(self.path, 400, 0)
        blind_eval.validate_checkpoint(self.path, 400, 10)

    def test_replayed_http_request_resolves_without_duplicate_evidence(self):
        from cover.real_robot.cover_server import CoVeRHTTPServer
        import threading
        e = self.engine()
        server = CoVeRHTTPServer(("127.0.0.1",0),e)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        client = bridge.CoVeRHTTPClient(f"http://127.0.0.1:{server.server_address[1]}")
        client.score_episode("offline", 1, self.video)
        client.confirm_episode("offline", "failure")
        self.assertEqual(client.resolve_scores(["offline","unknown"]),{"offline":0.})
        self.assertEqual(client.score_episode("offline", 1, self.video)["issued_reward"],0.)
        self.assertEqual(client.get_relabel_updates()["confirmations"], {"offline":0})
        self.assertEqual(len((self.path/"episodes.jsonl").read_text().splitlines()),1)
