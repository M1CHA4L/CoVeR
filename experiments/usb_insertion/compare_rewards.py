"""Paired state-SAC USB experiment with HIL-SERL-style frozen ResNet or CoVeR rewards."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
for directory in (SCRIPT_DIR.parent / "core_recovery", SCRIPT_DIR.parent / "multitask_sim"):
    sys.path.insert(0, str(directory))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

from cover.envs import TASK_SPECS, make_task_env
from cover.paths import MODEL_PATH
from cover.real_robot.cover_server import CoVeRRealRobotEngine, QwenVisualVideoScorer
from cover.rl_sac import make_rlpd_uniform_iter, new_sac_learner
from cover.transitions import record_decoupled_episode
from cover.usb_rollouts import ALIGN_TICKS, CLEARANCE_MM, EVAL_SEEDS, INSERT_TICKS, drive_phase
from lerobot.rl.buffer import ReplayBuffer
from run_decoupled_core_control import generate_decoupled_task_demos, rollout_decoupled_episode
from run_multitask_benchmark import make_schedule

TASK = "usb_insertion"
SPEC = TASK_SPECS[TASK]
HORIZON = SPEC["horizon"]
UPDATES = 50
RENDER = 192
FRESH_SEEDS = tuple(range(5501, 5533))
DEV = "cuda:0"
RESNET_REVISION = "60e4365989619db6365ba92b1169d5dcc143d165"
ARMS = ("static_resnet", "cover")
CHECK_EVERY = 5
SUCCESS_TARGET = 8
STREAK = 3

# Absolute targets intentionally include near-boundary, rim-contact and missed-socket failures.
SCENARIOS = (
    ("seat_low", (0., 0.), 9.45),
    ("seat_mid", (0., 0.), 10.4),
    ("seat_high", (0., 0.), 11.3),
    ("seat_stop", (0., 0.), 12.8),
    ("shallow", (0., 0.), 5.8),
    ("almost", (0., 0.), 8.55),
    ("rim_x_pos", (1.5, 0.), 12.8),
    ("rim_y_neg", (0., -1.3), 12.8),
    ("miss_high", (0., 12.), 17.5),
    ("hover", (-1.2, 1.1), -2.8),
)
DATA_SPLITS = {"train": range(3101, 3119), "validation": range(3301, 3307), "test": range(3401, 3407)}


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def camera_side(env):
    return env.unwrapped._camera("side")


def collect_classifier_data(cfg, out):
    started = time.perf_counter()
    sets, records = {}, {}
    for split, seeds in DATA_SPLITS.items():
        images, labels = [], []
        records[split] = []
        start = time.perf_counter()
        for seed in seeds:
            rng = np.random.default_rng(seed)
            for name, offset, depth in SCENARIOS:
                sign = 1 if rng.random() >= .5 else -1
                xy = sign * np.array(offset) + rng.uniform(-.14, .14, 2)
                final_target = depth + float(rng.uniform(-.19, .19))
                cfg.reset(seed=seed)
                drive_phase(cfg, xy, CLEARANCE_MM, ALIGN_TICKS)
                drive_phase(cfg, xy, final_target, INSERT_TICKS)
                info = cfg.metrics()
                images.append(camera_side(cfg))
                label = int(info["is_success"])
                labels.append(label)
                records[split].append({"fixture_seed": seed, "scenario": name, "label": label,
                                       "depth_mm": info["depth_mm"], "offset_mm": info["offset_mm"].tolist()})
        sets[split] = (np.stack(images), np.asarray(labels, dtype=np.int64))
        print(f"classifier {split}: n={len(labels)} positives={sum(labels)} ({time.perf_counter()-start:.1f}s)", flush=True)
    collect_s = time.perf_counter() - started
    save_json(out / "classifier_data.json", records)
    np.savez_compressed(out / "classifier_images.npz", **{
        f"{split}_{name}": array
        for split, pair in sets.items()
        for name, array in zip(("images", "labels"), pair, strict=True)
    })
    return sets, collect_s


class SpatialPooling(nn.Module):
    def __init__(self, channels=512, height=4, width=4, embeddings=8):
        super().__init__()
        self.kernel = nn.Parameter(torch.empty(channels, height * width, embeddings))
        nn.init.normal_(self.kernel, std=1 / math.sqrt(height * width * channels))

    def forward(self, x):
        return torch.einsum("bcs,cse->bce", x.flatten(2), self.kernel).flatten(1)


class StaticClassifier:
    """Torch ResNet-10 port of the single-view HIL-SERL classifier architecture."""

    def __init__(self):
        self.backbone = AutoModel.from_pretrained(
            "lerobot/resnet10", revision=RESNET_REVISION, trust_remote_code=True, local_files_only=True,
        ).eval().requires_grad_(False).to(DEV)
        self.mean = torch.tensor([.485,.456,.406], device=DEV).reshape(1,3,1,1)
        self.std = torch.tensor([.229,.224,.225], device=DEV).reshape(1,3,1,1)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(0)
            self.head = nn.Sequential(
                SpatialPooling(), nn.Dropout(.1), nn.Linear(512*8,256), nn.LayerNorm(256, eps=1e-6),
                nn.Tanh(), nn.Linear(256,256), nn.Dropout(.1), nn.LayerNorm(256, eps=1e-6),
                nn.ReLU(), nn.Linear(256,1),
            ).to(DEV)
        self.threshold = .7

    def pixels(self, images):
        tensor = torch.as_tensor(images, device=DEV).permute(0,3,1,2).float() / 255
        return F.interpolate(tensor, size=(128,128), mode="bilinear", align_corners=False, antialias=True)

    @torch.no_grad()
    def features(self, pixels):
        return self.backbone((pixels-self.mean) / self.std).last_hidden_state

    @torch.no_grad()
    def probabilities(self, images):
        self.head.eval()
        inputs = self.pixels(images)
        return torch.cat([self.head(self.features(batch)).sigmoid().squeeze(-1) for batch in inputs.split(32)]
                         ).cpu().numpy()

    def fit(self, images, labels):
        torch.cuda.synchronize()
        started = time.perf_counter()
        rng = np.random.default_rng(701)
        opt = torch.optim.Adam(self.head.parameters(), lr=1e-4)
        positives = np.flatnonzero(labels == 1)
        negatives = np.flatnonzero(labels == 0)
        inputs = F.pad(self.pixels(images), (4,4,4,4), mode="replicate").permute(0,2,3,1)
        indices = torch.arange(128, device=DEV)
        self.head.train()
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(702)
            for step in range(150):
                opt.zero_grad()
                ids = np.concatenate((rng.choice(positives, 128), rng.choice(negatives, 128)))
                rng.shuffle(ids)
                for batch in np.split(ids, 4):
                    offsets = torch.tensor(rng.integers(0,9,size=(len(batch),2)), device=DEV)
                    rows = offsets[:,0,None,None] + indices[None,:,None]
                    cols = offsets[:,1,None,None] + indices[None,None,:]
                    crop = inputs[torch.as_tensor(batch,device=DEV)[:,None,None],rows,cols].permute(0,3,1,2)
                    logits = self.head(self.features(crop)).squeeze(-1)
                    truth = torch.tensor(labels[batch],device=DEV,dtype=torch.float32)
                    loss = F.binary_cross_entropy_with_logits(logits, truth) / 4
                    loss.backward()
                opt.step()
                if step in (49,99,149):
                    print(f"classifier train {step+1}/150", flush=True)
        self.head.eval()
        torch.cuda.synchronize()
        return time.perf_counter() - started


def classification_metrics(labels, preds):
    tp = int(np.sum((labels == 1) & preds))
    tn = int(np.sum((labels == 0) & ~preds))
    fp = int(np.sum((labels == 0) & preds))
    fn = int(np.sum((labels == 1) & ~preds))
    sensitivity = tp / (tp+fn)
    specificity = tn / (tn+fp)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, sensitivity=sensitivity, specificity=specificity,
                balanced_accuracy=(sensitivity+specificity)/2)


def setup_classifier(out, dataset):
    torch.cuda.synchronize()
    t = time.perf_counter()
    model = StaticClassifier()
    torch.cuda.synchronize()
    startup = time.perf_counter() - t
    fit_time = model.fit(*dataset["train"])
    t = time.perf_counter()
    images, labels = dataset["validation"]
    probs = model.probabilities(images)
    thresholds = np.linspace(.05,.95,91)
    # Tune only on the separate validation fixtures. Prefer fewer false positives on a tie.
    def rank(th):
        metrics = classification_metrics(labels, probs >= th)
        return metrics["balanced_accuracy"], -metrics["fp"], -abs(th - .7)
    model.threshold = float(max(thresholds, key=rank))
    tune_time = time.perf_counter() - t
    test_probs = model.probabilities(dataset["test"][0])
    metrics = {
        "backbone_load_s": startup, "fit_s": fit_time, "threshold_validation_s": tune_time,
        "threshold": model.threshold,
        "validation": classification_metrics(labels, probs >= model.threshold),
        "independent_scripted_test": classification_metrics(dataset["test"][1], test_probs >= model.threshold),
    }
    torch.save({"head": model.head.state_dict(), "threshold": model.threshold, "revision": RESNET_REVISION},
               out / "classifier.pt")
    print(f"classifier prep {metrics}", flush=True)
    return model, metrics


def setup_cover(model, seed, anchors, root):
    start = time.perf_counter()
    with torch.random.fork_rng(devices=[0]):
        pairs = [model(video) for video in anchors]
    scores, features = zip(*pairs, strict=True)
    features = np.asarray(features)
    distances = np.maximum(0., 1. - features @ features.T)
    np.fill_diagonal(distances, np.inf)
    radius = float(max(.01, np.median(distances.min(axis=1)) / 2))
    threshold = float(np.nextafter(min(scores), -np.inf))
    cache = {id(video): pair for video, pair in zip(anchors, pairs, strict=True)}

    def cached_score(clip):
        if id(clip) in cache:
            return cache[id(clip)]
        with torch.random.fork_rng(devices=[0]):
            return model(clip)

    engine = CoVeRRealRobotEngine(cached_score, log_dir=root/"logs", vlm_threshold=threshold,
                                 radius=radius, audit_probability=.10, alpha=.05, gate_min_audited=4,
                                 conformal_mode="insample", seed=seed)
    for i, video in enumerate(anchors, 1):
        engine.add_anchor(video, 1, episode_id=f"demo_{i}", source="shared_demo")
    return engine, {"anchor_scoring_s": time.perf_counter()-start, "threshold":threshold, "radius":radius}


def evaluate(env, policy, seeds):
    was_training = policy.training
    policy.eval()
    trials = []
    try:
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                _, info, _ = rollout_decoupled_episode(TASK, env, seed, policy, mode="deterministic",
                                                        terminate_on_success=False, capture=False)
                trials.append({"reset": seed, "full": bool(info["terminal_success"]), "depth_mm": info["depth_mm"]})
    finally:
        policy.train(was_training)
    return {"solved": sum(x["full"] for x in trials), "total": len(trials), "trials": trials}


def fingerprint(policy):
    return hashlib.sha256(b"".join(a.detach().cpu().numpy().tobytes()
                                   for a in policy.state_dict().values())).hexdigest()


def run_arm(seed, arm, args, out, demos, anchors, demo_time, static, static_meta, qwen, qwen_load_s):
    is_cover = arm == "cover"
    folder = out / f"seed_{seed}" / arm
    folder.mkdir(parents=True)
    engine, metadata = setup_cover(qwen, seed, anchors, folder) if is_cover else (None, static_meta)
    policy, learner = new_sac_learner(
        SPEC["state_dim"], SPEC["action_dim"], seed, discount=SPEC["discount"],
        temperature_init=SPEC["temp_init"], target_entropy=SPEC["target_entropy"], bootstrap_on_trunc=False,
    )
    initial_digest = fingerprint(policy)
    offline = ReplayBuffer(capacity=len(demos), device="cpu", use_drq=False)
    replay = ReplayBuffer(capacity=len(demos)+args.episodes*HORIZON+1, device="cpu", use_drq=False)
    for transition in demos:
        offline.add(*transition)
        replay.add(*transition)
    batches = make_rlpd_uniform_iter(offline, replay, np.random.default_rng(seed), batch_size=64)

    rows, points = {}, []
    pending = None
    audit_count = version = 0
    consecutive = 0
    stable = None
    stable_policy = None
    with make_task_env(TASK, render_size=RENDER) as env, make_task_env(TASK) as test:
        initial_evaluation = evaluate(test, policy, EVAL_SEEDS)
        points.append({"episode":0,"online_s":0.,**initial_evaluation})
        start = time.perf_counter()
        for ep, reset_seed in enumerate(make_schedule(seed,args.episodes),1):
            steps, info, video = rollout_decoupled_episode(
                TASK, env, reset_seed, policy, mode="stochastic", terminate_on_success=False, capture=is_cover)
            assert len(steps) == HORIZON
            id_ = f"ep_{ep:04d}"
            if is_cover:
                prediction = engine.score_episode(id_, ep, video, episode_length=len(steps))
                issued = int(prediction["issued_reward"])
                score = prediction["vlm_score"]
                raw_prior = prediction["vlm_reward"]
                suggestion = prediction["suggest_audit"]
            else:
                score = float(static.probabilities(camera_side(env)[None])[0])
                issued = int(score >= static.threshold)
                raw_prior, suggestion = None, False
            for tr in record_decoupled_episode(steps, episode_reward=issued, horizon=HORIZON,
                                               terminate_on_success=False):
                replay.add(*tr)
            rows[id_] = {"episode":ep, "reset_seed":reset_seed, "label":int(info["terminal_success"]),
                         "first_reward":issued, "replay_reward":issued, "raw_vlm_reward":raw_prior,
                         "score":score, "slot":replay.position-1, "confirmed":False,
                         "audit_suggested":bool(suggestion)}

            if pending:
                reviewed = rows[pending]
                outcome = "success" if reviewed["label"] else "failure"
                engine.confirm_episode(pending, outcome, event_type="next_round_simulator_audit",
                                       observed_episode_index=ep)
                reviewed["confirmed"] = True
                audit_count += 1
                result = engine.get_relabel_updates(version)
                version = result["relabel_version"]
                for affected, reward in result["updates"].items():
                    row = rows[affected]
                    slot = row["slot"]
                    assert not replay.dones[slot] and replay.truncateds[slot]
                    replay.rewards[slot] = reward
                    row["replay_reward"] = int(reward)
            pending = id_ if suggestion else None
            for _ in range(UPDATES):
                learner.update(batches)

            if ep % CHECK_EVERY:
                continue
            check = evaluate(test, policy, EVAL_SEEDS)
            points.append({"episode":ep,"online_s":time.perf_counter()-start, **check})
            consecutive = consecutive + 1 if check["solved"] >= SUCCESS_TARGET else 0
            if consecutive >= STREAK and stable is None:
                stable = {"episode":ep, "environment_steps":ep*HORIZON, "updates":ep*UPDATES,
                          "online_s":points[-1]["online_s"], "audits":audit_count}
                stable_policy = deepcopy(policy.state_dict())
                print(f"STABLE seed={seed} {arm} at ep={ep} steps={ep*HORIZON}", flush=True)
            if ep % 10 == 0 or stable and ep == stable["episode"]:
                print(f"seed={seed} {arm} ep={ep:02d}: {check['solved']}/9 audits={audit_count}", flush=True)
        elapsed = time.perf_counter() - start
        final = evaluate(test, policy, FRESH_SEEDS)
        if stable_policy is not None:
            policy.load_state_dict(stable_policy)
            stable["independent"] = evaluate(test, policy, FRESH_SEEDS)
            torch.save(stable_policy, folder/"stable_policy.pt")

    def confusion(field):
        return dict(Counter({key:sum(row["label"] == true and row[field] == pred for row in rows.values())
                             for key,true,pred in [("tp",1,1),("tn",0,0),("fp",0,1),("fn",1,0)]}))
    startup_s = qwen_load_s if is_cover else static_meta["backbone_load_s"]
    task_prep_s = metadata["anchor_scoring_s"] if is_cover else (
        static_meta["collection_s"]+static_meta["fit_s"]+static_meta["threshold_validation_s"])
    report = {"seed":seed,"arm":arm,"episodes":args.episodes,"initial_policy_sha256":initial_digest,
              "common_demo_steps":len(demos),"demo_successes":int(sum(float(tr[2]) for tr in demos)),
              "demo_s":demo_time,"backbone_load_s":startup_s,"reward_preparation_s":task_prep_s,
              "online_training_and_periodic_eval_s":elapsed,"stable":stable,
              "wall_to_stable_s":None if stable is None else demo_time+startup_s+task_prep_s+stable["online_s"],
              "final_heldout":points[-1]["solved"],"final_independent":final,"audit_count":audit_count,
              "first_reward":confusion("first_reward"),"final_replay":confusion("replay_reward"),
              "checks":points,"training":list(rows.values()),"reward_setup":metadata}
    save_json(folder/"report.json",report)
    print(f"DONE seed={seed} {arm} final fresh={final['solved']}/{final['total']} "
          f"issued_FPs={report['first_reward']['fp']} replay_FPs={report['final_replay']['fp']}",flush=True)
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[19,23,29,31])
    p.add_argument("--episodes",type=int,default=80)
    args = p.parse_args()
    if args.episodes < CHECK_EVERY or args.episodes % CHECK_EVERY:
        p.error("--episodes must be a positive multiple of 5")
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        p.error("Choose a fresh --out directory")
    save_json(out/"protocol.json", {
        "task":TASK,"seeds":args.seeds,"arms": ARMS,"horizon":HORIZON,"episodes":args.episodes,
        "updates_per_episode":UPDATES,"batch_size":64,"held_out_resets":EVAL_SEEDS,"blind_resets":FRESH_SEEDS,
        "success_target_of_9":SUCCESS_TARGET,"consecutive_checkpoints":STREAK,"eval_episode_spacing":CHECK_EVERY,
        "matching":"same CPU state SAC, initial seed, demos, reset schedule, evaluation seeds, fixed horizon terminal reward",
        "resnet":"official-style single-side-frame reward classifier, cached PyTorch ResNet-10 with learned spatial pooling and dropout head",
        "cover":"frozen Qwen3-VL-2B on paired clips, positive anchors from shared demonstrations, selected audits answered by simulator next episode",
        "accounting":"wall time is local compute/rollout time, with simulator labeling rather than human annotation",
    })

    with make_task_env(TASK,render_size=RENDER) as wrapper:
        data, collection = collect_classifier_data(wrapper.unwrapped,out)
    static, static_meta = setup_classifier(out,data)
    static_meta["collection_s"] = collection
    static_meta["labels"] = {split:len(pair[1]) for split,pair in data.items()}
    static_meta["simulation_steps_for_all_classifier_splits"] = sum(static_meta["labels"].values())*(ALIGN_TICKS+INSERT_TICKS)
    save_json(out/"classifier_summary.json",static_meta)
    # Release cached classifier fit allocations before loading the frozen Qwen on the same GPU.
    torch.cuda.empty_cache()
    t = time.perf_counter()
    qwen = QwenVisualVideoScorer(MODEL_PATH,device=DEV,instruction=SPEC["instruction"],two_view=True)
    torch.cuda.synchronize()
    qwen_load_s = time.perf_counter()-t

    results = []
    for i, seed in enumerate(args.seeds):
        with make_task_env(TASK,render_size=RENDER) as env:
            demo_start = time.perf_counter()
            demos, anchors = generate_decoupled_task_demos(TASK,env,seed,terminate_on_success=False)
            demo_time = time.perf_counter()-demo_start
        seed_reports=[]
        for arm in (ARMS if i%2 == 0 else tuple(reversed(ARMS))):
            row = run_arm(seed,arm,args,out,demos,anchors,demo_time,static,static_meta,qwen,qwen_load_s)
            seed_reports.append({k:v for k,v in row.items() if k not in ("checks","training")})
        assert seed_reports[0]["initial_policy_sha256"] == seed_reports[1]["initial_policy_sha256"]
        assert seed_reports[0]["common_demo_steps"] == seed_reports[1]["common_demo_steps"] == 375
        results.extend(seed_reports)
        save_json(out/"summary.json",{"classifier":static_meta,"qwen_load_s":qwen_load_s,"runs":results})
    print("EXPERIMENT COMPLETE",flush=True)


if __name__ == "__main__":
    main()
