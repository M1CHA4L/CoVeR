"""Unified online training comparison and independent probe collection for CoVeR Bidirectional Auditing.

Supports controlled paired-fork runs across:
  - raw_vlm         : unverified raw TOPReward threshold (no prefix relabeling, 0 queries)
  - cover_orig      : original unidirectional OnlineAuditTrigger (blocked VLM positives only)
  - bidir_random    : periodic timing + random ranking over the shared online bidirectional pool
  - novelty_rank    : periodic timing + visual GP novelty ranking over the shared online pool
  - error_risk_rank : periodic timing + predicted label-error probability ranking (`p0`/`p1`)
  - error_risk_gated: on-demand risk-gated auditing (queries ONLY when `max(error_risk) >= tau`)

Paired arms start from one prefix. gated_confirmed changes only post-fork
replay writes. gated_autonomous_only restricts candidate eligibility for comparison.
The old *_with_interventions names remain aliases of the inclusive defaults.
cf_gain_gated reranks high-risk candidates by the predicted loss of progress.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from cover import bidirectional_audit as ba
from cover import online_head_verify as ohv
from cover import pixel_sac as px
from cover.bidirectional_audit import (
    BidirectionalAuditController,
    OnlineEpisodeRecord,
    RELABEL_MODES,
    STRATEGIES as BIDIR_STRATEGIES,
)
from cover.envs import TASK_SPECS, make_task_env
from cover.envs.tabletop_envs import expert_action
from cover.online_head_verify import DualSpeedCoVeR, OnlineAuditTrigger, vlm_prior_from_score
from cover.paths import MODEL_PATH
from cover.usb_rollouts import CAL_SEEDS, EVAL_SEEDS, TRAIN_SEEDS
from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core
from experiments.visual_audit import run_visual_cover_benchmark as bench
from experiments.visual_audit import validate_hil_visual as v

DEFAULT_ARMS = ("raw_vlm", "cover_orig", *(s for s in BIDIR_STRATEGIES if s != "cf_gain_gated"))
ARMS = (
    *DEFAULT_ARMS,
    "cf_gain_gated",
    "gated_confirmed",
    "gated_with_interventions",
    "gated_autonomous_only",
    "gated_confirmed_with_interventions",
    "gated_future_only",
    "gated_purge",
)
OUT_DEFAULT = Path("results/controlled_visual_audit")
CAL_DIR_DEFAULT = Path("results/calibration")
PROBE_SEED_BASE = 8401


def prefix_relabel_mode(arm: str) -> str:
    """Phase-1 prefix (ep 1..prefix) replay-relabeling policy applied at the fork."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    if arm in ("raw_vlm", "gated_future_only"):
        return "keep"
    if arm == "gated_purge":
        return "purge"
    return "relabel"


def arm_config(arm: str, relabel_mode: str) -> dict[str, Any]:
    """Effective online controller settings per arm."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    if arm in ("raw_vlm", "cover_orig"):
        return dict(strategy=arm, relabel_mode="none", include_intervened=arm == "cover_orig")
    if arm == "gated_future_only":
        eff_relabel = "future_only"
    elif arm.startswith("gated_confirmed") or arm == "gated_purge":
        eff_relabel = "confirmed_only"
    else:
        eff_relabel = relabel_mode
    return dict(
        strategy="error_risk_gated" if arm.startswith("gated_") else arm,
        relabel_mode=eff_relabel,
        include_intervened=arm != "gated_autonomous_only",
    )


def cutoff_spec(task: str, cal_dir: Path, source: str) -> tuple[float | None, str]:
    if source == "demo_anchors":
        return None, source
    if source != "task_calibration":
        raise ValueError(f"Unknown cutoff source: {source}")
    raw = (cal_dir / f"{task}.json").read_bytes()
    return bench.validate_calibration(json.loads(raw), task), hashlib.sha256(raw).hexdigest()


def anchor_cutoff(scores: Sequence[float]) -> float:
    """Lower decile of existing successful demonstrations, with no extra rollouts."""
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Need finite demo anchor scores")
    return float(np.quantile(np.asarray(scores, dtype=np.float64), 0.10))


def _source_id() -> str:
    files = [
        Path(ba.__file__),
        Path(ohv.__file__),
        Path(px.__file__), Path(bench.__file__), Path(v.__file__), Path(core.__file__),
        Path(px.__file__).with_name("usb_perception.py"), Path(px.__file__).with_name("rl_sac.py"),
        *sorted(Path(px.__file__).with_name("envs").glob("*.py")),
        Path(__file__),
    ]
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def make_probe_seeds(count: int) -> tuple[int, ...]:
    if count <= 0:
        raise ValueError("probe_starts must be positive")
    seeds = tuple(range(PROBE_SEED_BASE, PROBE_SEED_BASE + int(count)))
    reserved = set(TRAIN_SEEDS) | set(EVAL_SEEDS) | set(core.FINAL_SEEDS) | set(CAL_SEEDS)
    overlap = set(seeds) & reserved
    if overlap:
        raise ValueError(f"Probe seeds overlap reserved seeds: {sorted(overlap)}")
    return seeds


def build_protocol(
    *,
    task: str,
    seed: int,
    episodes: int,
    prefix: int,
    prefix_k: int,
    online_budget: int,
    window_size: int,
    audit_interval: int,
    min_gap: int,
    risk_threshold: float,
    relabel_mode: str,
    probe_seeds: Sequence[int],
    progress_eps: Sequence[int],
    arms: Sequence[str],
    demo_count: int,
    anchor_count: int,
    updates: int,
    eval_seeds: Sequence[int],
    final_seeds: Sequence[int],
    cutoff: float | None,
    calibration_sha256: str,
) -> dict[str, Any]:
    return {
        "source_sha256": _source_id(),
        "calibration_sha256": str(calibration_sha256),
        "cutoff": None if cutoff is None else float(cutoff),
        "cutoff_source": (calibration_sha256 if calibration_sha256 in ("override", "demo_anchors")
                          else "task_calibration"),
        "arm_settings": {a: arm_config(a, relabel_mode) for a in arms},
        "prefix_relabel_settings": {a: prefix_relabel_mode(a) for a in arms},
        "task": str(task),
        "seed": int(seed),
        "episodes": int(episodes),
        "prefix": int(prefix),
        "prefix_k": int(prefix_k),
        "online_budget": int(online_budget),
        "window_size": int(window_size),
        "audit_interval": int(audit_interval),
        "min_gap": int(min_gap),
        "risk_threshold": float(risk_threshold),
        "relabel_mode": str(relabel_mode),
        "probe_seeds": [int(s) for s in probe_seeds],
        "progress_eps": [int(e) for e in progress_eps],
        "arms": list(arms),
        "demo_count": int(demo_count),
        "anchor_count": int(anchor_count),
        "updates": int(updates),
        "eval_seeds": [int(s) for s in eval_seeds],
        "final_seeds": [int(s) for s in final_seeds],
        "tuning": asdict(v.TUNING),
    }


def load_or_validate_cache(
    dest: Path,
    probes_dir: Path,
    task: str,
    seed: int,
    expected_protocol: dict[str, Any],
    arms: Sequence[str],
    *,
    resume: bool,
) -> dict[str, Any] | None:
    """Strict protocol-validated cache loader; raises on mismatch instead of reusing stale runs."""
    if not resume or not dest.exists():
        return None
    cached = json.loads(dest.read_text(encoding="utf-8"))
    if cached.get("protocol") != expected_protocol:
        raise ValueError(
            f"Cached run protocol mismatch at {dest}. "
            "Use a new --out directory when changing parameters, arms, or code."
        )
    missing_probes = [
        str(probes_dir / f"{task}_seed{seed}_{arm}.npz")
        for arm in arms
        if not (probes_dir / f"{task}_seed{seed}_{arm}.npz").is_file()
    ]
    if missing_probes:
        raise ValueError(f"Incomplete probe cache for {dest}; missing: {missing_probes}")
    return cached


def _cls_counts(truths: Sequence[int], preds: Sequence[int]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for y, p in zip(truths, preds, strict=True):
        yi, pi = int(y), int(p)
        if yi == 1 and pi == 1:
            tp += 1
        elif yi == 0 and pi == 1:
            fp += 1
        elif yi == 1 and pi == 0:
            fn += 1
        else:
            tn += 1
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    acc = float((tp + tn) / (tp + fp + fn + tn)) if (tp + fp + fn + tn) > 0 else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": fpr,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "accuracy": acc,
    }


def _progress_checkpoints(episodes: int, prefix: int) -> tuple[int, ...]:
    if episodes == 100 and prefix <= 35:
        return (40, 50, 60, 70, 80, 90, 100)
    start = min(episodes, prefix + max(2, (episodes - prefix) // 3))
    step = max(1, (episodes - start) // 4) if episodes > start else 1
    pts = list(range(start, episodes, step))
    if not pts or pts[-1] != episodes:
        pts.append(episodes)
    if len(pts) < 2 and episodes > prefix + 1:
        pts.insert(0, prefix + 1)
    return tuple(sorted(set(pts)))


def _snapshot_ver_arrays(ver: DualSpeedCoVeR, key_prefix: str) -> dict[str, np.ndarray]:
    h = ver.head
    return {
        f"{key_prefix}_features": np.stack(h.features).astype(np.float32) if h.features else np.empty((0, 0), dtype=np.float32),
        f"{key_prefix}_labels": np.asarray(h.labels, dtype=np.int8),
        f"{key_prefix}_weights": np.asarray(h.weights, dtype=np.float32),
        f"{key_prefix}_priors": np.asarray(h.priors, dtype=np.float32),
        f"{key_prefix}_positives": np.asarray(h.vlm_positives, dtype=np.bool_),
        f"{key_prefix}_audited": np.asarray(h.is_audited, dtype=np.bool_),
        f"{key_prefix}_audit_probs": np.asarray(h.audit_probs, dtype=np.float32),
    }


def load_probe_verifier(npz_data, step: int | str) -> tuple[DualSpeedCoVeR, float]:
    """Reconstruct either the cold anchor-only verifier (`step='cold'`) or live checkpoint verifier."""
    radius = float(npz_data["radius"])
    cutoff = float(npz_data["cutoff"])
    seed = int(npz_data["seed"])
    ver = DualSpeedCoVeR.make_calibrated(radius, 0.10, seed=seed, hard_weight=2.0)

    if str(step) == "cold":
        a_feats = np.asarray(npz_data["anchor_features"], dtype=np.float32)
        a_scores = np.asarray(npz_data["anchor_scores"], dtype=np.float64)
        for fv, sc in zip(a_feats, a_scores, strict=True):
            pr = vlm_prior_from_score(float(sc), cutoff, scale=ver.prior_scale)
            ver.add_label(fv, 1, vlm_prior=pr, vlm_positive=(float(sc) > cutoff), is_anchor=True, audit_prob=1.0)
        return ver, cutoff

    kp = f"ver_{int(step)}"
    feats = np.asarray(npz_data[f"{kp}_features"], dtype=np.float32)
    labels = np.asarray(npz_data[f"{kp}_labels"], dtype=np.int64)
    weights = np.asarray(npz_data[f"{kp}_weights"], dtype=np.float64)
    priors = np.asarray(npz_data[f"{kp}_priors"], dtype=np.float64)
    positives = np.asarray(npz_data[f"{kp}_positives"], dtype=np.bool_)
    audited = np.asarray(npz_data[f"{kp}_audited"], dtype=np.bool_)
    audit_probs = np.asarray(npz_data[f"{kp}_audit_probs"], dtype=np.float64)

    for j in range(len(feats)):
        ver.add_label(
            feats[j],
            int(labels[j]),
            hard=bool(weights[j] > 1.0),
            vlm_prior=float(priors[j]),
            vlm_positive=bool(positives[j]),
            is_anchor=not bool(audited[j]),
            audit_prob=float(audit_probs[j]),
        )
    return ver, cutoff


def _save_probe_npz(
    path: Path,
    *,
    task: str,
    seed: int,
    arm: str,
    radius: float,
    cutoff: float,
    probe_seeds: Sequence[int],
    anchor_feats: np.ndarray,
    anchor_scores: Sequence[float],
    probes: Sequence[dict[str, Any]],
    ver_snapshots: dict[int, dict[str, np.ndarray]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "task": np.array(str(task)),
        "seed": np.array(int(seed), dtype=np.int64),
        "arm": np.array(str(arm)),
        "radius": np.array(float(radius), dtype=np.float64),
        "cutoff": np.array(float(cutoff), dtype=np.float64),
        "probe_seeds": np.asarray(probe_seeds, dtype=np.int64),
        "anchor_features": np.asarray(anchor_feats, dtype=np.float32),
        "anchor_scores": np.asarray(anchor_scores, dtype=np.float32),
        "steps": np.asarray([int(p["ep"]) for p in probes], dtype=np.int32),
        "features": np.stack([p["_features"] for p in probes]).astype(np.float16) if probes else np.empty((0, 0, 0), dtype=np.float16),
        "scores": np.stack([p["_scores"] for p in probes]).astype(np.float32) if probes else np.empty((0, 0), dtype=np.float32),
        "truths": np.stack([np.asarray(p["truths"], dtype=np.int8) for p in probes]) if probes else np.empty((0, 0), dtype=np.int8),
        "held3": np.stack([np.asarray(p["_held3"], dtype=np.int8) for p in probes]) if probes else np.empty((0, 0), dtype=np.int8),
    }
    for _, snap in sorted(ver_snapshots.items()):
        payload.update(snap)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


@torch.no_grad()
def _eval_and_score(
    task: str,
    env_w,
    agent,
    device: torch.device,
    seeds: Sequence[int],
    *,
    scorer_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    ver: DualSpeedCoVeR | None = None,
    cutoff: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Deterministic evaluation, optionally scoring rendered clips with verifier (read-only)."""
    h = int(TASK_SPECS[task]["horizon"])
    term = held3 = ever = 0
    truths: list[int] = []
    held3_list: list[int] = []
    ver_preds: list[int] = []
    raw_preds: list[int] = []
    reasons: list[str] = []
    feat_list: list[np.ndarray] = []
    score_list: list[float] = []

    for s in seeds:
        obs_seq, _, info = px.rollout_pixel_episode(
            task, env_w, int(s), agent, device, deterministic=True
        )
        t_val = int(info["terminal_success"])
        h3_val = int(info["held3"])
        term += t_val
        held3 += h3_val
        ever += int(info["ever_success"])
        truths.append(t_val)
        held3_list.append(h3_val)
        if scorer_fn is not None and ver is not None and cutoff is not None:
            clip = px.clip_from_pixel_obs(obs_seq, h)
            sc, feat = scorer_fn(clip)
            raw = int(float(sc) > float(cutoff))
            pred, pinfo = ver.predict_online(feat, float(sc), float(cutoff))
            raw_preds.append(raw)
            ver_preds.append(int(pred))
            reasons.append(str(pinfo["reason"]))
            feat_list.append(np.asarray(feat, dtype=np.float32))
            score_list.append(float(sc))

    n = len(seeds)
    eval_res = {"terminal": term, "held3": held3, "ever": ever, "n": n, "rate": float(term / n)}
    if scorer_fn is None or ver is None or cutoff is None:
        return eval_res, None

    probe = {
        "truths": truths,
        "ver_preds": ver_preds,
        "raw_preds": raw_preds,
        "reasons": reasons,
        "ver_metrics": _cls_counts(truths, ver_preds),
        "raw_metrics": _cls_counts(truths, raw_preds),
        "_features": np.stack(feat_list).astype(np.float32),
        "_scores": np.asarray(score_list, dtype=np.float32),
        "_held3": np.asarray(held3_list, dtype=np.int8),
    }
    return eval_res, probe


def _progress_faithfulness(probes: Sequence[dict[str, Any]], *, same_head: bool = False) -> dict[str, Any]:
    """Measure how faithfully reported policy progress G_psi tracks true progress G_*."""
    pairs = []
    for prev, curr in zip(probes[:-1], probes[1:], strict=True):
        t_prev = float(np.mean(prev["truths"]))
        t_curr = float(np.mean(curr["truths"]))
        v_prev = float(np.mean(curr["previous_rescored"] if same_head else prev["ver_preds"]))
        v_curr = float(np.mean(curr["ver_preds"]))
        r_prev = float(np.mean(prev["raw_preds"]))
        r_curr = float(np.mean(curr["raw_preds"]))

        true_gap = t_curr - t_prev
        ver_gap = v_curr - v_prev
        raw_gap = r_curr - r_prev
        pairs.append(
            {
                "from_ep": int(prev["ep"]),
                "to_ep": int(curr["ep"]),
                "true_gap": true_gap,
                "ver_gap": ver_gap,
                "raw_gap": raw_gap,
                "ver_ae": abs(ver_gap - true_gap),
                "raw_ae": abs(raw_gap - true_gap),
                "ver_false_progress": bool(ver_gap > 1e-9 and true_gap <= 1e-9),
                "ver_missed_progress": bool(ver_gap <= 1e-9 and true_gap > 1e-9),
                "raw_false_progress": bool(raw_gap > 1e-9 and true_gap <= 1e-9),
                "raw_missed_progress": bool(raw_gap <= 1e-9 and true_gap > 1e-9),
            }
        )
    if not pairs:
        return {
            "n_pairs": 0,
            "ver_mae_pp": None,
            "raw_mae_pp": None,
            "ver_false_progress": 0,
            "ver_missed_progress": 0,
            "raw_false_progress": 0,
            "raw_missed_progress": 0,
            "pairs": [],
        }
    return {
        "n_pairs": len(pairs),
        "ver_mae_pp": float(100.0 * np.mean([p["ver_ae"] for p in pairs])),
        "raw_mae_pp": float(100.0 * np.mean([p["raw_ae"] for p in pairs])),
        "ver_false_progress": sum(int(p["ver_false_progress"]) for p in pairs),
        "ver_missed_progress": sum(int(p["ver_missed_progress"]) for p in pairs),
        "raw_false_progress": sum(int(p["raw_false_progress"]) for p in pairs),
        "raw_missed_progress": sum(int(p["raw_missed_progress"]) for p in pairs),
        "pairs": pairs,
    }


class OnlineTrial:
    """Task-generic dual-camera RLPD trial matching validate_hil_visual.Trial exactly."""

    def __init__(
        self,
        task: str,
        seed: int,
        device: torch.device,
        env,
        ev,
        episodes: int,
        *,
        demo_count: int = 10,
        anchor_count: int = 5,
        updates: int | None = None,
        eval_seeds: Sequence[int] = EVAL_SEEDS,
        final_seeds: Sequence[int] = core.FINAL_SEEDS,
        probe_seeds: Sequence[int] | None = None,
    ) -> None:
        self.task = str(task)
        self.seed = int(seed)
        self.device = device
        self.devices = [device] if device.type == "cuda" else []
        self.h = int(TASK_SPECS[self.task]["horizon"])
        self.updates = int(TASK_SPECS[self.task]["updates"] if updates is None else updates)
        self.eval_seeds = tuple(int(s) for s in eval_seeds)
        self.final_seeds = tuple(int(s) for s in final_seeds)
        self.probe_seeds = tuple(int(s) for s in (make_probe_seeds(24) if probe_seeds is None else probe_seeds))
        self.starts = px.visual_schedule(self.seed + 7701, episodes, "legacy")

        demos, self.anchors, self.ids = px.collect_pixel_demos_and_anchors(
            self.task, env, self.seed, demo_count=demo_count, anchor_count=anchor_count
        )
        overlap = set(self.probe_seeds) & (set(self.ids) | set(self.starts) | set(self.eval_seeds) | set(self.final_seeds))
        if overlap:
            raise ValueError(f"Probe seeds overlap training/demo/eval seeds: {sorted(overlap)}")

        self.n_demo = demos.size
        self.agent = px.new_pixel_sac_learner(self.task, self.seed, device)
        self.initial = px.evaluate_pixel_policy(self.task, ev, self.agent, device, seeds=self.eval_seeds)
        self.buf = px.PixelReplayBuffer(demos.size + episodes, self.h, demos.proprio_dim, demos.action_dim)
        for ep in range(demos.size):
            frames = [
                {k: val[ep * (self.h + 1) + t] for k, val in demos.obs.items()}
                for t in range(self.h + 1)
            ]
            self.buf.append(frames, demos.actions[ep * self.h : (ep + 1) * self.h].numpy(), 1.0)
        self.rng = np.random.default_rng(self.seed + 50)
        self.interventions: list[list[int]] = []
        self.log: list[dict[str, Any]] = []
        self.curve: list[dict[str, Any]] = []
        self.held: dict[str, dict[str, Any]] = {}
        self.progress_probes: list[dict[str, Any]] = []
        self.ver_snapshots: dict[int, dict[str, np.ndarray]] = {}
        self.held_final_probe: dict[str, Any] | None = None

    def rollout(self, env) -> tuple[list[dict[str, torch.Tensor]], np.ndarray, int]:
        ep = len(self.log) + 1
        gen = np.random.default_rng(self.seed * 10000 + ep)

        def correct(t, info):
            if t >= 7:
                return expert_action(self.task, info, t, gen)
            return None

        obs, acts, info = px.rollout_pixel_episode(
            self.task,
            env,
            self.starts[ep - 1],
            self.agent,
            self.device,
            intervene=correct if v.assisted(ep) else None,
        )
        self.interventions.append(info.get("interventions", []))
        return obs, acts, int(info["terminal_success"])

    def append_rollout(self, rollout, label: float, **metrics) -> tuple[int, int]:
        ep = len(self.log) + 1
        obs, acts, truth = rollout
        buf_idx = self.buf.append(obs, acts, float(label))
        self.log.append(
            dict(
                ep=ep,
                buf_idx=buf_idx,
                start=int(self.starts[ep - 1]),
                interventions=len(self.interventions[-1]),
                truth=int(truth),
                reward=int(round(float(label))),
                **metrics,
            )
        )
        return ep, buf_idx

    def train_and_eval(
        self,
        ev,
        name: str,
        ep: int,
        *,
        progress_eps: Sequence[int] = (),
        scorer_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
        ver: DualSpeedCoVeR | None = None,
        cutoff: float | None = None,
    ) -> None:
        de, on = v.pools(self.buf, self.n_demo, self.interventions)
        batches = px.make_pixel_batches(de, on, self.rng, self.device, batch_size=64, demo_pct=50)
        px.train_pixel_updates(
            self.agent, batches, self.updates, critic_only=ep <= 2, tuning=v.TUNING
        )
        total_eps = len(self.starts)
        with torch.random.fork_rng(devices=self.devices):
            if ep % 5 == 0 or ep == total_eps:
                result, _ = _eval_and_score(self.task, ev, self.agent, self.device, self.eval_seeds)
                self.curve.append(dict(ep=ep, **result))
                print(
                    f"[{self.task} s={self.seed}] {name} ep={ep:3d} eval={result['terminal']}/{result['n']} "
                    f"train(assist/auto)="
                    f"{[sum(r['truth'] for r in self.log if bool(r['interventions']) == a) for a in (True, False)]}",
                    flush=True,
                )
            if ep in progress_eps and scorer_fn is not None and ver is not None and cutoff is not None:
                p_res, probe = _eval_and_score(
                    self.task,
                    ev,
                    self.agent,
                    self.device,
                    self.probe_seeds,
                    scorer_fn=scorer_fn,
                    ver=ver,
                    cutoff=cutoff,
                )
                assert probe is not None
                if self.progress_probes:
                    prev = self.progress_probes[-1]
                    probe["previous_rescored"] = [
                        int(ver.predict_online(f, float(sc), cutoff)[0])
                        for f, sc in zip(prev["_features"], prev["_scores"], strict=True)
                    ]
                self.progress_probes.append(dict(ep=ep, **probe))
                self.ver_snapshots[ep] = _snapshot_ver_arrays(ver, f"ver_{ep}")
                print(
                    f"[{self.task} s={self.seed}] {name} ep={ep:3d} probe({p_res['n']})={p_res['terminal']}/{p_res['n']} "
                    f"ver_pos={sum(probe['ver_preds'])}/{p_res['n']}",
                    flush=True,
                )
            if ep in (25, 50, total_eps):
                is_final = ep == total_eps
                result, hprobe = _eval_and_score(
                    self.task,
                    ev,
                    self.agent,
                    self.device,
                    self.final_seeds,
                    scorer_fn=scorer_fn if is_final else None,
                    ver=ver if is_final else None,
                    cutoff=cutoff if is_final else None,
                )
                self.held[str(ep)] = result
                if is_final and hprobe is not None:
                    self.held_final_probe = hprobe
                print(
                    f"[{self.task} s={self.seed}] {name} ep={ep:3d} held={result['terminal']}/{result['n']} "
                    f"(held3={result['held3']})",
                    flush=True,
                )

    def clone_for_fork(self) -> "OnlineTrial":
        return deepcopy(self, {id(self.buf): self.buf.clone()})


def _make_scorer_fn(scorer, task: str, devices: list[torch.device]) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    instruction = TASK_SPECS[task]["instruction"]

    def score_clip(clip: np.ndarray) -> tuple[float, np.ndarray]:
        with torch.random.fork_rng(devices=devices):
            value, feat = scorer.score_and_feature(
                clip, instruction=instruction, feature_mode="visual", two_view=True
            )
        return float(value), np.asarray(feat, dtype=np.float32)

    return score_clip


def run_seed(
    task: str,
    seed: int,
    device: torch.device,
    scorer,
    *,
    cal_dir: Path = CAL_DIR_DEFAULT,
    probes_dir: Path | None = None,
    episodes: int = 100,
    prefix: int = 12,
    prefix_k: int = 6,
    online_budget: int = 8,
    window_size: int = 10,
    audit_interval: int = 10,
    min_gap: int = 5,
    risk_threshold: float = 0.35,
    relabel_mode: str = "directional",
    probe_starts: int = 24,
    arms: Sequence[str] = DEFAULT_ARMS,
    cutoff_source: str = "task_calibration",
    demo_count: int = 10,
    anchor_count: int = 5,
    updates: int | None = None,
    eval_seeds: Sequence[int] = EVAL_SEEDS,
    final_seeds: Sequence[int] = core.FINAL_SEEDS,
    cutoff_override: float | None = None,
) -> dict[str, Any]:
    """Run shared prefix and exact paired forks for all selected arms on one (task, seed)."""
    if episodes <= prefix:
        raise ValueError("episodes must exceed prefix")
    if relabel_mode not in RELABEL_MODES:
        raise ValueError(f"Unsupported relabel_mode: {relabel_mode}")

    if not arms or len(set(arms)) != len(arms):
        raise ValueError("Supply distinct arms")
    if not 0 <= prefix_k <= prefix or prefix < 1 or anchor_count < 1:
        raise ValueError("Invalid prefix/audit/anchor count")
    if cutoff_override is not None:
        cutoff, cal_sha = float(cutoff_override), "override"
    else:
        cutoff, cal_sha = cutoff_spec(task, cal_dir, cutoff_source)

    t0 = time.perf_counter()
    progress_eps = _progress_checkpoints(episodes, prefix)
    probe_seeds = make_probe_seeds(probe_starts)
    eff_updates = int(TASK_SPECS[task]["updates"] if updates is None else updates)
    protocol = build_protocol(
        task=task,
        seed=seed,
        episodes=episodes,
        prefix=prefix,
        prefix_k=prefix_k,
        online_budget=online_budget,
        window_size=window_size,
        audit_interval=audit_interval,
        min_gap=min_gap,
        risk_threshold=risk_threshold,
        relabel_mode=relabel_mode,
        probe_seeds=probe_seeds,
        progress_eps=progress_eps,
        arms=arms,
        demo_count=demo_count,
        anchor_count=anchor_count,
        updates=eff_updates,
        eval_seeds=eval_seeds,
        final_seeds=final_seeds,
        cutoff=cutoff,
        calibration_sha256=cal_sha,
    )

    with make_task_env(task, render_size=px.IMAGE_SIZE) as env, make_task_env(task, render_size=px.IMAGE_SIZE) as ev:
        base = OnlineTrial(
            task,
            seed,
            device,
            env,
            ev,
            episodes,
            demo_count=demo_count,
            anchor_count=anchor_count,
            updates=eff_updates,
            eval_seeds=eval_seeds,
            final_seeds=final_seeds,
            probe_seeds=probe_seeds,
        )
        score_fn = _make_scorer_fn(scorer, task, base.devices)

        anchor_pairs = [score_fn(c) for c in base.anchors]
        anchor_scores = [s for s, _ in anchor_pairs]
        if cutoff is None:
            cutoff = anchor_cutoff(anchor_scores)
        anchor_feats = np.stack([f for _, f in anchor_pairs])
        dist_mat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
        np.fill_diagonal(dist_mat, np.inf)
        radius = float(max(1e-6, float(np.median(dist_mat.min(axis=1)) / 2.0)))

        # Cold anchor-only verifier (predicts raw_vlm, used for raw_vlm probe snapshots)
        cold_ver = DualSpeedCoVeR.make_calibrated(radius, 0.10, seed=seed, hard_weight=2.0)
        for fv, sc in zip(anchor_feats, anchor_scores, strict=True):
            pr = vlm_prior_from_score(float(sc), cutoff, scale=cold_ver.prior_scale)
            cold_ver.add_label(fv, 1, vlm_prior=pr, vlm_positive=(float(sc) > cutoff), is_anchor=True, audit_prob=1.0)

        # Shared Phase 1 prefix under raw VLM rewards
        prefix_history: list[dict[str, Any]] = []
        base_records: list[OnlineEpisodeRecord] = []
        base_truth_by_ep: dict[int, int] = {}

        for _ in range(prefix):
            rollout = base.rollout(env)
            sc, feat = score_fn(px.clip_from_pixel_obs(rollout[0], base.h))
            raw = int(sc > cutoff)
            truth = int(rollout[-1])
            ep, buf_idx = base.append_rollout(rollout, float(raw), score=sc, raw=raw)
            base_truth_by_ep[ep] = truth
            prefix_history.append(
                dict(ep=ep, ep_idx=buf_idx, score=sc, feat=feat, truth=truth, raw_rew=raw)
            )
            base_records.append(
                OnlineEpisodeRecord(
                    ep=ep,
                    buf_idx=buf_idx,
                    feat=feat,
                    score=sc,
                    raw=raw,
                    issued_initial=raw,
                    auto_initial=raw,
                    reason_initial="prefix_raw",
                    intervened=bool(len(base.interventions[-1]) > 0),
                )
            )
            base.train_and_eval(ev, "prefix", ep)

        # Unbiased prefix audit (no truth peeking)
        audit_rng = np.random.default_rng(seed + 909)
        positions = sorted(int(i) for i in audit_rng.choice(prefix, size=min(prefix_k, prefix), replace=False))
        confirmed_prefix = {prefix_history[i]["ep_idx"]: prefix_history[i]["truth"] for i in positions}
        base_ver = bench._fit_verifier(
            "cover_fixed", radius, seed, anchor_feats, anchor_scores, cutoff, prefix_history, positions
        )

        # Mark audited prefix records as human-confirmed
        audited_ep_set = {prefix_history[i]["ep"] for i in positions}
        for rec in base_records:
            if rec.ep in audited_ep_set:
                rec.confirmed = base_truth_by_ep[rec.ep]
                rec.queried_at_ep = prefix
                rec.trigger_mode = "prefix_audit"

        # Compute identical initial prefix relabeling (relabel mode, blinded to unaudited truth)
        blinded_prefix = [{k: val for k, val in row.items() if k != "truth"} for row in prefix_history]
        prefix_relabeled = bench._history_rewards("relabel", blinded_prefix, confirmed_prefix, base_ver, cutoff)
        prefix_after_metrics = _cls_counts([row["truth"] for row in prefix_history], prefix_relabeled)
        prefix_before_metrics = _cls_counts(
            [row["truth"] for row in prefix_history], [row["raw_rew"] for row in prefix_history]
        )

        # Exact paired forks from end of prefix
        arms_out: dict[str, Any] = {}
        for arm in arms:
            if arm not in ARMS:
                raise ValueError(f"Unknown arm: {arm}")
            with torch.random.fork_rng(devices=base.devices):
                trial = base.clone_for_fork()
                is_raw = arm == "raw_vlm"
                ver = deepcopy(cold_ver) if is_raw else deepcopy(base_ver)
                records = deepcopy(base_records)
                truth_by_ep = dict(base_truth_by_ep)

                p_mode = prefix_relabel_mode(arm)
                if p_mode == "keep":
                    arm_prefix_rewards = [int(row["raw_rew"]) for row in prefix_history]
                elif p_mode == "relabel":
                    arm_prefix_rewards = list(prefix_relabeled)
                    for row, rew in zip(prefix_history, arm_prefix_rewards, strict=True):
                        trial.buf.relabel_terminal(row["ep_idx"], float(rew))
                else:
                    arm_prefix_rewards = bench._history_rewards(
                        p_mode, blinded_prefix, confirmed_prefix, base_ver, cutoff
                    )
                    for row, rew in zip(prefix_history, arm_prefix_rewards, strict=True):
                        trial.buf.relabel_terminal(row["ep_idx"], float(rew))

                cfg = protocol["arm_settings"][arm]
                orig_trigger = (
                    OnlineAuditTrigger(max_queries=online_budget, min_gap=3) if arm == "cover_orig" else None
                )
                bidir_ctrl = (
                    BidirectionalAuditController(
                        **cfg,
                        max_queries=online_budget,
                        window_size=window_size,
                        audit_interval=audit_interval,
                        min_gap=min_gap,
                        risk_threshold=risk_threshold,
                        seed=seed + 4201,
                    )
                    if cfg["strategy"] in BIDIR_STRATEGIES
                    else None
                )

                query_events: list[dict[str, Any]] = []
                retro_totals = Counter()

                for j in range(1, episodes - prefix + 1):
                    rollout = trial.rollout(env)
                    sc, feat = score_fn(px.clip_from_pixel_obs(rollout[0], trial.h))
                    raw = int(sc > cutoff)
                    truth = int(rollout[-1])
                    is_intervened = bool(len(trial.interventions[-1]) > 0)

                    if is_raw:
                        ep, buf_idx = trial.append_rollout(
                            rollout,
                            float(raw),
                            score=sc,
                            raw=raw,
                            automatic=int(raw),
                            reason="raw_vlm",
                            queried=False,
                        )
                        truth_by_ep[ep] = truth
                    elif orig_trigger is not None:
                        auto, pinfo = ver.predict_online(feat, sc, cutoff)
                        reason = str(pinfo["reason"])
                        queried = orig_trigger.should_query(j, vlm_pos=bool(raw), issued=auto, reason=reason)
                        if queried:
                            orig_ev = orig_trigger.confirm(ver, j, feat, truth, sc, cutoff, reason=reason)
                            issued = truth
                        else:
                            issued = auto
                        ep, buf_idx = trial.append_rollout(
                            rollout,
                            float(issued),
                            score=sc,
                            raw=raw,
                            automatic=int(auto),
                            reason=reason,
                            queried=bool(queried),
                        )
                        truth_by_ep[ep] = truth
                        records.append(
                            OnlineEpisodeRecord(
                                ep=ep,
                                buf_idx=buf_idx,
                                feat=feat,
                                score=sc,
                                raw=raw,
                                issued_initial=int(issued),
                                auto_initial=int(auto),
                                reason_initial=reason,
                                confirmed=truth if queried else None,
                                queried_at_ep=ep if queried else None,
                                trigger_mode="unidir_blocked" if queried else None,
                                intervened=is_intervened,
                            )
                        )
                        if queried:
                            query_events.append(
                                {
                                    "at_ep": ep,
                                    "queried_ep": ep,
                                    "buf_idx": buf_idx,
                                    "intervened": is_intervened,
                                    "channel": "fn",
                                    "trigger_mode": "unidir_blocked",
                                    "label": truth,
                                    "raw": raw,
                                    "was_error_fixed": bool(truth == 1),
                                    "retro_revoked": 0,
                                    "retro_restored": 0,
                                    "retro_revoked_fp": 0,
                                    "retro_revoked_tp": 0,
                                    "retro_restored_tp": 0,
                                    "retro_restored_fp": 0,
                                    **orig_ev,
                                }
                            )
                    else:
                        assert bidir_ctrl is not None
                        auto, pinfo = ver.predict_online(feat, sc, cutoff)
                        reason = str(pinfo["reason"])
                        ep, buf_idx = trial.append_rollout(
                            rollout,
                            float(auto),
                            score=sc,
                            raw=raw,
                            automatic=int(auto),
                            reason=reason,
                            queried=False,
                        )
                        truth_by_ep[ep] = truth
                        records.append(
                            OnlineEpisodeRecord(
                                ep=ep,
                                buf_idx=buf_idx,
                                feat=feat,
                                score=sc,
                                raw=raw,
                                issued_initial=int(auto),
                                auto_initial=int(auto),
                                reason_initial=reason,
                                intervened=is_intervened,
                            )
                        )
                        bidir_ctrl.on_episode(ep, prefix)
                        sel = bidir_ctrl.select(ver, cutoff, records, current_ep=ep)
                        if sel is not None:
                            chosen_rec, trigger_mode, channel, diag = sel
                            # Ground truth is ONLY queried for the single chosen episode AFTER selection.
                            chosen_truth = truth_by_ep[chosen_rec.ep]
                            reward_before = int(trial.buf.rewards[trial.buf.terminal_index(chosen_rec.buf_idx)].item())
                            ev_rec = bidir_ctrl.confirm_and_relabel(
                                ep,
                                ver,
                                cutoff,
                                records,
                                chosen_rec,
                                trigger_mode,
                                channel,
                                diag,
                                chosen_truth,
                                trial.buf,
                                min_buf_idx=trial.n_demo,
                            )
                            reward_after = int(
                                round(float(trial.buf.rewards[trial.buf.terminal_index(chosen_rec.buf_idx)].item()))
                            )
                            ev_rec["changed_buffer_label"] = reward_before != reward_after
                            ev_rec["reward_before"] = reward_before
                            ev_rec["reward_after"] = reward_after
                            rev_fp = sum(1 for e in ev_rec["retro_revoked_eps"] if truth_by_ep[e] == 0)
                            rev_tp = sum(1 for e in ev_rec["retro_revoked_eps"] if truth_by_ep[e] == 1)
                            res_tp = sum(1 for e in ev_rec["retro_restored_eps"] if truth_by_ep[e] == 1)
                            res_fp = sum(1 for e in ev_rec["retro_restored_eps"] if truth_by_ep[e] == 0)
                            ev_rec.update(
                                retro_revoked_fp=rev_fp,
                                retro_revoked_tp=rev_tp,
                                retro_restored_tp=res_tp,
                                retro_restored_fp=res_fp,
                            )
                            retro_totals.update(
                                revoked_fp=rev_fp,
                                revoked_tp=rev_tp,
                                restored_tp=res_tp,
                                restored_fp=res_fp,
                            )
                            query_events.append(ev_rec)
                            trial.log[chosen_rec.ep - 1]["queried"] = True
                            trial.log[chosen_rec.ep - 1]["queried_at_ep"] = ep
                            trial.log[chosen_rec.ep - 1]["trigger_mode"] = trigger_mode
                            if chosen_rec.ep == ep and bidir_ctrl.relabel_mode != "future_only":
                                trial.log[-1]["reward"] = int(chosen_truth)

                    trial.train_and_eval(
                        ev,
                        arm,
                        ep,
                        progress_eps=progress_eps,
                        scorer_fn=score_fn,
                        ver=ver,
                        cutoff=cutoff,
                    )

                if probes_dir is not None:
                    _save_probe_npz(
                        probes_dir / f"{task}_seed{seed}_{arm}.npz",
                        task=task,
                        seed=seed,
                        arm=arm,
                        radius=radius,
                        cutoff=cutoff,
                        probe_seeds=trial.probe_seeds,
                        anchor_feats=anchor_feats,
                        anchor_scores=anchor_scores,
                        probes=trial.progress_probes,
                        ver_snapshots=trial.ver_snapshots,
                    )

                online_rows = trial.log[prefix:]
                auto_rows = [r for r in online_rows if r["interventions"] == 0]
                late_auto_rows = [r for r in trial.log if r["ep"] > 50 and r["interventions"] == 0]

                final_replay_rewards = [
                    int(round(float(trial.buf.rewards[trial.buf.terminal_index(r["buf_idx"])].item())))
                    for r in trial.log
                ]
                final_replay_truths = [int(r["truth"]) for r in trial.log]
                final_replay_online_rewards = final_replay_rewards[prefix:]
                final_replay_online_truths = final_replay_truths[prefix:]

                eval_last5 = [c["terminal"] for c in trial.curve[-5:]]
                eval_last5_n = sum(c["n"] for c in trial.curve[-5:])
                prog_summary = _progress_faithfulness(trial.progress_probes)
                fixed_head_progress = _progress_faithfulness(trial.progress_probes, same_head=True)
                for row, final_reward in zip(trial.log, final_replay_rewards, strict=True):
                    row["replay_final"] = final_reward
                n_prefix_q = 0 if is_raw else len(positions)
                n_online_q = 0 if is_raw else (orig_trigger.used if orig_trigger is not None else bidir_ctrl.used)

                trigger_counts = dict(Counter(e["trigger_mode"] for e in query_events))
                channel_counts = dict(Counter(e["channel"] for e in query_events))
                n_fixed = sum(int(e["was_error_fixed"]) for e in query_events)

                probe_all_truths = [y for p in trial.progress_probes for y in p["truths"]]
                probe_all_ver_preds = [y for p in trial.progress_probes for y in p["ver_preds"]]
                probe_all_raw_preds = [y for p in trial.progress_probes for y in p["raw_preds"]]
                probe_all_ver = _cls_counts(probe_all_truths, probe_all_ver_preds) if probe_all_truths else None
                probe_all_raw = _cls_counts(probe_all_truths, probe_all_raw_preds) if probe_all_truths else None
                if trial.progress_probes:
                    last_p = trial.progress_probes[-1]
                    probe_final = {"terminal": int(sum(last_p["truths"])), "n": len(last_p["truths"])}
                else:
                    probe_final = {"terminal": 0, "n": 0}

                arms_out[arm] = {
                    "settings": cfg,
                    "prefix_relabel_mode": p_mode,
                    "prefix_after_metrics": _cls_counts(
                        [row["truth"] for row in prefix_history], arm_prefix_rewards
                    ),
                    "same_head_progress": fixed_head_progress,
                    "prefix_queries": int(n_prefix_q),
                    "online_queries": int(n_online_q),
                    "total_queries": int(n_prefix_q + n_online_q),
                    "query_channels": channel_counts,
                    "query_triggers": trigger_counts,
                    "query_errors_fixed": int(n_fixed),
                    "query_events": query_events,
                    "retro_totals": {
                        "revoked_fp": int(retro_totals["revoked_fp"]),
                        "revoked_tp": int(retro_totals["revoked_tp"]),
                        "restored_tp": int(retro_totals["restored_tp"]),
                        "restored_fp": int(retro_totals["restored_fp"]),
                    },
                    "held": trial.held,
                    "held_final_ver": trial.held_final_probe["ver_metrics"] if trial.held_final_probe else None,
                    "held_final_raw": trial.held_final_probe["raw_metrics"] if trial.held_final_probe else None,
                    "held_final_reasons": (
                        dict(Counter(trial.held_final_probe["reasons"])) if trial.held_final_probe else {}
                    ),
                    "probe_all_ver_metrics": probe_all_ver,
                    "probe_all_raw_metrics": probe_all_raw,
                    "probe_final_success": probe_final,
                    "eval_last5": eval_last5,
                    "eval_last5_sum": int(sum(eval_last5)),
                    "eval_last5_n": int(eval_last5_n),
                    "autonomous_train_succ": int(sum(r["truth"] for r in late_auto_rows)),
                    "autonomous_train_n": len(late_auto_rows),
                    "online_auto_metrics": _cls_counts(
                        [r["truth"] for r in online_rows], [r["automatic"] for r in online_rows]
                    ),
                    "online_raw_metrics": _cls_counts(
                        [r["truth"] for r in online_rows], [r["raw"] for r in online_rows]
                    ),
                    "unassisted_auto_metrics": _cls_counts(
                        [r["truth"] for r in auto_rows], [r["automatic"] for r in auto_rows]
                    ),
                    "late_autonomous_auto_metrics": _cls_counts(
                        [r["truth"] for r in late_auto_rows], [r["automatic"] for r in late_auto_rows]
                    ),
                    "final_replay_all_metrics": _cls_counts(final_replay_truths, final_replay_rewards),
                    "final_replay_online_metrics": _cls_counts(
                        final_replay_online_truths, final_replay_online_rewards
                    ),
                    "progress_faithfulness": prog_summary,
                    "curve": trial.curve,
                    "log": trial.log,
                    "actor_steps": int(getattr(trial.agent, "pixel_actor_steps", 0)),
                    "q_conf_final": float(ver.conformal_threshold(alpha=0.05)),
                    "nov_thr_final": float(ver.effective_novelty_threshold()),
                }
                del trial

    return {
        "protocol": protocol,
        "task": task,
        "seed": int(seed),
        "episodes": int(episodes),
        "prefix": int(prefix),
        "prefix_k": int(prefix_k),
        "online_budget": int(online_budget),
        "window_size": int(window_size),
        "audit_interval": int(audit_interval),
        "min_gap": int(min_gap),
        "risk_threshold": float(risk_threshold),
        "relabel_mode": str(relabel_mode),
        "probe_starts": int(probe_starts),
        "probe_seeds": list(probe_seeds),
        "cutoff": float(cutoff),
        "radius": float(radius),
        "demo_ids": base.ids,
        "prefix_audit_episodes": [p + 1 for p in positions],
        "prefix_before_metrics": prefix_before_metrics,
        "prefix_after_metrics": prefix_after_metrics,
        "tuning": asdict(v.TUNING),
        "eval_seeds": list(eval_seeds),
        "final_seeds": list(final_seeds),
        "progress_eps": list(progress_eps),
        "wall_s": float(time.perf_counter() - t0),
        "arms": arms_out,
    }


def _pool_cls(items: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    valid = [x for x in items if x is not None]
    tp = sum(int(x["tp"]) for x in valid)
    fp = sum(int(x["fp"]) for x in valid)
    fn = sum(int(x["fn"]) for x in valid)
    tn = sum(int(x["tn"]) for x in valid)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "fpr": fpr, "recall": recall, "precision": precision, "f1": f1}


def summarize_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise ValueError("No runs to summarize")
    if len({r["seed"] for r in runs}) != len(runs):
        raise ValueError("Repeated training seed")
    if any(r["protocol"].get("seed") != r["seed"] for r in runs):
        raise ValueError("Mismatched training seed in protocol")
    protocols = [{k: v for k, v in r["protocol"].items() if k != "seed"} for r in runs]
    if any(x != protocols[0] for x in protocols[1:]):
        raise ValueError("Mixed source or training protocol")
    task = runs[0]["task"]
    episodes = str(runs[0]["episodes"])
    arm_names = list(runs[0]["arms"].keys())
    by_arm: dict[str, Any] = {}

    for arm in arm_names:
        rows = [r["arms"][arm] for r in runs]
        held_term = sum(int(x["held"][episodes]["terminal"]) for x in rows)
        held_held3 = sum(int(x["held"][episodes]["held3"]) for x in rows)
        held_n = sum(int(x["held"][episodes]["n"]) for x in rows)
        last5_sum = sum(int(x["eval_last5_sum"]) for x in rows)
        last5_n = sum(int(x["eval_last5_n"]) for x in rows)
        auto_succ = sum(int(x["autonomous_train_succ"]) for x in rows)
        auto_n = sum(int(x["autonomous_train_n"]) for x in rows)

        all_pairs = [p for x in rows for p in x["progress_faithfulness"]["pairs"]]
        ver_mae_pp = float(100.0 * np.mean([p["ver_ae"] for p in all_pairs])) if all_pairs else None
        raw_mae_pp = float(100.0 * np.mean([p["raw_ae"] for p in all_pairs])) if all_pairs else None
        ver_fp_prog = sum(int(p["ver_false_progress"]) for p in all_pairs)
        ver_fn_prog = sum(int(p["ver_missed_progress"]) for p in all_pairs)
        raw_fp_prog = sum(int(p["raw_false_progress"]) for p in all_pairs)
        raw_fn_prog = sum(int(p["raw_missed_progress"]) for p in all_pairs)

        trig_c = Counter()
        chan_c = Counter()
        for x in rows:
            trig_c.update(x["query_triggers"])
            chan_c.update(x["query_channels"])

        n_online_list = [int(x["online_queries"]) for x in rows]
        n_total_list = [int(x["total_queries"]) for x in rows]
        n_fixed_total = sum(int(x["query_errors_fixed"]) for x in rows)
        n_online_total = sum(n_online_list)

        probe_fin_term = sum(int(x.get("probe_final_success", {}).get("terminal", 0)) for x in rows)
        probe_fin_n = sum(int(x.get("probe_final_success", {}).get("n", 0)) for x in rows)

        matched = [p for x in rows for p in x["same_head_progress"]["pairs"]]
        by_arm[arm] = {
            "settings": rows[0]["settings"],
            "prefix_relabel_mode": rows[0].get("prefix_relabel_mode", "keep" if arm == "raw_vlm" else "relabel"),
            "same_head_progress": {
                "n_pairs": len(matched),
                "mae_pp": float(100 * np.mean([p["ver_ae"] for p in matched])) if matched else None,
                "false_progress": sum(p["ver_false_progress"] for p in matched),
                "claimed_progress": sum(p["ver_gap"] > 1e-9 for p in matched),
                "missed_progress": sum(p["ver_missed_progress"] for p in matched),
            },
            "n_seeds": len(rows),
            "online_queries_per_seed": n_online_list,
            "total_queries_per_seed": n_total_list,
            "online_queries_total": n_online_total,
            "query_errors_fixed_total": n_fixed_total,
            "query_hit_rate": float(n_fixed_total / n_online_total) if n_online_total > 0 else None,
            "query_channels": dict(chan_c),
            "query_triggers": dict(trig_c),
            "held_final_term": held_term,
            "held_final_held3": held_held3,
            "held_final_n": held_n,
            "held_final_rate": float(held_term / held_n) if held_n > 0 else None,
            "held_per_seed": [
                {"seed": int(r["seed"]), "terminal": int(r["arms"][arm]["held"][episodes]["terminal"]), "n": int(r["arms"][arm]["held"][episodes]["n"])}
                for r in runs
            ],
            "probe_final_term": probe_fin_term,
            "probe_final_n": probe_fin_n,
            "probe_final_rate": float(probe_fin_term / probe_fin_n) if probe_fin_n > 0 else None,
            "probe_final_per_seed": [
                {"seed": int(r["seed"]), "terminal": int(r["arms"][arm].get("probe_final_success", {}).get("terminal", 0)), "n": int(r["arms"][arm].get("probe_final_success", {}).get("n", 0))}
                for r in runs
            ],
            "eval_last5_sum": last5_sum,
            "eval_last5_n": last5_n,
            "eval_last5_rate": float(last5_sum / last5_n) if last5_n > 0 else None,
            "autonomous_train_succ": auto_succ,
            "autonomous_train_n": auto_n,
            "online_auto": _pool_cls([x["online_auto_metrics"] for x in rows]),
            "online_raw": _pool_cls([x["online_raw_metrics"] for x in rows]),
            "late_autonomous_auto": _pool_cls([x["late_autonomous_auto_metrics"] for x in rows]),
            "final_replay_all": _pool_cls([x["final_replay_all_metrics"] for x in rows]),
            "final_replay_online": _pool_cls([x["final_replay_online_metrics"] for x in rows]),
            "held_final_ver": _pool_cls([x["held_final_ver"] for x in rows]),
            "held_final_raw": _pool_cls([x["held_final_raw"] for x in rows]),
            "probe_all_ver": _pool_cls([x.get("probe_all_ver_metrics") for x in rows]),
            "probe_all_raw": _pool_cls([x.get("probe_all_raw_metrics") for x in rows]),
            "retro_totals": {
                k: sum(int(x["retro_totals"][k]) for x in rows)
                for k in ("revoked_fp", "revoked_tp", "restored_tp", "restored_fp")
            },
            "progress_faithfulness": {
                "n_pairs": len(all_pairs),
                "ver_mae_pp": ver_mae_pp,
                "raw_mae_pp": raw_mae_pp,
                "ver_false_progress": ver_fp_prog,
                "ver_missed_progress": ver_fn_prog,
                "raw_false_progress": raw_fp_prog,
                "raw_missed_progress": raw_fn_prog,
            },
        }

    return {
        "task": task,
        "seeds": [int(r["seed"]) for r in runs],
        "protocol_common": protocols[0],
        "episodes": int(runs[0]["episodes"]),
        "prefix": int(runs[0]["prefix"]),
        "prefix_k": int(runs[0]["prefix_k"]),
        "online_budget": int(runs[0]["online_budget"]),
        "window_size": int(runs[0]["window_size"]),
        "audit_interval": int(runs[0]["audit_interval"]),
        "min_gap": int(runs[0]["min_gap"]),
        "risk_threshold": float(runs[0]["risk_threshold"]),
        "relabel_mode": str(runs[0]["relabel_mode"]),
        "probe_starts": int(runs[0]["probe_starts"]),
        "by_arm": by_arm,
    }


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _fmt(val: float | None) -> str:
    return "—" if val is None else f"{val:.2f}"


def write_readme(out_dir: Path, summary: dict[str, Any]) -> None:
    task = summary["task"]
    seeds = summary["seeds"]
    by_arm = summary["by_arm"]
    lines = [
        f"# 统一双向主动核验与探针采集报告（`{task}`）",
        "",
        f"- **协议**：双相机 `128×128` RGB + 纯本体感知 RLPD SAC（无 BC 预热，二值 0/1 奖励，脚本仅在指定回合接管，最晚第49轮）；"
        f"种子 `{seeds}`，共 `{summary['episodes']}` 回合（共享前缀 `{summary['prefix']}` 轮 + 严格配对分叉）。",
        f"- **统一控制**：前缀无偏核验 `{summary['prefix_k']}` 次 + 在线核验上限 `{summary['online_budget']}` 次"
        f"（窗口 `{summary['window_size']}`，周期 `{summary['audit_interval']}`，冷却 `{summary['min_gap']}`，风险阈值 `{summary['risk_threshold']}`，"
        f"双向组默认重标模式 `{summary['relabel_mode']}`，独立探针起点 `{summary['probe_starts']}` 个）。",
        "",
        f"阈值来源为 `{summary['protocol_common']['cutoff_source']}`。各组在线设置如下。",
        *[f"- `{a}` · `prefix={row['prefix_relabel_mode']}` · `{row['settings']}`" for a, row in by_arm.items()],
        "",
        "## 1. 策略表现与预算对齐",
        "",
        "| 方法 | 在线核验次数（逐种子） | 总核验 | 核验纠错命中 | 最终留出(12/种子) | 最终探针(24/种子) | 末5次进度评估 | 后50轮自主训练成功 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, d in by_arm.items():
        q_str = "/".join(str(x) for x in d["online_queries_per_seed"])
        t_str = "/".join(str(x) for x in d["total_queries_per_seed"])
        hit = f"{d['query_errors_fixed_total']}/{d['online_queries_total']} ({_pct(d['query_hit_rate'])})"
        held = f"{d['held_final_term']}/{d['held_final_n']} ({_pct(d['held_final_rate'])})"
        pfin = f"{d['probe_final_term']}/{d['probe_final_n']} ({_pct(d['probe_final_rate'])})"
        last5 = f"{d['eval_last5_sum']}/{d['eval_last5_n']} ({_pct(d['eval_last5_rate'])})"
        auto = f"{d['autonomous_train_succ']}/{d['autonomous_train_n']}"
        lines.append(f"| `{arm}` | {q_str} | {t_str} | {hit} | {held} | {pfin} | {last5} | {auto} |")

    lines.extend(
        [
            "",
            "### 逐种子最终留出(12) / 最终探针(24) 成功数",
            "",
            "| 方法 | " + " | ".join(f"种子 {s}" for s in seeds) + " | 合计 |",
            "|---|" + "---:|" * (len(seeds) + 1),
        ]
    )
    for arm, d in by_arm.items():
        per = " | ".join(
            f"{h['terminal']}/{h['n']} · {p['terminal']}/{p['n']}"
            for h, p in zip(d["held_per_seed"], d["probe_final_per_seed"], strict=True)
        )
        lines.append(
            f"| `{arm}` | {per} | {d['held_final_term']}/{d['held_final_n']} · {d['probe_final_term']}/{d['probe_final_n']} |"
        )

    lines.extend(
        [
            "",
            "## 2. 奖励器准确性、自主召回与回放池质量",
            "",
            "| 方法 | 在线自动 FPR / Recall | 全探针自主 Recall / FPR (TP/Pos) | 同探针 Raw VLM Recall / FPR | 终态回放池 FP / FN | 回溯撤销(FP/TP) | 回溯恢复(TP/FP) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, d in by_arm.items():
        oa = d["online_auto"]
        pv = d["probe_all_ver"]
        pr = d["probe_all_raw"]
        fr = d["final_replay_all"]
        rt = d["retro_totals"]
        pv_pos = pv["tp"] + pv["fn"]
        lines.append(
            f"| `{arm}` | {_pct(oa['fpr'])} / {_pct(oa['recall'])} | "
            f"{_pct(pv['recall'])} / {_pct(pv['fpr'])} ({pv['tp']}/{pv_pos}) | "
            f"{_pct(pr['recall'])} / {_pct(pr['fpr'])} | "
            f"{fr['fp']} / {fr['fn']} | "
            f"{rt['revoked_fp']} / {rt['revoked_tp']} | "
            f"{rt['restored_tp']} / {rt['restored_fp']} |"
        )

    lines.extend(
        [
            "",
            "## 3. 策略进步真实性评测（独立探针相邻检查点）",
            "",
            "| 方法 | 收益差 MAE (pp) | 同轨迹原始 VLM MAE (pp) | 虚假进步次数 | 漏报进步次数 | 通道分布 (`fp` / `fn`) | 触发原因明细 |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for arm, d in by_arm.items():
        pf = d["progress_faithfulness"]
        ch = f"fp={d['query_channels'].get('fp', 0)}, fn={d['query_channels'].get('fn', 0)}"
        tr = ", ".join(f"{k}:{val}" for k, val in sorted(d["query_triggers"].items())) if d["query_triggers"] else "—"
        lines.append(
            f"| `{arm}` | {_fmt(pf['ver_mae_pp'])} | {_fmt(pf['raw_mae_pp'])} | "
            f"{pf['ver_false_progress']}/{pf['n_pairs']} | {pf['ver_missed_progress']}/{pf['n_pairs']} | "
            f"{ch} | {tr} |"
        )

    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="pick_cube", choices=sorted(TASK_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[251, 257, 263, 269, 271])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--prefix", type=int, default=12)
    parser.add_argument("--prefix-k", type=int, default=6)
    parser.add_argument("--online-budget", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--audit-interval", type=int, default=10)
    parser.add_argument("--min-gap", type=int, default=5)
    parser.add_argument("--risk-threshold", type=float, default=0.35)
    parser.add_argument("--relabel-mode", default="directional", choices=list(RELABEL_MODES))
    parser.add_argument("--probe-starts", type=int, default=24)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=list(ARMS))
    parser.add_argument("--cutoff-source", choices=("task_calibration", "demo_anchors"), default="task_calibration")
    parser.add_argument("--no-readme", action="store_true")
    parser.add_argument("--cal-dir", type=Path, default=CAL_DIR_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    probes_dir = args.out / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested --device {args.device}, but torch.cuda.is_available() is False "
            "(check `nvidia-smi` for NVIDIA driver/kernel mismatch, or pass `--device cpu` explicitly)."
        )
    device = torch.device(args.device)

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Repeated seed")
    cutoff, cal_sha = cutoff_spec(args.task, args.cal_dir, args.cutoff_source)
    probe_seeds = make_probe_seeds(args.probe_starts)
    progress_eps = _progress_checkpoints(args.episodes, args.prefix)
    eff_updates = int(TASK_SPECS[args.task]["updates"])

    scorer = None
    all_runs: list[dict[str, Any]] = []

    for seed in args.seeds:
        dest = args.out / f"{args.task}_seed{seed}.json"
        expected_protocol = build_protocol(
            task=args.task,
            seed=seed,
            episodes=args.episodes,
            prefix=args.prefix,
            prefix_k=args.prefix_k,
            online_budget=args.online_budget,
            window_size=args.window_size,
            audit_interval=args.audit_interval,
            min_gap=args.min_gap,
            risk_threshold=args.risk_threshold,
            relabel_mode=args.relabel_mode,
            probe_seeds=probe_seeds,
            progress_eps=progress_eps,
            arms=args.arms,
            demo_count=10,
            anchor_count=5,
            updates=eff_updates,
            eval_seeds=EVAL_SEEDS,
            final_seeds=core.FINAL_SEEDS,
            cutoff=cutoff,
            calibration_sha256=cal_sha,
        )
        cached = load_or_validate_cache(
            dest, probes_dir, args.task, seed, expected_protocol, args.arms, resume=args.resume
        )
        if cached is not None:
            print(f"[resume] Verified & loaded {dest}", flush=True)
            all_runs.append(cached)
            continue
        if scorer is None:
            from cover.usb_perception import USBScorer

            scorer = USBScorer(MODEL_PATH, device)
        run_doc = run_seed(
            args.task,
            seed,
            device,
            scorer,
            cal_dir=args.cal_dir,
            cutoff_source=args.cutoff_source,
            probes_dir=probes_dir,
            episodes=args.episodes,
            prefix=args.prefix,
            prefix_k=args.prefix_k,
            online_budget=args.online_budget,
            window_size=args.window_size,
            audit_interval=args.audit_interval,
            min_gap=args.min_gap,
            risk_threshold=args.risk_threshold,
            relabel_mode=args.relabel_mode,
            probe_starts=args.probe_starts,
            arms=args.arms,
        )
        core._write_json_atomic(dest, run_doc)
        all_runs.append(run_doc)

    summary = summarize_runs(all_runs)
    core._write_json_atomic(args.out / "summary.json", summary)
    if not args.no_readme:
        write_readme(args.out, summary)
    print(f"Saved summary to {args.out}", flush=True)


if __name__ == "__main__":
    main()
