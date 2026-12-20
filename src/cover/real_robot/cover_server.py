"""HTTP verification, conformal auditing, and operator-log server for UR7e CoVeR."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable
import urllib.parse

import numpy as np

from cover.log_audit import normalize_outcome
from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from cover.paths import MODEL_PATH as DEFAULT_MODEL_PATH, RESULTS_DIR
from cover.real_robot.protocol import DEFAULT_CUBE_LIFT_INSTRUCTION, decode_video_b64

def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MockVideoScorer:
    """Deterministic lightweight scorer for offline testing and CPU/no-VLM bring-up."""

    def __init__(self, feature_dim: int = 64) -> None:
        self.feature_dim = int(feature_dim)

    def __call__(self, video: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(video, dtype=np.float32) / 255.0
        last_mean = float(arr[-1].mean())
        motion = float(np.abs(arr[-1] - arr[0]).mean()) if len(arr) > 1 else 0.0
        score = -1.5 + 2.0 * min(1.0, last_mean + 0.5 * motion)

        flat = arr[-1].mean(axis=(0, 1)) if arr[-1].ndim == 3 else np.array([last_mean, last_mean, last_mean])
        h = max(1, arr.shape[1] // 4)
        w = max(1, arr.shape[2] // 4)
        pooled = arr[-1, ::h, ::w].mean(axis=-1).reshape(-1)
        raw = np.concatenate([flat, np.array([last_mean, motion], dtype=np.float32), pooled], axis=0)
        feat = np.zeros(self.feature_dim, dtype=np.float32)
        n_copy = min(self.feature_dim, raw.size)
        feat[:n_copy] = raw[:n_copy]
        norm = float(np.linalg.norm(feat))
        if norm > 0.0:
            feat = feat / norm
        else:
            feat[0] = 1.0
        return float(score), feat


class QwenVisualVideoScorer:
    """Lazy wrapper around Qwen3-VL-2B USBScorer using pure visual features (no DINOv2)."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda:0",
        instruction: str = DEFAULT_CUBE_LIFT_INSTRUCTION,
        two_view: bool = True,
    ) -> None:
        from cover.usb_perception import USBScorer

        self.scorer = USBScorer(model_path, device)
        self.instruction = str(instruction)
        self.two_view = bool(two_view)

    def __call__(self, video: np.ndarray) -> tuple[float, np.ndarray]:
        val, feat = self.scorer.score_and_feature(
            video,
            instruction=self.instruction,
            feature_mode="visual",
            two_view=self.two_view,
        )
        return float(val), np.asarray(feat, dtype=np.float32)


class CoVeRRealRobotEngine:
    """Thread-safe stateful verifier, JSONL logger, and retroactive relabeling queue."""

    def __init__(
        self,
        scorer: Callable[[np.ndarray], tuple[float, np.ndarray]],
        *,
        log_dir: str | Path,
        vlm_threshold: float = -0.30,
        radius: float = 0.05,
        audit_probability: float = 0.10,
        alpha: float = 0.05,
        gate_min_audited: int = 6,
        gate_use_ipw: bool = False,
        conformal_mode: str = "insample",
        seed: int = 0,
        auto_confirm_early_reset: bool = True,
        state_path: str | Path | None = None,
    ) -> None:
        self.scorer = scorer
        self._seed = int(seed)
        self._confirmation_rows = {}
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_log_path = self.log_dir / "episodes.jsonl"
        self.events_log_path = self.log_dir / "events.jsonl"

        self.vlm_threshold = float(vlm_threshold)
        self.alpha = float(alpha)
        self.auto_confirm_early_reset = bool(auto_confirm_early_reset)

        self.ver = DualSpeedCoVeR(
            radius=float(radius),
            audit_probability=float(audit_probability),
            gray_width=0.50,
            gray_probability=1.0,
            pos_margin=0.30,
            neg_margin=0.30,
            lcb_beta=1.5,
            novelty_threshold=0.12,
            hard_weight=2.0,
            seed=int(seed),
            do_no_harm_gate=True,
            gate_use_ipw=gate_use_ipw,
            gate_allows_restore=True,
            conformal_mode=str(conformal_mode),
            gate_min_audited=int(gate_min_audited),
            gate_propensity_floor=0.10,
        )

        self._lock = threading.RLock()
        self._episodes: dict[str, dict[str, Any]] = {}
        self._anchors: list[dict[str, Any]] = []
        self.relabel_version = 0
        self._relabel_history: list[tuple[int, dict[str, float], dict[str, int]]] = []
        self._state_path = Path(state_path) if state_path is not None else None
        if self._state_path is not None:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._restore_state()

    def _save_state(self, kind: str, record: dict[str, Any]) -> None:
        if self._state_path is None:
            return
        payload = json.dumps(record, default=lambda arr: arr.tolist())
        with closing(sqlite3.connect(self._state_path)) as conn, conn:
            conn.execute("INSERT INTO operations (kind, payload) VALUES (?, ?)", (kind, payload))

    def _restore_state(self) -> None:
        with closing(sqlite3.connect(self._state_path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS operations "
                "(seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL)"
            )
            for kind, payload in conn.execute("SELECT kind, payload FROM operations ORDER BY seq"):
                rec = json.loads(payload)
                if kind in ("anchor", "episode"):
                    rec["feature"] = np.asarray(rec["feature"], dtype=np.float32)
                if kind == "anchor":
                    self._remember_anchor(rec["anchor"], rec["feature"])
                elif kind == "episode":
                    self._remember_episode(rec)
                elif kind == "confirm":
                    self._remember_confirmation(self._episodes[rec["episode_id"]], rec["label"])
                    if not self._episodes[rec["episode_id"]]["shadow_mode"]:
                        self._commit_relabel(rec["updates"], {rec["episode_id"]: rec["label"]})
                else:
                    raise ValueError(f"Unknown CoVeR state operation: {kind!r}")

    def _remember_anchor(self, info: dict[str, Any], feature: np.ndarray) -> None:
        self.ver.add_label(
            feature,
            info["label"],
            hard=(info["label"] == 0),
            vlm_prior=vlm_prior_from_score(info["vlm_score"], self.vlm_threshold, scale=self.ver.prior_scale),
            vlm_positive=info["vlm_positive"],
            is_anchor=True,
            audit_prob=1.0,
        )
        self._anchors.append(info)

    def _remember_episode(self, rec: dict[str, Any]) -> None:
        rec["terminal_index"] = len(self._episodes)
        self._episodes[rec["episode_id"]] = rec
        if not rec["shadow_mode"]:
            self.ver.remember(
                rec["terminal_index"],
                rec["feature"],
                rec["vlm_positive"],
                None,
                vlm_prior=rec["vlm_prior"],
                audit_prob=rec["audit_prob"],
            )

    def _remember_confirmation(self, rec: dict[str, Any], label: int) -> None:
        if rec["confirmed_label"] == label:
            return
        if not rec["shadow_mode"]:
            key = rec["episode_id"]
            terminal = self.ver.terminals[rec["terminal_index"]]
            hard = rec["vlm_positive"] != bool(label)
            if key not in self._confirmation_rows:
                self._confirmation_rows[key] = len(self.ver.head.labels)
                self.ver.add_label(
                    terminal.feature, label, hard=hard, vlm_prior=terminal.vlm_prior,
                    vlm_positive=terminal.vlm_positive, audit_prob=rec["audit_prob"],
                )
                terminal.confirmed_label = label
            else:
                # Preserve the original bootstrap draw and the order of all other samples.
                row = self._confirmation_rows[key]
                head = self.ver.head
                head.labels[row] = label
                head.weights[row] = self.ver.hard_weight if hard else 1.0
                head._fit()
                change = label - terminal.confirmed_label
                self.ver.n_pos += change
                self.ver.n_neg -= change
                if rec["vlm_positive"]:
                    self.ver.hard_negatives -= change
                else:
                    self.ver.hard_positives += change
                terminal.confirmed_label = label
        rec["confirmed_label"] = label

    def _commit_relabel(self, delta, confirmations):
        for key, new_reward in delta.items():
            self._episodes[key]["issued_reward"] = new_reward
        self.relabel_version += 1
        self._relabel_history.append((self.relabel_version, delta, confirmations))

    @staticmethod
    def _response(rec):
        keys = ("episode_id", "episode_index", "ended_at", "vlm_score", "vlm_reward",
                "verifier_reward", "issued_reward", "audit_prob", "suggest_audit",
                "reason", "gate_active", "gate_ess", "confirmed_label")
        return {"ok": True, **{k: rec[k] for k in keys}}

    def resolve_scores(self, episode_ids):
        """Resolve a lost response even when the original score was zero."""
        with self._lock:
            return {key: self._episodes[key]["issued_reward"] for key in episode_ids
                    if key in self._episodes and not self._episodes[key]["shadow_mode"]}

    def _append_jsonl(self, path: Path, row: dict[str, Any]) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()

    def add_anchor(
        self,
        video: np.ndarray,
        label: int,
        *,
        episode_id: str | None = None,
        source: str = "demo",
    ) -> dict[str, Any]:
        lbl = int(label)
        if lbl not in (0, 1):
            raise ValueError(f"Anchor label must be 0 or 1, got {label!r}")
        score, feat = self.scorer(video)
        with self._lock:
            vlm_pos = bool(score > self.vlm_threshold)
            anchor_info = {
                "episode_id": episode_id,
                "label": lbl,
                "source": str(source),
                "vlm_score": float(score),
                "vlm_positive": vlm_pos,
            }
            self._save_state("anchor", {"anchor": anchor_info, "feature": np.asarray(feat)})
            self._remember_anchor(anchor_info, feat)
            return {
                "ok": True,
                **anchor_info,
                "n_pos": int(self.ver.n_pos),
                "n_neg": int(self.ver.n_neg),
            }

    def score_episode(
        self,
        episode_id: str,
        episode_index: int,
        video: np.ndarray,
        *,
        had_intervention: bool = False,
        early_reset: bool = False,
        episode_length: int = 0,
        lift_dz_m: float | None = None,
        gripper_opening: float | None = None,
        shadow_mode: bool = False,
        base_reward: float | None = None,
    ) -> dict[str, Any]:
        ep_id = str(episode_id).strip()
        if not ep_id:
            raise ValueError("episode_id must be non-empty")
        ep_idx = int(episode_index)
        ended_at = _utc_iso_now()

        digest = hashlib.sha256(np.ascontiguousarray(video).tobytes())
        digest.update(repr((video.shape, str(video.dtype), ep_idx, bool(shadow_mode), episode_length,
                            bool(had_intervention), bool(early_reset), base_reward)).encode())
        request_hash = digest.hexdigest()
        with self._lock:
            if ep_id in self._episodes:
                existing = self._episodes[ep_id]
                if existing.get("request_hash") != request_hash:
                    raise ValueError(f"Conflicting episode_id: {ep_id!r}")
                return self._response(existing)
            vlm_score, feat = self.scorer(video)
            if not np.isfinite(vlm_score) or not np.isfinite(feat).all():
                raise ValueError("Non-finite score or feature")

            vlm_pos = bool(vlm_score > self.vlm_threshold)
            prior = vlm_prior_from_score(vlm_score, self.vlm_threshold, scale=self.ver.prior_scale)
            _prov_rew, raw_audit_prob, propose_reason = self.ver.propose(
                feat, vlm_score, self.vlm_threshold
            )
            verified_rew, _td_w, verify_reason = self.ver.predict_verified(
                feat,
                vlm_score,
                self.vlm_threshold,
                vlm_prior=prior,
                vlm_positive=vlm_pos,
                alpha=self.alpha,
            )
            audit_prob = min(1.0, max(float(raw_audit_prob), self.ver.gate_propensity_floor))
            # This is the probability of a suggestion, not the probability of a human response.
            draw = np.random.default_rng([self._seed, len(self._episodes)]).random()
            suggest_audit = bool(draw < audit_prob)
            gate_active, gate_info = self.ver.is_override_active()
            issued_reward = float(base_reward if shadow_mode and base_reward is not None else verified_rew)
            reason = f"{propose_reason}|{verify_reason}"

            rec: dict[str, Any] = {
                "episode_id": ep_id,
                "episode_index": ep_idx,
                "request_hash": request_hash,
                "audit_draw": float(draw),
                # A uniform, score-independent subset of all suggestions. Shares one
                # draw with the targeted rule so the total probability stays exact.
                "random_audit": bool(draw < self.ver.gate_propensity_floor),
                "random_audit_prob": self.ver.gate_propensity_floor,
                "ended_at": ended_at,
                "feature": np.asarray(feat, dtype=np.float32),
                "vlm_score": float(vlm_score),
                "vlm_prior": float(prior),
                "vlm_positive": vlm_pos,
                "vlm_reward": int(vlm_pos),
                "verifier_reward": int(verified_rew),
                "issued_reward": issued_reward,
                "audit_prob": float(audit_prob),
                "suggest_audit": suggest_audit,
                "reason": reason,
                "gate_active": bool(gate_active),
                "gate_ess": float(gate_info.get("ess", 0.0)),
                "had_intervention": bool(had_intervention),
                "early_reset": bool(early_reset),
                "episode_length": int(episode_length),
                "lift_dz_m": float(lift_dz_m) if lift_dz_m is not None else None,
                "gripper_opening": float(gripper_opening) if gripper_opening is not None else None,
                "shadow_mode": bool(shadow_mode),
                "base_reward": float(base_reward) if base_reward is not None else None,
                "confirmed_label": None,
            }
            self._save_state("episode", rec)
            self._remember_episode(rec)

            ep_row = {k: v for k, v in rec.items() if k not in ("feature", "vlm_prior", "terminal_index")}
            ep_row["ground_truth"] = None
            self._append_jsonl(self.episodes_log_path, ep_row)

            if early_reset and self.auto_confirm_early_reset:
                self.confirm_episode(
                    ep_id,
                    "failure",
                    event_type="early_reset_hotkey",
                    observed_episode_index=ep_idx,
                    observed_at=ended_at,
                )

            return self._response(rec)

    def confirm_episode(
        self,
        episode_id: str,
        outcome: str,
        *,
        event_type: str = "operator_confirm",
        observed_episode_index: int | None = None,
        observed_at: str | None = None,
    ) -> dict[str, Any]:
        ep_id = str(episode_id).strip()
        norm_outcome = normalize_outcome(outcome, allow_unrecognized=False)
        with self._lock:
            if ep_id not in self._episodes:
                raise KeyError(f"Unknown episode_id: {ep_id!r}")
            rec = self._episodes[ep_id]
            latest = next(reversed(self._episodes.values()))["episode_index"]
            obs_idx = int(latest if observed_episode_index is None else observed_episode_index)
            obs_at = str(_utc_iso_now() if observed_at is None else observed_at)
            ev_row = {
                "episode_id": ep_id,
                "outcome": norm_outcome,
                "event_type": str(event_type or "operator_confirm"),
                "observed_episode_index": obs_idx,
                "observed_at": obs_at,
                "delay_episodes": obs_idx - rec["episode_index"],
                "suggest_audit": rec["suggest_audit"],
                "random_audit": rec.get("random_audit"),
                "replaces_label": rec["confirmed_label"],
            }
            self._append_jsonl(self.events_log_path, ev_row)

            if norm_outcome == "ambiguous":
                return {
                    "ok": True,
                    "episode_id": ep_id,
                    "outcome": norm_outcome,
                    "relabel_version": int(self.relabel_version),
                    "n_updated": 0,
                    "updates": {},
                }

            label = 1 if norm_outcome == "success" else 0
            if rec["confirmed_label"] == label:
                return {"ok": True, "episode_id": ep_id, "outcome": norm_outcome,
                        "relabel_version": self.relabel_version, "n_updated": 0, "updates": {}}
            if rec["shadow_mode"]:
                self._save_state("confirm", {"episode_id": ep_id, "label": label, "updates": {}})
                self._remember_confirmation(rec, label)
                return {
                    "ok": True, "episode_id": ep_id, "outcome": norm_outcome,
                    "relabel_version": self.relabel_version, "n_updated": 0, "updates": {},
                }

            self._remember_confirmation(rec, label)

            q_conf = self.ver.conformal_threshold(alpha=self.alpha)
            delta: dict[str, float] = {}

            for other_id, other in self._episodes.items():
                if other["shadow_mode"]:
                    continue
                old_r = float(other["issued_reward"])
                if other["confirmed_label"] is not None:
                    new_r = float(other["confirmed_label"])
                else:
                    pred_r, _, _ = self.ver.predict_verified(
                        other["feature"],
                        other["vlm_score"],
                        self.vlm_threshold,
                        vlm_prior=other["vlm_prior"],
                        vlm_positive=other["vlm_positive"],
                        q_conf=q_conf,
                        alpha=self.alpha,
                        allow_restore=False,
                    )
                    new_r = min(old_r, float(pred_r))
                if abs(new_r - old_r) > 1e-7:
                    delta[other_id] = new_r

            self._save_state("confirm", {"episode_id": ep_id, "label": label, "updates": delta})
            self._commit_relabel(delta, {ep_id: label})

            return {
                "ok": True,
                "episode_id": ep_id,
                "outcome": norm_outcome,
                "relabel_version": int(self.relabel_version),
                "n_updated": len(delta),
                "updates": delta,
            }

    def get_relabel_updates(self, since_version: int = 0) -> dict[str, Any]:
        with self._lock:
            merged: dict[str, float] = {}
            since = int(since_version)
            confirmations = {}
            for ver_no, delta, labels in self._relabel_history:
                if ver_no > since:
                    merged.update(delta)
                    confirmations.update(labels)
            return {
                "relabel_version": int(self.relabel_version),
                "updates": merged,
                "confirmations": confirmations,
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            gate_active, gate_info = self.ver.is_override_active()
            recent = []
            for rec in list(self._episodes.values())[-25:]:
                recent.append(
                    {
                        "episode_id": rec["episode_id"],
                        "episode_index": rec["episode_index"],
                        "vlm_score": rec["vlm_score"],
                        "vlm_reward": rec["vlm_reward"],
                        "issued_reward": rec["issued_reward"],
                        "audit_prob": rec["audit_prob"],
                        "suggest_audit": rec["suggest_audit"],
                        "confirmed_label": rec["confirmed_label"],
                        "had_intervention": rec["had_intervention"],
                        "early_reset": rec["early_reset"],
                        "reason": rec["reason"],
                    }
                )
            n_confirmed = sum(1 for r in self._episodes.values() if r["confirmed_label"] is not None)
            return {
                "ok": True,
                "n_episodes": len(self._episodes),
                "n_confirmed": n_confirmed,
                "n_anchors": len(self._anchors),
                "relabel_version": int(self.relabel_version),
                "n_pos": int(self.ver.n_pos),
                "n_neg": int(self.ver.n_neg),
                "q_conf": float(self.ver.conformal_threshold(alpha=self.alpha)),
                "gate_active": bool(gate_active),
                "gate": gate_info,
                "episodes_log_path": str(self.episodes_log_path),
                "events_log_path": str(self.events_log_path),
                "recent_episodes": recent,
            }


def _make_handler(engine: CoVeRRealRobotEngine) -> type[BaseHTTPRequestHandler]:
    class CoVeRRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("JSON request body must be an object")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            try:
                if parsed.path == "/health":
                    self._send_json(200, {"ok": True, "relabel_version": engine.relabel_version})
                elif parsed.path == "/status":
                    self._send_json(200, engine.status())
                elif parsed.path == "/relabel_updates":
                    qs = urllib.parse.parse_qs(parsed.query)
                    since = int((qs.get("since_version") or ["0"])[0])
                    self._send_json(200, engine.get_relabel_updates(since_version=since))
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown GET path: {parsed.path}"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/resolve_scores":
                    self._send_json(200, engine.resolve_scores(body["episode_ids"]))
                elif parsed.path == "/add_anchor":
                    video = decode_video_b64(body["video"])
                    res = engine.add_anchor(
                        video,
                        int(body["label"]),
                        episode_id=body.get("episode_id"),
                        source=str(body.get("source", "demo")),
                    )
                    self._send_json(200, res)
                elif parsed.path == "/score_episode":
                    video = decode_video_b64(body["video"])
                    res = engine.score_episode(
                        str(body["episode_id"]),
                        int(body["episode_index"]),
                        video,
                        had_intervention=bool(body.get("had_intervention", False)),
                        early_reset=bool(body.get("early_reset", False)),
                        episode_length=int(body.get("episode_length", 0)),
                        lift_dz_m=body.get("lift_dz_m"),
                        gripper_opening=body.get("gripper_opening"),
                        shadow_mode=bool(body.get("shadow_mode", False)),
                        base_reward=body.get("base_reward"),
                    )
                    self._send_json(200, res)
                elif parsed.path == "/confirm_episode":
                    res = engine.confirm_episode(
                        str(body["episode_id"]),
                        str(body["outcome"]),
                        event_type=str(body.get("event_type", "operator_confirm")),
                        observed_episode_index=body.get("observed_episode_index"),
                        observed_at=body.get("observed_at"),
                    )
                    self._send_json(200, res)
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown POST path: {parsed.path}"})
            except KeyError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return CoVeRRequestHandler


class CoVeRHTTPServer(ThreadingHTTPServer):
    """Threaded localhost HTTP server exposing CoVeRRealRobotEngine."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], engine: CoVeRRealRobotEngine) -> None:
        self.engine = engine
        super().__init__(server_address, _make_handler(engine))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoVeR real-robot UR7e verification HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--log-dir", default=str(RESULTS_DIR / "real_ur7e_logs"))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--instruction", default=DEFAULT_CUBE_LIFT_INSTRUCTION)
    parser.add_argument("--vlm-threshold", type=float, default=-0.30)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--audit-probability", type=float, default=0.10)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--gate-use-ipw", action="store_true",
                        help="Use suggestion propensities only for fully complied randomized designs")
    parser.add_argument("--gate-min-audited", type=int, default=6)
    parser.add_argument("--conformal-mode", choices=("insample", "loo"), default="insample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--single-view", action="store_true")
    parser.add_argument("--mock-scorer", action="store_true")
    parser.add_argument(
        "--auto-confirm-early-reset",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.mock_scorer:
        scorer: Callable[[np.ndarray], tuple[float, np.ndarray]] = MockVideoScorer()
    else:
        scorer = QwenVisualVideoScorer(
            args.model_path,
            device=args.device,
            instruction=args.instruction,
            two_view=not args.single_view,
        )
    engine = CoVeRRealRobotEngine(
        scorer,
        log_dir=args.log_dir,
        state_path=Path(args.log_dir) / "state.sqlite3",
        vlm_threshold=args.vlm_threshold,
        radius=args.radius,
        audit_probability=args.audit_probability,
        alpha=args.alpha,
        gate_min_audited=args.gate_min_audited,
        gate_use_ipw=args.gate_use_ipw,
        conformal_mode=args.conformal_mode,
        seed=args.seed,
        auto_confirm_early_reset=args.auto_confirm_early_reset,
    )
    server = CoVeRHTTPServer((args.host, int(args.port)), engine)
    print(
        f"[CoVeR Server] listening on http://{args.host}:{server.server_address[1]} "
        f"(mock={args.mock_scorer}, two_view={not args.single_view}, log_dir={args.log_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
