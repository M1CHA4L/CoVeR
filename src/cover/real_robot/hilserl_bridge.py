"""Zero-PyTorch/Zero-JAX HiL-SERL bridge for UR7e CoVeR (client, Gym wrapper, replay relabeler)."""
from __future__ import annotations

from contextlib import nullcontext
from itertools import chain
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
from time import perf_counter
from uuid import uuid4

import gymnasium as gym
import numpy as np

from cover.real_robot.protocol import (
    decode_video_b64,
    encode_video_b64,
    extract_obs_frame,
    pack_hilserl_frames,
    resolve_camera_keys,
)


def bootstrap_mask(done: bool, truncated: bool, shadow: bool) -> float:
    """Active rewards are finite-horizon. Shadow runs follow the base trainer."""
    return 1.0 - float(bool(done or (truncated and not shadow)))


class CoVeRHTTPClient:
    """Stdlib HTTP+JSON client for communicating with cover.real_robot.cover_server."""

    def __init__(
        self, base_url: str = "http://127.0.0.1:5055", timeout_s: float = 15.0,
        pending_dir: Path | str | None = None,
    ) -> None:
        self.pending_dir = Path(pending_dir) if pending_dir else None
        self.base_url = str(base_url).rstrip("/")
        self.timeout_s = float(timeout_s)
        # Explicitly disable proxies so local/workstation proxy env vars never hijack 127.0.0.1.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {body}") from exc

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def status(self) -> dict[str, Any]:
        return self._request_json("GET", "/status")

    def add_anchor(
        self,
        video: np.ndarray,
        label: int,
        *,
        episode_id: str | None = None,
        source: str = "demo",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": int(label),
            "source": str(source),
            "video": encode_video_b64(video),
        }
        if episode_id is not None:
            payload["episode_id"] = str(episode_id)
        return self._request_json("POST", "/add_anchor", payload)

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
        payload: dict[str, Any] = {
            "episode_id": str(episode_id),
            "episode_index": int(episode_index),
            "video": encode_video_b64(video),
            "had_intervention": bool(had_intervention),
            "early_reset": bool(early_reset),
            "episode_length": int(episode_length),
            "lift_dz_m": float(lift_dz_m) if lift_dz_m is not None else None,
            "gripper_opening": float(gripper_opening) if gripper_opening is not None else None,
            "shadow_mode": bool(shadow_mode),
            "base_reward": float(base_reward) if base_reward is not None else None,
        }
        try:
            try:
                response = self._request_json("POST", "/score_episode", payload)
            except (TimeoutError, ConnectionError, urllib.error.URLError):
                # Same ID and payload, including the original frames.
                response = self._request_json("POST", "/score_episode", payload)
            if not np.isfinite(float(response["issued_reward"])):
                raise ValueError("invalid reward")
            return response
        except Exception:
            if self.pending_dir is not None and not shadow_mode:
                self.pending_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                with NamedTemporaryFile("w", dir=self.pending_dir, delete=False) as pending:
                    json.dump(payload, pending)
                path = Path(pending.name)
                path.replace(path.with_suffix(".json"))
            raise

    def resolve_scores(self, episode_ids):
        return self._request_json("POST", "/resolve_scores", {"episode_ids": list(episode_ids)})

    def confirm_episode(
        self,
        episode_id: str,
        outcome: str,
        *,
        event_type: str = "operator_confirm",
        observed_episode_index: int | None = None,
        observed_at: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "episode_id": str(episode_id),
            "outcome": str(outcome),
            "event_type": str(event_type),
        }
        if observed_episode_index is not None:
            payload["observed_episode_index"] = int(observed_episode_index)
        if observed_at is not None:
            payload["observed_at"] = str(observed_at)
        return self._request_json("POST", "/confirm_episode", payload)

    def get_relabel_updates(self, since_version: int = 0) -> dict[str, Any]:
        qs = urllib.parse.urlencode({"since_version": int(since_version)})
        return self._request_json("GET", f"/relabel_updates?{qs}")


def retry_pending_scores(client, folder: str | Path) -> int:
    """Send archived requests to the original run. Keep files until acknowledgement."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    count = 0
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime_ns):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["video"] = decode_video_b64(payload["video"])
        result = client.score_episode(**payload)
        if result["episode_id"] != payload["episode_id"] or not np.isfinite(float(result["issued_reward"])):
            raise ValueError(f"Bad score acknowledgement for {path.name}")
        path.unlink()
        count += 1
    return count


class CoVeREpisodeRewardWrapper(gym.Wrapper):
    """Collect episode camera frames without blocking control and query CoVeR at episode end."""

    def __init__(
        self,
        env: gym.Env,
        client: CoVeRHTTPClient,
        *,
        camera_keys: tuple[str, ...] = ("side_classifier", "wrist_1"),
        fallback_camera_keys: tuple[str, ...] = ("side_policy", "wrist_1"),
        max_frames: int = 16,
        frame_stride: int = 2,
        target_height: int = 128,
        robot_env: Any = None,
        shadow_mode: bool = False,
        decouple_termination: bool = True,
        bgr_to_rgb: bool = False,
        episode_id_prefix: str | None = None,
    ) -> None:
        super().__init__(env)
        if frame_stride <= 0:
            raise ValueError(f"frame_stride must be positive, got {frame_stride}")
        self.client = client
        self.camera_keys = tuple(camera_keys)
        self.fallback_camera_keys = tuple(fallback_camera_keys)
        self.max_frames = int(max_frames)
        self.frame_stride = int(frame_stride)
        self.target_height = int(target_height)
        self.robot_env = robot_env
        self.shadow_mode = bool(shadow_mode)
        self.decouple_termination = bool(decouple_termination)
        self.bgr_to_rgb = bool(bgr_to_rgb)
        self.episode_id_prefix = f"ep_{uuid4().hex}" if episode_id_prefix is None else str(episode_id_prefix)

        self._episode_index = 0
        self._episode_id = ""
        self._active_keys: tuple[str, ...] | None = None
        self._frames: list[tuple[np.ndarray, ...]] = []
        self._step_count = 0
        self._had_intervention = False

    def _capture_tuple(self, obs: dict[str, Any]) -> tuple[np.ndarray, ...]:
        if self._active_keys is None:
            self._active_keys = resolve_camera_keys(obs, self.camera_keys, self.fallback_camera_keys)
        return tuple(extract_obs_frame(obs, k, bgr_to_rgb=self.bgr_to_rgb) for k in self._active_keys)

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self._episode_index += 1
        self._episode_id = f"{self.episode_id_prefix}_{self._episode_index:05d}"
        self._active_keys = resolve_camera_keys(obs, self.camera_keys, self.fallback_camera_keys)
        self._frames = [self._capture_tuple(obs)]
        self._step_count = 0
        self._had_intervention = False
        info = dict(info)
        info["cover_episode_id"] = self._episode_id
        info["cover_episode_index"] = self._episode_index
        info["cover_shadow_mode"] = self.shadow_mode
        if not self.shadow_mode:
            info["succeed"] = False
        return obs, info

    def _extract_telemetry(self, info: dict[str, Any]) -> tuple[float | None, float | None]:
        lift_dz_m: float | None = None
        if self.robot_env is not None and hasattr(self.robot_env, "base_frame_lift_delta"):
            try:
                val = self.robot_env.base_frame_lift_delta()
                if val is not None:
                    lift_dz_m = float(val)
            except Exception:
                lift_dz_m = None
        if lift_dz_m is None and isinstance(info.get("cube_lift"), dict):
            raw_lift = info["cube_lift"].get("lift_dz_m")
            if raw_lift is not None:
                lift_dz_m = float(raw_lift)

        gripper_opening: float | None = None
        orig_state = info.get("original_state_obs")
        if isinstance(orig_state, dict) and "gripper_pose" in orig_state:
            try:
                gripper_opening = float(np.asarray(orig_state["gripper_pose"]).reshape(-1)[0])
            except Exception:
                gripper_opening = None
        return lift_dz_m, gripper_opening

    def step(self, action: Any):
        obs, base_reward, done, truncated, info = self.env.step(action)
        info = dict(info)
        info["cover_episode_id"] = self._episode_id
        info["cover_shadow_mode"] = self.shadow_mode
        self._step_count += 1
        if "intervene_action" in info:
            self._had_intervention = True

        terminal = bool(done or truncated)
        if terminal or (self._step_count % self.frame_stride == 0):
            self._frames.append(self._capture_tuple(obs))

        if not terminal:
            if self.shadow_mode:
                return obs, base_reward, done, truncated, info
            return obs, 0.0, False if self.decouple_termination else bool(done), bool(truncated), info

        lift_dz_m, gripper_opening = self._extract_telemetry(info)
        early_reset = bool(info.get("early_reset", False))

        issued_reward = 0.0
        score_started = perf_counter()
        try:
            video = pack_hilserl_frames(
                self._frames,
                max_frames=self.max_frames,
                target_height=self.target_height,
            )
            resp = self.client.score_episode(
                self._episode_id,
                self._episode_index,
                video,
                had_intervention=self._had_intervention,
                early_reset=early_reset,
                episode_length=self._step_count,
                lift_dz_m=lift_dz_m,
                gripper_opening=gripper_opening,
                shadow_mode=self.shadow_mode,
                base_reward=float(base_reward),
            )
            issued_reward = float(resp["issued_reward"])
            if not np.isfinite(issued_reward):
                raise ValueError("Invalid terminal reward")
            info["cover_vlm_score"] = resp.get("vlm_score")
            info["cover_vlm_reward"] = resp.get("vlm_reward")
            info["cover_verifier_reward"] = resp.get("verifier_reward")
            info["cover_audit_prob"] = resp.get("audit_prob")
            info["cover_suggest_audit"] = bool(resp.get("suggest_audit", False))
            info["cover_gate_active"] = bool(resp.get("gate_active", False))
            info["cover_reason"] = resp.get("reason", "")
        except Exception as exc:  # pragma: no cover - verified by unreachable-server test
            info["cover_error"] = str(exc)
            info["cover_reward_pending"] = not self.shadow_mode
            issued_reward = 0.0
        finally:
            info["cover_score_latency_s"] = perf_counter() - score_started

        info["cover_episode_id"] = self._episode_id
        info["cover_episode_index"] = self._episode_index
        info["cover_is_terminal"] = True
        info["cover_had_intervention"] = self._had_intervention
        info["cover_shadow_mode"] = self.shadow_mode

        if self.shadow_mode:
            return obs, base_reward, done, truncated, info

        info["succeed"] = None if info.get("cover_reward_pending") else bool(issued_reward > 0.5)
        return obs, float(issued_reward), bool(done), bool(truncated), info


class EpisodeRewardRelabeler:
    """Thread-safe, ring-buffer wraparound-safe terminal reward relabeler for HiL-SERL buffers."""

    def __init__(self, buffer: Any) -> None:
        self.buffer = buffer
        capacity = int(getattr(buffer, "_capacity"))
        self._capacity = capacity
        self._slot_gen = np.zeros(capacity, dtype=np.int64)
        self._write_seq = 0
        self._episode_slots: dict[str, list[tuple[int, int]]] = {}
        self._pending_rewards: dict[str, float] = {}
        self.unknown = {}
        self.confirmations = {}
        self.gated_slots = {}
        self.blocked = np.zeros(capacity, dtype=bool)

    def record_insert(
        self,
        prev_insert_index: int,
        new_insert_index: int,
        episode_id: str | None,
        is_terminal: bool,
        pending=False,
        needs_confirmation=False,
    ) -> None:
        prev_idx = int(prev_insert_index) % self._capacity
        new_idx = int(new_insert_index) % self._capacity
        if new_idx > prev_idx:
            touched = range(prev_idx, new_idx)
        elif new_idx < prev_idx:
            touched = chain(range(prev_idx, self._capacity), range(0, new_idx))
        elif len(self.buffer) > 0:
            touched = range(0, self._capacity)
        else:
            touched = ()

        for slot in touched:
            self._write_seq += 1
            self._slot_gen[slot] = self._write_seq
            self.blocked[slot] = False

        slot = (new_idx - 1) % self._capacity
        key = str(episode_id)
        entry = (slot, int(self._slot_gen[slot]))
        if needs_confirmation:
            self.gated_slots.setdefault(key, []).append(entry)
            self.blocked[slot] = self.confirmations.get(key) != 1

        if episode_id is not None and is_terminal:
            self._episode_slots.setdefault(key, []).append(entry)
            if key in self._pending_rewards:
                self.buffer.dataset_dict["rewards"][slot] = self._pending_rewards.pop(key)

            elif pending:
                self.unknown[key] = entry

    def confirm(self, labels):
        for key, label in labels.items():
            self.confirmations[key] = label
            for slot, generation in self.gated_slots.get(key, ()):
                if self._slot_gen[slot] == generation:
                    self.blocked[slot] = label != 1

    def pending_ids(self):
        return [key for key, (slot, gen) in self.unknown.items() if self._slot_gen[slot] == gen]

    def eligible(self):
        mask = self.buffer._is_correct_index & ~self.blocked
        for slot, generation in self.unknown.values():
            if self._slot_gen[slot] == generation:
                mask[slot] = False
        return mask

    def apply_updates(self, updates: dict[str, float]) -> dict[str, int]:
        stats = {
            "applied": 0,
            "unchanged": 0,
            "skipped_evicted": 0,
            "skipped_unknown": 0,
        }
        if not updates:
            return stats

        lock = getattr(self.buffer, "_lock", None)
        ctx = lock if lock is not None else nullcontext()
        rewards = self.buffer.dataset_dict["rewards"]
        correct_mask = getattr(self.buffer, "_is_correct_index", None)

        with ctx:
            for ep_id, new_reward in updates.items():
                targets = self._episode_slots.get(str(ep_id))
                if not targets:
                    self._pending_rewards[str(ep_id)] = float(new_reward)
                    stats["skipped_unknown"] += 1  # Deferred until its terminal slot is inserted.
                    continue
                self.unknown.pop(str(ep_id), None)
                target_val = float(new_reward)
                for slot, expected_gen in targets:
                    if int(self._slot_gen[slot]) != expected_gen:
                        stats["skipped_evicted"] += 1
                        continue
                    if correct_mask is not None and not bool(correct_mask[slot]):
                        stats["skipped_evicted"] += 1
                        continue
                    old_val = float(rewards[slot])
                    if abs(old_val - target_val) <= 1e-7:
                        stats["unchanged"] += 1
                    else:
                        rewards[slot] = target_val
                        stats["applied"] += 1
        return stats


def make_relabelable_datastore_class(base_cls: type) -> type:
    """Dynamically subclass a HiL-SERL DataStore class with CoVeR episode-slot relabeling."""

    class RelabelableDataStore(base_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if hasattr(self, "_lock"):
                self._lock = threading.RLock()
            self.cover_relabeler = EpisodeRewardRelabeler(self)

        def insert(self, data_dict: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            clean_dict = dict(data_dict)
            ep_id = clean_dict.pop("cover_episode_id", None)
            is_terminal = bool(clean_dict.pop("cover_is_terminal", False))
            pending = clean_dict.pop("cover_reward_pending", False)
            gated = clean_dict.pop("cover_requires_confirmation", False)
            if (pending or gated) and not ep_id:
                raise ValueError("CoVeR eligibility needs an episode ID")
            lock = getattr(self, "_lock", None)
            ctx = lock if lock is not None else nullcontext()
            with ctx:
                prev_idx = int(self._insert_index)
                out = super().insert(clean_dict, *args, **kwargs)
                new_idx = int(self._insert_index)
                self.cover_relabeler.record_insert(prev_idx, new_idx, ep_id, is_terminal, pending, gated)
                return out

        def eligible_indices(self):
            with self._lock:
                return self.cover_relabeler.eligible()

        def sample(self, *args, **kwargs):
            # The upstream sampler rejection-samples from _is_correct_index. Retain its
            # structural frame-stack mask for inserts and only narrow it during sampling.
            with self._lock:
                original = self._is_correct_index
                eligible = self.cover_relabeler.eligible()
                if not eligible.any():
                    raise RuntimeError("No resolved training samples available")
                self._is_correct_index = eligible
                try:
                    return super().sample(*args, **kwargs)
                finally:
                    self._is_correct_index = original

        def apply_cover_relabel(self, updates: dict[str, float]) -> dict[str, int]:
            return self.cover_relabeler.apply_updates(updates)

    RelabelableDataStore.__name__ = f"Relabelable{base_cls.__name__}"
    RelabelableDataStore.__qualname__ = f"Relabelable{base_cls.__name__}"
    return RelabelableDataStore

def apply_feedback(replay, demo, response):
    """Confirmations affect admission even when the provisional reward was correct."""
    labels = response.get("confirmations", {})
    updates = {**response.get("updates", {}), **labels}
    with replay._lock, demo._lock:
        demo.cover_relabeler.confirm(labels)
        return {"replay": replay.apply_cover_relabel(updates),
                "demo": demo.apply_cover_relabel(updates)}


def poll_feedback(client, replay, demo, version):
    response = client.get_relabel_updates(since_version=version)
    pending = set()
    for store in (replay, demo):
        with store._lock:
            pending.update(store.cover_relabeler.pending_ids())
    if pending:
        response["updates"] = {**client.resolve_scores(sorted(pending)), **response.get("updates", {})}
    stats = apply_feedback(replay, demo, response)
    return int(response["relabel_version"]), stats
