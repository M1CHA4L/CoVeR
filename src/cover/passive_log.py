"""Popup-free passive operator-log feedback streams and FP detection lag tracking."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OperatorLogEvent:
    """Explicit success/failure confirmation arriving passively from operator logs."""

    arrive_step: int
    target_ep_id: int
    label: int
    source: str


def generate_operator_log_stream(
    truth_labels: Sequence[int],
    *,
    mode: str,
    rate: float,
    delay_min: int = 0,
    delay_max: int = 0,
    seed: int = 0,
    batch_interval: int = 8,
    pos_rate: float | None = None,
) -> list[OperatorLogEvent]:
    """Generate deterministic shared operator-log events without any active query popups.

    `truth_labels` is 0-indexed internally while `target_ep_id` and `arrive_step` are 1-indexed.
    Events whose `arrive_step` exceeds `len(truth_labels)` naturally fall outside the rollout
    horizon unless callers process post-horizon arrivals.
    """
    n_eps = len(truth_labels)
    if n_eps == 0 or rate <= 0.0:
        return []
    if delay_max < delay_min or delay_min < 0:
        raise ValueError(f"Invalid delay bounds: [{delay_min}, {delay_max}]")

    rng = np.random.default_rng(seed)
    events: list[OperatorLogEvent] = []

    if mode == "uniform_qc":
        for i, truth in enumerate(truth_labels):
            ep_id = i + 1
            if rng.random() < rate:
                d = int(rng.integers(delay_min, delay_max + 1)) if delay_max > delay_min else int(delay_min)
                events.append(OperatorLogEvent(arrive_step=ep_id + d, target_ep_id=ep_id, label=int(truth), source="qc_sample"))
    elif mode == "intervention_biased":
        p_pos = min(0.15, rate * 0.5) if pos_rate is None else float(pos_rate)
        for i, truth in enumerate(truth_labels):
            ep_id = i + 1
            lbl = int(truth)
            p = float(rate) if lbl == 0 else p_pos
            if rng.random() < p:
                d = int(rng.integers(delay_min, delay_max + 1)) if delay_max > delay_min else int(delay_min)
                src = "intervention" if lbl == 0 else "qc_sample"
                events.append(OperatorLogEvent(arrive_step=ep_id + d, target_ep_id=ep_id, label=lbl, source=src))
    elif mode == "delayed_batch":
        interval = max(1, int(batch_interval))
        for win_end in range(interval, n_eps + 1, interval):
            win_start = win_end - interval + 1
            ep_ids = np.arange(win_start, win_end + 1, dtype=int)
            k = min(len(ep_ids), max(1, int(round(rate * len(ep_ids)))))
            chosen = sorted(int(x) for x in rng.choice(ep_ids, size=k, replace=False))
            for ep_id in chosen:
                events.append(
                    OperatorLogEvent(
                        arrive_step=win_end,
                        target_ep_id=ep_id,
                        label=int(truth_labels[ep_id - 1]),
                        source="delayed_batch",
                    )
                )
    else:
        raise ValueError(f"Unsupported operator log mode: {mode}")

    events.sort(key=lambda e: (e.arrive_step, e.target_ep_id))
    return events


@dataclass
class _IssuedRecord:
    ep_id: int
    issued_step: int
    truth: int
    issued_positive: bool
    detected_step: int | None = None
    detect_source: str | None = None
    revoked_tp_ever: bool = False


class FPDetectionTracker:
    """Track issued FPs, direct operator-log hits, generalized revocations, and detection lag."""

    def __init__(self) -> None:
        self.records: dict[int, _IssuedRecord] = {}
        self.direct_log_events: int = 0
        self.direct_log_fp_hits: int = 0
        self.revoked_tp_events: int = 0

    def record_issue(self, ep_id: int, step: int, truth: int, issued_reward: float) -> None:
        self.records[int(ep_id)] = _IssuedRecord(
            ep_id=int(ep_id),
            issued_step=int(step),
            truth=int(truth),
            issued_positive=bool(float(issued_reward) >= 0.5),
        )

    def record_log_arrival(self, step: int, target_ep_id: int, label: int) -> None:
        del step
        self.direct_log_events += 1
        rec = self.records.get(int(target_ep_id))
        if rec is not None and rec.truth == 0 and rec.issued_positive and int(label) == 0:
            self.direct_log_fp_hits += 1

    def record_revocations(
        self,
        step: int,
        revoked_ep_ids: Iterable[int],
        direct_ep_ids: set[int] | None = None,
    ) -> None:
        direct_set = set() if direct_ep_ids is None else {int(x) for x in direct_ep_ids}
        for ep_id in revoked_ep_ids:
            rec = self.records.get(int(ep_id))
            if rec is None:
                continue
            if rec.truth == 0 and rec.issued_positive:
                if rec.detected_step is None:
                    rec.detected_step = int(step)
                    rec.detect_source = "direct_log" if int(ep_id) in direct_set else "generalized_purify"
            elif rec.truth == 1 and rec.issued_positive:
                rec.revoked_tp_ever = True
                self.revoked_tp_events += 1

    def record_restorations(self, step: int, restored_ep_ids: Iterable[int]) -> None:
        del step
        for ep_id in restored_ep_ids:
            rec = self.records.get(int(ep_id))
            if rec is None:
                continue
            # Preserve first detection history only for audit traceability; final replay FP uses final rewards.

    def summary(self, final_rewards_by_ep: dict[int, float], *, ep_ids: Iterable[int] | None = None) -> dict:
        subset_ids = list(self.records.keys()) if ep_ids is None else [int(x) for x in ep_ids if int(x) in self.records]
        recs = [self.records[i] for i in subset_ids]

        total_true_pos = sum(1 for r in recs if r.truth == 1)
        issued_tp = sum(1 for r in recs if r.truth == 1 and r.issued_positive)
        issued_fn = total_true_pos - issued_tp
        issued_fp_recs = [r for r in recs if r.truth == 0 and r.issued_positive]
        total_issued_fp = len(issued_fp_recs)

        detected_fp_recs = [r for r in issued_fp_recs if r.detected_step is not None]
        detected_fp_direct = sum(1 for r in detected_fp_recs if r.detect_source == "direct_log")
        detected_fp_generalized = sum(1 for r in detected_fp_recs if r.detect_source == "generalized_purify")
        lags = [float(r.detected_step - r.issued_step) for r in detected_fp_recs if r.detected_step is not None]

        final_replay_fp = sum(
            1 for r in recs if r.truth == 0 and float(final_rewards_by_ep.get(r.ep_id, 0.0)) >= 0.5
        )
        final_replay_tp = sum(
            1 for r in recs if r.truth == 1 and float(final_rewards_by_ep.get(r.ep_id, 0.0)) >= 0.5
        )
        revoked_tp = sum(1 for r in recs if r.truth == 1 and r.issued_positive and float(final_rewards_by_ep.get(r.ep_id, 0.0)) < 0.5)

        return {
            "total_episodes": len(recs),
            "total_true_pos": int(total_true_pos),
            "total_issued_fp": int(total_issued_fp),
            "issued_tp": int(issued_tp),
            "issued_fn": int(issued_fn),
            "tp_recall": float(issued_tp / total_true_pos) if total_true_pos > 0 else None,
            "direct_log_events": int(self.direct_log_events),
            "direct_log_fp_hits": int(self.direct_log_fp_hits),
            "detected_fp_total": int(len(detected_fp_recs)),
            "detected_fp_direct": int(detected_fp_direct),
            "detected_fp_generalized": int(detected_fp_generalized),
            "fp_detection_rate": float(len(detected_fp_recs) / total_issued_fp) if total_issued_fp > 0 else None,
            "fp_detection_lag_mean": float(np.mean(lags)) if lags else None,
            "fp_detection_lag_median": float(np.median(lags)) if lags else None,
            "fp_detection_lag_p90": float(np.quantile(lags, 0.90)) if lags else None,
            "final_replay_fp": int(final_replay_fp),
            "final_replay_tp": int(final_replay_tp),
            "revoked_tp": int(revoked_tp),
            "tp_retention_rate": float(final_replay_tp / issued_tp) if issued_tp > 0 else None,
            "tp_replay_recall": float(final_replay_tp / total_true_pos) if total_true_pos > 0 else None,
        }
