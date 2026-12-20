"""Real operator-log coverage, arrival-delay, and omission auditor."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

_POS_STRINGS = frozenset({"success", "succ", "pass", "passed", "ok", "true", "1"})
_NEG_STRINGS = frozenset({"failure", "fail", "failed", "error", "false", "0"})
_AMB_STRINGS = frozenset({"", "none", "null", "ambiguous", "unknown", "uncertain", "partial", "skipped", "na", "n/a"})


def normalize_outcome(value: Any, *, allow_unrecognized: bool = False) -> str:
    """Normalize an operator-log outcome into 'success', 'failure', or 'ambiguous'."""
    if value is None:
        return "ambiguous"
    if isinstance(value, bool):
        return "success" if value else "failure"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and math.isnan(value):
            return "ambiguous"
        if value == 1:
            return "success"
        if value == 0:
            return "failure"
        if allow_unrecognized:
            return "ambiguous"
        raise ValueError(f"Unrecognized numeric outcome: {value!r}")

    text = str(value).strip().lower()
    if text in _POS_STRINGS:
        return "success"
    if text in _NEG_STRINGS:
        return "failure"
    if text in _AMB_STRINGS:
        return "ambiguous"
    if allow_unrecognized:
        return "ambiguous"
    raise ValueError(f"Unrecognized outcome value: {value!r}")


def parse_timestamp(value: Any) -> float | None:
    """Parse numeric epoch seconds or ISO-8601 timestamps into UTC epoch seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "na", "n/a"}:
        return None
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        pass
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


def _parse_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return int(value)
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "na", "n/a"}:
        return None
    return int(float(text))


def _parse_optional_binary(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        if value in (0, 1):
            return int(value)
        raise ValueError(f"Expected binary 0/1 value, got {value!r}")
    text = str(value).strip().lower()
    if text in {"", "none", "null", "na", "n/a"}:
        return None
    if text in _POS_STRINGS:
        return 1
    if text in _NEG_STRINGS:
        return 0
    raise ValueError(f"Expected binary 0/1 value, got {value!r}")


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load JSONL/NDJSON or CSV/TSV records from disk."""
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        records = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSONL at {path}:{line_no}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object at {path}:{line_no}")
                records.append(obj)
        return records
    if suffix in {".csv", ".tsv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            return [dict(row) for row in reader]
    raise ValueError(f"Unsupported log file format '{path.suffix}' for {path} (expected .jsonl, .ndjson, .csv, .tsv)")


def _linear_quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_delays(
    delays: list[float],
    target_episodes: int,
    horizon: float | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "target_episodes": int(target_episodes),
        "count": len(delays),
    }
    if not delays:
        out.update(
            {
                "mean": None,
                "median": None,
                "p90": None,
                "max": None,
                "zero_delay_count": 0,
                "zero_delay_rate": None,
            }
        )
    else:
        s_vals = sorted(float(d) for d in delays)
        zero_c = sum(1 for d in s_vals if d == 0.0)
        out.update(
            {
                "mean": float(sum(s_vals) / len(s_vals)),
                "median": _linear_quantile(s_vals, 0.50),
                "p90": _linear_quantile(s_vals, 0.90),
                "max": float(s_vals[-1]),
                "zero_delay_count": zero_c,
                "zero_delay_rate": float(zero_c / len(s_vals)),
            }
        )

    if horizon is not None:
        within = sum(1 for d in delays if d <= horizon)
        late = sum(1 for d in delays if d > horizon)
        out["within_horizon_count"] = within
        out["within_horizon_rate"] = float(within / target_episodes) if target_episodes > 0 else None
        out["late_after_horizon_count"] = late
    return out


def _safe_rate(num: int, den: int) -> float | None:
    return float(num / den) if den > 0 else None


def load_unified_table(
    rows: list[dict[str, Any]],
    *,
    episode_id_col: str = "episode_id",
    episode_index_col: str = "episode_index",
    ended_at_col: str = "ended_at",
    vlm_reward_col: str = "vlm_reward",
    ground_truth_col: str = "ground_truth",
    outcome_col: str = "outcome",
    event_type_col: str = "event_type",
    obs_index_col: str = "observed_episode_index",
    obs_at_col: str = "observed_at",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a unified per-episode or multi-row table into (episodes, events)."""
    ep_map: dict[str, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    for row in rows:
        if episode_id_col not in row or str(row[episode_id_col]).strip() == "":
            raise ValueError(f"Row missing episode id column '{episode_id_col}'")
        ep_id = str(row[episode_id_col]).strip()
        if ep_id not in ep_map:
            ep_map[ep_id] = {
                "episode_id": ep_id,
                "episode_index": row.get(episode_index_col),
                "ended_at": row.get(ended_at_col),
                "vlm_reward": row.get(vlm_reward_col),
                "ground_truth": row.get(ground_truth_col),
            }
        raw_out = row.get(outcome_col)
        has_event_ts = row.get(obs_at_col) not in (None, "") or row.get(obs_index_col) not in (None, "")
        if (raw_out is not None and str(raw_out).strip() != "") or has_event_ts:
            events.append(
                {
                    "episode_id": ep_id,
                    "outcome": raw_out,
                    "event_type": row.get(event_type_col) or "unspecified",
                    "observed_episode_index": row.get(obs_index_col),
                    "observed_at": row.get(obs_at_col),
                }
            )
    return list(ep_map.values()), events


def remap_episode_rows(
    rows: list[dict[str, Any]],
    *,
    episode_id_col: str = "episode_id",
    episode_index_col: str = "episode_index",
    ended_at_col: str = "ended_at",
    vlm_reward_col: str = "vlm_reward",
    ground_truth_col: str = "ground_truth",
) -> list[dict[str, Any]]:
    """Normalize column names on episode table rows."""
    out = []
    for row in rows:
        out.append(
            {
                "episode_id": row[episode_id_col],
                "episode_index": row.get(episode_index_col),
                "ended_at": row.get(ended_at_col),
                "vlm_reward": row.get(vlm_reward_col),
                "ground_truth": row.get(ground_truth_col),
            }
        )
    return out


def remap_event_rows(
    rows: list[dict[str, Any]],
    *,
    episode_id_col: str = "episode_id",
    outcome_col: str = "outcome",
    event_type_col: str = "event_type",
    obs_index_col: str = "observed_episode_index",
    obs_at_col: str = "observed_at",
) -> list[dict[str, Any]]:
    """Normalize column names on event table rows."""
    out = []
    for row in rows:
        out.append(
            {
                "episode_id": row[episode_id_col],
                "outcome": row.get(outcome_col),
                "event_type": row.get(event_type_col) or "unspecified",
                "observed_episode_index": row.get(obs_index_col),
                "observed_at": row.get(obs_at_col),
            }
        )
    return out


def audit_operator_logs(
    episodes: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    horizon_episodes: int | None = None,
    horizon_seconds: float | None = None,
) -> dict[str, Any]:
    """Compute coverage, delay distributions, and omission diagnostics on real logs."""
    if not episodes:
        raise ValueError("episodes must be non-empty")

    ep_records: dict[str, dict[str, Any]] = {}
    for row in episodes:
        ep_id = str(row["episode_id"]).strip()
        if not ep_id:
            raise ValueError("episode_id must be non-empty")
        if ep_id in ep_records:
            raise ValueError(f"Duplicate episode_id: {ep_id!r}")
        ep_records[ep_id] = {
            "episode_id": ep_id,
            "episode_index": _parse_optional_int(row.get("episode_index")),
            "ended_at": parse_timestamp(row.get("ended_at")),
            "vlm_reward": _parse_optional_binary(row.get("vlm_reward")),
            "ground_truth": _parse_optional_binary(row.get("ground_truth")),
        }

    explicit_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ambig_by_ep: dict[str, int] = defaultdict(int)
    unrecognized: Counter[str] = Counter()
    orphan_events = 0

    for ev in events:
        ep_id = str(ev["episode_id"]).strip()
        if ep_id not in ep_records:
            orphan_events += 1
            continue
        raw_out = ev.get("outcome")
        try:
            norm = normalize_outcome(raw_out, allow_unrecognized=False)
        except ValueError:
            unrecognized[str(raw_out)] += 1
            norm = "ambiguous"

        if norm == "ambiguous":
            ambig_by_ep[ep_id] += 1
            continue

        explicit_by_ep[ep_id].append(
            {
                "outcome": norm,
                "event_type": str(ev.get("event_type") or "unspecified").strip() or "unspecified",
                "observed_episode_index": _parse_optional_int(ev.get("observed_episode_index")),
                "observed_at": parse_timestamp(ev.get("observed_at")),
            }
        )

    n_episodes = len(ep_records)
    consistent_outcome: dict[str, str] = {}
    conflicting_ids: list[str] = []
    unlabeled_count = ambiguous_only_count = duplicate_consistent_events = 0
    explicit_success_eps = explicit_failure_eps = 0
    event_type_eps: dict[str, set[str]] = defaultdict(set)

    for ep_id in ep_records:
        ex_list = explicit_by_ep.get(ep_id, [])
        if not ex_list:
            if ambig_by_ep.get(ep_id, 0) > 0:
                ambiguous_only_count += 1
            else:
                unlabeled_count += 1
            continue

        outcomes = {e["outcome"] for e in ex_list}
        for e in ex_list:
            event_type_eps[e["event_type"]].add(ep_id)

        if len(outcomes) > 1:
            conflicting_ids.append(ep_id)
            continue

        only_out = next(iter(outcomes))
        consistent_outcome[ep_id] = only_out
        if len(ex_list) > 1:
            duplicate_consistent_events += len(ex_list) - 1
        if only_out == "success":
            explicit_success_eps += 1
        else:
            explicit_failure_eps += 1

    n_consistent = len(consistent_outcome)
    n_including_conflicts = n_consistent + len(conflicting_ids)

    by_event_type = {
        et: {"episodes": len(ep_set), "rate": float(len(ep_set) / n_episodes)}
        for et, ep_set in sorted(event_type_eps.items())
    }

    # Subgroup breakdowns by VLM reward and Ground Truth
    vlm_pos_tot = vlm_pos_cov = vlm_pos_fail = 0
    vlm_neg_tot = vlm_neg_cov = 0
    gt_succ_tot = gt_succ_cov = gt_fail_tot = gt_fail_cov = 0
    vlm_fp_tot = vlm_fp_cov = vlm_fp_det = vlm_fp_wrong_succ = 0
    vlm_fn_tot = vlm_fn_det = 0
    disagree_tot = eval_gt_covered = 0

    for ep_id, rec in ep_records.items():
        vlm = rec["vlm_reward"]
        gt = rec["ground_truth"]
        c_out = consistent_outcome.get(ep_id)
        is_cov = c_out is not None

        if vlm == 1:
            vlm_pos_tot += 1
            vlm_pos_cov += int(is_cov)
            vlm_pos_fail += int(c_out == "failure")
        elif vlm == 0:
            vlm_neg_tot += 1
            vlm_neg_cov += int(is_cov)

        if gt == 1:
            gt_succ_tot += 1
            gt_succ_cov += int(is_cov)
        elif gt == 0:
            gt_fail_tot += 1
            gt_fail_cov += int(is_cov)

        if vlm == 1 and gt == 0:
            vlm_fp_tot += 1
            vlm_fp_cov += int(is_cov)
            vlm_fp_det += int(c_out == "failure")
            vlm_fp_wrong_succ += int(c_out == "success")
        elif vlm == 0 and gt == 1:
            vlm_fn_tot += 1
            vlm_fn_det += int(c_out == "success")

        if is_cov and gt is not None:
            eval_gt_covered += 1
            expected = "success" if gt == 1 else "failure"
            if c_out != expected:
                disagree_tot += 1

    # Delay computation over earliest non-negative explicit event per consistent episode
    neg_delay_ep_events = neg_delay_sec_events = 0
    missing_ep_delay = missing_sec_delay = 0
    ep_delays_all: list[float] = []
    ep_delays_vlm_pos: list[float] = []
    ep_delays_vlm_fp: list[float] = []
    sec_delays_all: list[float] = []
    sec_delays_vlm_pos: list[float] = []
    sec_delays_vlm_fp: list[float] = []

    for ep_id in consistent_outcome:
        rec = ep_records[ep_id]
        ex_list = explicit_by_ep[ep_id]
        valid_ep_d: list[float] = []
        valid_sec_d: list[float] = []

        for e in ex_list:
            if rec["episode_index"] is not None and e["observed_episode_index"] is not None:
                d_ep = float(e["observed_episode_index"] - rec["episode_index"])
                if d_ep < 0.0:
                    neg_delay_ep_events += 1
                else:
                    valid_ep_d.append(d_ep)
            if rec["ended_at"] is not None and e["observed_at"] is not None:
                d_sec = float(e["observed_at"] - rec["ended_at"])
                if d_sec < 0.0:
                    neg_delay_sec_events += 1
                else:
                    valid_sec_d.append(d_sec)

        is_vlm_pos = rec["vlm_reward"] == 1
        is_vlm_fp = rec["vlm_reward"] == 1 and rec["ground_truth"] == 0

        if valid_ep_d:
            d0 = min(valid_ep_d)
            ep_delays_all.append(d0)
            if is_vlm_pos:
                ep_delays_vlm_pos.append(d0)
            if is_vlm_fp:
                ep_delays_vlm_fp.append(d0)
        else:
            missing_ep_delay += 1

        if valid_sec_d:
            s0 = min(valid_sec_d)
            sec_delays_all.append(s0)
            if is_vlm_pos:
                sec_delays_vlm_pos.append(s0)
            if is_vlm_fp:
                sec_delays_vlm_fp.append(s0)
        else:
            missing_sec_delay += 1

    vlm_fp_missed = vlm_fp_tot - vlm_fp_det

    return {
        "counts": {
            "n_episodes": n_episodes,
            "n_events": len(events),
            "n_orphan_events": orphan_events,
        },
        "coverage": {
            "explicit_consistent_episodes": n_consistent,
            "explicit_consistent_rate": float(n_consistent / n_episodes),
            "explicit_including_conflicts_episodes": n_including_conflicts,
            "explicit_including_conflicts_rate": float(n_including_conflicts / n_episodes),
            "explicit_success_episodes": explicit_success_eps,
            "explicit_failure_episodes": explicit_failure_eps,
            "by_event_type": by_event_type,
            "by_vlm_reward": {
                "vlm_positive_total": vlm_pos_tot,
                "vlm_positive_covered": vlm_pos_cov,
                "vlm_positive_coverage_rate": _safe_rate(vlm_pos_cov, vlm_pos_tot),
                "vlm_positive_marked_failure": vlm_pos_fail,
                "vlm_negative_total": vlm_neg_tot,
                "vlm_negative_covered": vlm_neg_cov,
                "vlm_negative_coverage_rate": _safe_rate(vlm_neg_cov, vlm_neg_tot),
            },
            "by_ground_truth": {
                "true_success_total": gt_succ_tot,
                "true_success_covered": gt_succ_cov,
                "true_success_coverage_rate": _safe_rate(gt_succ_cov, gt_succ_tot),
                "true_failure_total": gt_fail_tot,
                "true_failure_covered": gt_fail_cov,
                "true_failure_coverage_rate": _safe_rate(gt_fail_cov, gt_fail_tot),
                "vlm_fp_total": vlm_fp_tot,
                "vlm_fp_covered": vlm_fp_cov,
                "vlm_fp_detected_as_failure": vlm_fp_det,
                "vlm_fp_detection_rate": _safe_rate(vlm_fp_det, vlm_fp_tot),
                "vlm_fp_wrongly_marked_success": vlm_fp_wrong_succ,
                "vlm_fp_missed": vlm_fp_missed,
                "vlm_fp_miss_rate": _safe_rate(vlm_fp_missed, vlm_fp_tot),
                "vlm_fn_total": vlm_fn_tot,
                "vlm_fn_detected_as_success": vlm_fn_det,
                "vlm_fn_detection_rate": _safe_rate(vlm_fn_det, vlm_fn_tot),
            },
        },
        "delay_episodes": {
            "all_explicit_consistent": _summarize_delays(ep_delays_all, n_episodes, horizon_episodes),
            "vlm_positive": _summarize_delays(ep_delays_vlm_pos, vlm_pos_tot, horizon_episodes),
            "vlm_fp": _summarize_delays(ep_delays_vlm_fp, vlm_fp_tot, horizon_episodes),
        },
        "delay_seconds": {
            "all_explicit_consistent": _summarize_delays(sec_delays_all, n_episodes, horizon_seconds),
            "vlm_positive": _summarize_delays(sec_delays_vlm_pos, vlm_pos_tot, horizon_seconds),
            "vlm_fp": _summarize_delays(sec_delays_vlm_fp, vlm_fp_tot, horizon_seconds),
        },
        "omissions_and_quality": {
            "unlabeled_episodes": unlabeled_count,
            "unlabeled_rate": float(unlabeled_count / n_episodes),
            "ambiguous_only_episodes": ambiguous_only_count,
            "ambiguous_only_rate": float(ambiguous_only_count / n_episodes),
            "conflicting_episodes": len(conflicting_ids),
            "conflicting_rate": float(len(conflicting_ids) / n_episodes),
            "conflicting_episode_ids_sample": sorted(conflicting_ids)[:20],
            "duplicate_consistent_events": duplicate_consistent_events,
            "missing_episode_delay_count": missing_ep_delay,
            "missing_second_delay_count": missing_sec_delay,
            "negative_delay_episode_events": neg_delay_ep_events,
            "negative_delay_second_events": neg_delay_sec_events,
            "unrecognized_outcomes": dict(unrecognized),
            "explicit_label_disagreement_count": disagree_tot,
            "explicit_label_disagreement_rate": _safe_rate(disagree_tot, eval_gt_covered),
        },
    }
