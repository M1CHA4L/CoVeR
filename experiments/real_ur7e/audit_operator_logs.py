"""Audit real robot/human operator logs for explicit outcome coverage, delay, and omissions."""

import argparse
import json
from pathlib import Path

from cover.log_audit import (
    audit_operator_logs,
    load_records,
    load_unified_table,
    remap_episode_rows,
    remap_event_rows,
)


def _fmt_rate(val: float | None) -> str:
    return "-" if val is None else f"{val * 100:.1f}%"


def _fmt_num(val: float | None, unit: str = "") -> str:
    return "-" if val is None else f"{val:.2f}{unit}"


def print_audit_summary(report: dict) -> None:
    cnt = report["counts"]
    cov = report["coverage"]
    gt = cov["by_ground_truth"]
    vlm = cov["by_vlm_reward"]
    om = report["omissions_and_quality"]
    dep = report["delay_episodes"]["all_explicit_consistent"]
    dsec = report["delay_seconds"]["all_explicit_consistent"]
    fp_dep = report["delay_episodes"]["vlm_fp"]

    print("=== Operator Log Coverage / Delay / Omission Audit ===", flush=True)
    print(
        f"Episodes={cnt['n_episodes']} | Events={cnt['n_events']} (orphans={cnt['n_orphan_events']})",
        flush=True,
    )
    print(
        f"Consistent explicit coverage: {cov['explicit_consistent_episodes']}/{cnt['n_episodes']} "
        f"({_fmt_rate(cov['explicit_consistent_rate'])}) "
        f"[succ={cov['explicit_success_episodes']}, fail={cov['explicit_failure_episodes']}, "
        f"incl_conflicts={cov['explicit_including_conflicts_episodes']}]",
        flush=True,
    )
    print(
        f"By VLM reward: pos={vlm['vlm_positive_covered']}/{vlm['vlm_positive_total']} "
        f"({_fmt_rate(vlm['vlm_positive_coverage_rate'])}, marked_fail={vlm['vlm_positive_marked_failure']}) | "
        f"neg={vlm['vlm_negative_covered']}/{vlm['vlm_negative_total']} ({_fmt_rate(vlm['vlm_negative_coverage_rate'])})",
        flush=True,
    )
    if gt["true_success_total"] > 0 or gt["true_failure_total"] > 0 or gt["vlm_fp_total"] > 0:
        print(
            f"By truth: succ_cov={gt['true_success_covered']}/{gt['true_success_total']} ({_fmt_rate(gt['true_success_coverage_rate'])}) | "
            f"fail_cov={gt['true_failure_covered']}/{gt['true_failure_total']} ({_fmt_rate(gt['true_failure_coverage_rate'])})",
            flush=True,
        )
        print(
            f"VLM FPs: detected={gt['vlm_fp_detected_as_failure']}/{gt['vlm_fp_total']} ({_fmt_rate(gt['vlm_fp_detection_rate'])}) | "
            f"missed={gt['vlm_fp_missed']}/{gt['vlm_fp_total']} ({_fmt_rate(gt['vlm_fp_miss_rate'])}) | "
            f"wrong_succ={gt['vlm_fp_wrongly_marked_success']} | "
            f"VLM FNs detected={gt['vlm_fn_detected_as_success']}/{gt['vlm_fn_total']} ({_fmt_rate(gt['vlm_fn_detection_rate'])})",
            flush=True,
        )
    print(
        f"Delay (episodes, n={dep['count']}): mean={_fmt_num(dep['mean'])} med={_fmt_num(dep['median'])} "
        f"p90={_fmt_num(dep['p90'])} max={_fmt_num(dep['max'])} zero={_fmt_rate(dep['zero_delay_rate'])}"
        + (
            f" within_horizon={dep['within_horizon_count']}/{dep['target_episodes']} ({_fmt_rate(dep['within_horizon_rate'])})"
            if "within_horizon_count" in dep
            else ""
        ),
        flush=True,
    )
    if gt["vlm_fp_total"] > 0:
        print(
            f"VLM FP delay (episodes, n={fp_dep['count']}/{fp_dep['target_episodes']}): "
            f"mean={_fmt_num(fp_dep['mean'])} med={_fmt_num(fp_dep['median'])} p90={_fmt_num(fp_dep['p90'])}",
            flush=True,
        )
    print(
        f"Delay (seconds, n={dsec['count']}): mean={_fmt_num(dsec['mean'], 's')} med={_fmt_num(dsec['median'], 's')} "
        f"p90={_fmt_num(dsec['p90'], 's')} max={_fmt_num(dsec['max'], 's')} zero={_fmt_rate(dsec['zero_delay_rate'])}",
        flush=True,
    )
    print(
        f"Omissions & quality: unlabeled={om['unlabeled_episodes']} ({_fmt_rate(om['unlabeled_rate'])}) | "
        f"ambiguous_only={om['ambiguous_only_episodes']} ({_fmt_rate(om['ambiguous_only_rate'])}) | "
        f"conflicts={om['conflicting_episodes']} ({_fmt_rate(om['conflicting_rate'])}) | "
        f"dups={om['duplicate_consistent_events']} | neg_ep_events={om['negative_delay_episode_events']} | "
        f"neg_sec_events={om['negative_delay_second_events']} | disagree={om['explicit_label_disagreement_count']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None, help="Unified per-episode or multi-row JSONL/CSV log file.")
    parser.add_argument("--episodes", type=Path, default=None, help="Separate episode table (JSONL/CSV).")
    parser.add_argument("--events", type=Path, default=None, help="Separate operator event log table (JSONL/CSV).")
    parser.add_argument("--episode-id-col", default="episode_id")
    parser.add_argument("--episode-index-col", default="episode_index")
    parser.add_argument("--ended-at-col", default="ended_at")
    parser.add_argument("--vlm-reward-col", default="vlm_reward")
    parser.add_argument("--ground-truth-col", default="ground_truth")
    parser.add_argument("--outcome-col", default="outcome")
    parser.add_argument("--event-type-col", default="event_type")
    parser.add_argument("--obs-index-col", default="observed_episode_index")
    parser.add_argument("--obs-at-col", default="observed_at")
    parser.add_argument("--horizon-episodes", type=int, default=None)
    parser.add_argument("--horizon-seconds", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save full JSON audit report.")
    args = parser.parse_args()

    if args.input is not None:
        if args.episodes is not None or args.events is not None:
            parser.error("Provide either --input or (--episodes and --events), not both.")
        rows = load_records(args.input)
        episodes, events = load_unified_table(
            rows,
            episode_id_col=args.episode_id_col,
            episode_index_col=args.episode_index_col,
            ended_at_col=args.ended_at_col,
            vlm_reward_col=args.vlm_reward_col,
            ground_truth_col=args.ground_truth_col,
            outcome_col=args.outcome_col,
            event_type_col=args.event_type_col,
            obs_index_col=args.obs_index_col,
            obs_at_col=args.obs_at_col,
        )
    else:
        if args.episodes is None or args.events is None:
            parser.error("Provide either --input PATH or both --episodes PATH --events PATH.")
        episodes = remap_episode_rows(
            load_records(args.episodes),
            episode_id_col=args.episode_id_col,
            episode_index_col=args.episode_index_col,
            ended_at_col=args.ended_at_col,
            vlm_reward_col=args.vlm_reward_col,
            ground_truth_col=args.ground_truth_col,
        )
        events = remap_event_rows(
            load_records(args.events),
            episode_id_col=args.episode_id_col,
            outcome_col=args.outcome_col,
            event_type_col=args.event_type_col,
            obs_index_col=args.obs_index_col,
            obs_at_col=args.obs_at_col,
        )

    report = audit_operator_logs(
        episodes,
        events,
        horizon_episodes=args.horizon_episodes,
        horizon_seconds=args.horizon_seconds,
    )
    print_audit_summary(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report {args.output}", flush=True)


if __name__ == "__main__":
    main()
