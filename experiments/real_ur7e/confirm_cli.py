#!/usr/bin/env python3
"""Interactive operator confirmation CLI for UR7e CoVeR real-robot episodes."""
from __future__ import annotations

import argparse
from typing import Any

from cover.real_robot.hilserl_bridge import CoVeRHTTPClient, retry_pending_scores


def _format_status(st: dict[str, Any]) -> str:
    gate = st.get("gate", {})
    lines = [
        (
            f"CoVeR Status | eps={st.get('n_episodes', 0)} confirmed={st.get('n_confirmed', 0)} "
            f"pos/neg={st.get('n_pos', 0)}/{st.get('n_neg', 0)} "
            f"rel_v={st.get('relabel_version', 0)} gate_active={st.get('gate_active')} "
            f"ess={gate.get('ess', 0.0):.2f} q_conf={st.get('q_conf', 0.0):.3f}"
        ),
        "Recent episodes (* = suggest audit, unconfirmed = [?]):",
    ]
    for rec in st.get("recent_episodes", []):
        tag = "*" if rec.get("suggest_audit") else " "
        conf = rec.get("confirmed_label")
        conf_str = "?" if conf is None else ("SUCC" if int(conf) == 1 else "FAIL")
        lines.append(
            f" {tag} {rec['episode_id']:>10s} | vlm={rec['vlm_score']:+6.3f} ({rec['vlm_reward']}) "
            f"| issued={rec['issued_reward']:.0f} | p={rec['audit_prob']:.2f} "
            f"| conf={conf_str:<4s} | intvn={int(bool(rec.get('had_intervention')))} "
            f"| {rec.get('reason', '')}"
        )
    return "\n".join(lines)


def _latest_unconfirmed_id(st: dict[str, Any]) -> str | None:
    recent = st.get("recent_episodes", [])
    for rec in reversed(recent):
        if rec.get("confirmed_label") is None:
            return str(rec["episode_id"])
    if recent:
        return str(recent[-1]["episode_id"])
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive CoVeR episode confirmation CLI")
    parser.add_argument("--cover-url", default="http://127.0.0.1:5055")
    parser.add_argument("--retry-pending", metavar="DIR", help="Resend this run's unresolved scores and exit")
    args = parser.parse_args(argv)
    if args.retry_pending:
        client = CoVeRHTTPClient(base_url=args.cover_url, timeout_s=60.0)
        print(f"Recovered {retry_pending_scores(client, args.retry_pending)} archived requests")
        return

    client = CoVeRHTTPClient(base_url=args.cover_url, timeout_s=5.0)
    print(f"Connected to {args.cover_url}")
    print("Commands: 's [ep_id]' = success, 'f [ep_id]' = failure, 'a [ep_id]' = ambiguous, Enter = refresh, 'q' = quit")

    outcome_map = {"s": "success", "f": "failure", "a": "ambiguous"}
    while True:
        try:
            st = client.status()
            print("\n" + _format_status(st), flush=True)
            raw = input("confirm> ").strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            print()
            break
        except Exception as exc:
            print(f"[Error] {exc}", flush=True)
            raw = input("confirm> ").strip() if False else ""
            if not raw:
                break

        if not raw:
            continue
        if raw.lower() in {"q", "quit", "exit"}:
            break

        parts = raw.split()
        cmd = parts[0].lower()
        if cmd not in outcome_map:
            print(f"Unknown command {cmd!r}; use s/f/a [ep_id], Enter, or q.")
            continue

        ep_id = parts[1] if len(parts) > 1 else _latest_unconfirmed_id(st)
        if not ep_id:
            print("No episodes available yet.")
            continue

        try:
            res = client.confirm_episode(ep_id, outcome_map[cmd], event_type="operator_cli")
            print(
                f"Confirmed {ep_id} as {res['outcome']} | "
                f"relabel_version={res['relabel_version']} n_updated={res['n_updated']} updates={res['updates']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Confirm Failed] {exc}", flush=True)


if __name__ == "__main__":
    main()
