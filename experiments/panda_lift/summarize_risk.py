import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).parent


def load(name):
    with (ROOT / f"{name}.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 80
    assert [int(row["episode"]) for row in rows] == list(range(80))
    for row in rows:
        assert int(row["issued_false_positive"]) == (int(row["reward"]) * (1 - int(row["oracle_success"])))
        if row["query_label"]:
            assert int(row["query_label"]) == int(row["oracle_success"]) == int(row["reward"])
        if row.get("historical_episode", ""):
            historical = rows[int(row["historical_episode"])]
            assert historical["oracle_success"] == row["historical_label"]
    return rows


def quantity(rows, key):
    return sum(int(row.get(key) or 0) for row in rows)


def queries(rows):
    return sum(bool(row.get("query_label")) + bool(row.get("historical_label")) for row in rows)


def describe(name, rows):
    ratio = f'{quantity(rows, "issued_false_positive")}/{quantity(rows, "reward")}'
    kinds = [sum(row.get("query_kind") == kind for row in rows) for kind in ("novel", "random")]
    kinds.append(sum(bool(row.get("historical_label")) for row in rows))
    print(
        name, "success", quantity(rows, "oracle_success"), "last20", quantity(rows[-20:], "oracle_success"),
        "issued FP", ratio, "queries", queries(rows), "novel/random/history", kinds, "20th/last buffer FP",
        rows[19]["buffer_false_positive"], rows[-1]["buffer_false_positive"], "1→0/0→1",
        quantity(rows, "relabeled_1_to_0"), quantity(rows, "relabeled_0_to_1"),
        "withheld", quantity(rows, "withheld_by_gate"), "upper", rows[-1].get("risk_upper"),
        "threshold", rows[-1].get("threshold"),
    )


def main():
    names = (
        "verify_relabel_19", "risk_19_final", "risk_19_a15", "risk_19_hard", "verify_relabel_23", "risk_23",
        "verify_relabel_19_start20", "risk_19_start20_final",
    )
    runs = {name: load(name) for name in names}
    for name, rows in runs.items():
        seed = name.split("_")[1] if name.startswith("risk_") else name.split("_")[2]
        reference = runs[f"verify_relabel_{seed}"]
        assert [r["position_id"] for r in rows] == [r["position_id"] for r in reference]
        describe(name, rows)

    issued = bad = unverified = 0
    for row in runs["risk_19_hard"]:
        issued += int(row["reward"])
        bad += int(row["issued_false_positive"])
        unverified += int(row["reward"] == "1" and row["query_label"] == "")
        assert bad <= unverified <= 0.05 * issued + 1e-9
        assert int(row["buffer_false_positive"]) <= 0.05 * int(row["buffer_positive"]) + 1e-9

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3))
    for name, label, color in (
        ("verify_relabel_19", "Previous", "#875c49"),
        ("risk_19_final", "Adaptive", "#295ba3"),
        ("risk_19_hard", "5% hard gate", "#50775d"),
    ):
        rows = runs[name]
        stops = (20, 40, 60, 80)
        axes[0].plot(stops, [quantity(rows[i-20:i], "oracle_success") * 5 for i in stops], label=label, color=color, marker="o")
        axes[1].plot(stops, [queries(rows[:i]) for i in stops], label=label, color=color, marker="o")
    for name, label, color in (
        ("verify_relabel_19_start20", "Previous", "#875c49"),
        ("risk_19_start20_final", "Adaptive + history audit", "#295ba3"),
    ):
        axes[2].step(range(1, 81), [int(row["buffer_false_positive"]) for row in runs[name]], color=color, label=label, where="post")
    axes[0].set_title("Task success per 20 rollouts")
    axes[0].set_ylabel("Success (%)")
    axes[0].set_ylim(-4, 104)
    axes[1].set_title("Human reviews (simulated)")
    axes[1].set_ylabel("Cumulative reviews")
    axes[2].set_title("Delayed feedback")
    axes[2].set_ylabel("False positives in replay")
    axes[2].axvline(20, color="#555555", lw=1, linestyle="--")
    for axis in axes:
        axis.set_xlabel("Training rollouts")
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=8, loc="upper left", frameon=False)
    axes[2].legend(fontsize=8, loc="best", frameon=False)
    fig.suptitle("Panda cube lift, seed 19", fontsize=14)
    fig.tight_layout()
    fig.savefig(ROOT / "risk_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
