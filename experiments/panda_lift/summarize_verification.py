import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).parent
ARMS = {
    "oracle_19": ("MuJoCo truth", "#446861", "-"),
    "vlm_19": ("Frozen VLM", "#8a493a", "-"),
    "verify_19_start80": ("Positive anchors", "#765296", "-"),
    "verify_19": ("Verification", "#95712b", "--"),
    "verify_relabel_19": ("Verification + relabel", "#2b5baf", ":"),
}


def read(name):
    with (ROOT / name).open(newline="") as file:
        return list(csv.DictReader(file))


def totals(rows):
    return tuple(sum(int(row[key]) for row in rows) for key in ("oracle_success", "reward", "issued_false_positive"))


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    reference_positions = [row["position_id"] for row in read("vlm_19.csv")]
    for arm, (label, color, linestyle) in ARMS.items():
        rows = read(f"{arm}.csv")
        assert len(rows) == 80
        assert [row["position_id"] for row in rows] == reference_positions
        for row in rows:
            fp = int(row["reward"] == "1" and row["oracle_success"] == "0")
            assert int(row.get("issued_false_positive", fp)) == fp
            row["issued_false_positive"] = fp
            confirmed = row.get("query_label", "")
            if confirmed:
                assert row["reward"] == confirmed == row["oracle_success"]
        windows = [rows[i : i + 20] for i in range(0, 80, 20)]
        evaluations = read(f"{arm}_eval.csv")[-3:]
        assert len(evaluations) == 3
        query_count = sum(row.get("query_label", "") != "" for row in rows)
        end_fp = rows[-1].get("buffer_false_positive", totals(rows)[2])
        revoked = sum(int(row.get("relabeled_1_to_0", 0)) for row in rows)
        restored = sum(int(row.get("relabeled_0_to_1", 0)) for row in rows)
        print(f"{arm} true/issued/false per block: {[totals(window) for window in windows]}")
        print(
            "All", totals(rows), "queries", query_count, "final buffer false positives", end_fp,
            "revoked/restored", (revoked, restored), "separate evaluation rollouts at end",
            sum(int(row["oracle_success"]) for row in evaluations),
        )
        for axis, metric in zip(axes, (0, 2)):
            axis.plot(
                [20, 40, 60, 80], [5 * totals(w)[metric] for w in windows],
                color=color, linestyle=linestyle, label=label, marker="o",
            )
    axes[0].set_title("True task success")
    axes[1].set_title("False positives sent to replay")
    axes[0].set_ylabel("Training rollouts (%)")
    for axis in axes:
        axis.set_xlabel("End of 20-episode block")
        axis.set_xticks([20, 40, 60, 80])
        axis.set_ylim(-4, 104)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["right", "top"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.81, bottom=0.16, left=0.1, right=0.97, wspace=0.18)
    fig.savefig(ROOT / "verification_curves.png", dpi=180)


if __name__ == "__main__":
    main()
