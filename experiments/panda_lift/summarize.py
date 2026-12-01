import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).parent
ARMS = ("oracle", "vlm")
METRICS = (
    ("oracle_success", "True success", "#286867"),
    ("vlm_success", "VLM declares success", "#2756a5"),
    ("false_positive", "False-positive success", "#a33f30"),
)


def read(name):
    with (ROOT / name).open(newline="") as file:
        return list(csv.DictReader(file))


def count(rows, key):
    return sum(int(row[key]) for row in rows)


def main():
    runs = {arm: read(f"{arm}_19.csv") for arm in ARMS}
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    for axis, arm in zip(axes, ARMS):
        rows = runs[arm]
        assert [int(row["episode"]) for row in rows] == list(range(80))
        reward_key = "oracle_success" if arm == "oracle" else "vlm_success"
        assert all(row["reward"] == row[reward_key] for row in rows)
        rollout_columns = ["oracle_success", "vlm_success", "false_positive", "dropped", "partial_lift"]
        windows = [rows[i : i + 20] for i in range(0, 80, 20)]
        for i, window in enumerate(windows):
            print(arm, f"{i * 20 + 1}-{(i + 1) * 20}", {key: count(window, key) for key in rollout_columns})
        evaluations = read(f"{arm}_19_eval.csv")
        assert len(evaluations) == 15
        for i in range(0, len(evaluations), 3):
            block = evaluations[i : i + 3]
            print(arm, "eval after", block[0]["episode"], {key: count(block, key) for key in rollout_columns})

        for key, label, color in METRICS:
            axis.plot([20, 40, 60, 80], [count(w, key) * 5 for w in windows], color=color, label=label, marker="o")
        axis.set_title("MuJoCo reward" if arm == "oracle" else "Frozen TOPReward")
        axis.set_xlabel("End of 20-episode block")
        axis.set_xticks([20, 40, 60, 80])
        axis.set_ylim(-4, 104)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["right", "top"]].set_visible(False)

    match_fields = ("position_id", "oracle_success", "dropped", "partial_lift", "final_lift_cm")
    for first, second in zip(runs["oracle"][:12], runs["vlm"][:12]):
        assert all(first[field] == second[field] for field in match_fields), (first, second)
    check_disagreements = sum(a["vlm_success"] != b["vlm_success"] for a, b in zip(runs["oracle"][:12], runs["vlm"][:12]))
    print("VLM verdict disagreements over 12 matched warmup outcomes", check_disagreements)
    axes[0].set_ylabel("Training rollouts (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=3, frameon=False)
    figure.suptitle("Panda cube lift pilot", fontsize=15, y=0.98)
    figure.subplots_adjust(top=0.75, bottom=0.14, left=0.1, right=0.97, wspace=0.22)
    figure.savefig(ROOT / "learning_curves.png", dpi=180)


if __name__ == "__main__":
    main()
