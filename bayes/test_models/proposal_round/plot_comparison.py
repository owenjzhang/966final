"""Plot participant-level score gains and their paired 95% t intervals."""

import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".work" / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


LABELS = {
    "policy_switch": "Persistent movement policies",
    "explore_after_loss": "Exploration after a loss",
    "regret_policy": "Minimum corrective movement",
    "local_edge_policy": "Discrete revision after a miss",
    "credit_assignment": "Blame paddle width or location",
    "failure_reset": "Reset belief after failure",
    "reward_trace": "Reinforce rewarding locations",
    "stay_memory": "Discount evidence after staying",
    "boundary_encoding": "Distort evidence near the edge",
    "evidence_threshold": "Accumulate directional evidence",
}


def main():
    with (HERE / "comparison.csv").open() as source:
        rows = list(csv.DictReader(source))
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 5.7), sharey=True)
    for axis, prefix, title, color in zip(
        axes, ("baseline", "rival"), ("Against the authors’ model", "Against the mechanism-specific rival"),
        ("#235c84", "#92601f"),
    ):
        for i, row in enumerate(rows):
            gain, low, high = (float(row[f"{prefix}_{k}"]) for k in ("gain", "ci_low", "ci_high"))
            axis.errorbar(gain, i, xerr=[[gain - low], [high - gain]], fmt="o",
                          markersize=5, color=color, elinewidth=1.4, capsize=2.5)
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
        axis.axvline(0, color="#606060", lw=1.1)
        axis.grid(axis="x", linewidth=.5, color="#d8d8d8")
        axis.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            axis.spines[spine].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.set_xlabel("Gain in nats per response", labelpad=8)
    axes[0].set_xlim(-.008, .141)
    axes[0].xaxis.set_major_locator(MultipleLocator(.03))
    axes[1].set_xlim(-.023, .025)
    axes[1].xaxis.set_major_locator(MultipleLocator(.01))
    axes[0].set_yticks(range(len(rows)), labels=[LABELS[row["model"]] for row in rows])
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.24, right=.98, top=.9, bottom=.19, wspace=.13)
    fig.text(.24, .045, "Positive values favor the proposed model. Bars are paired 95% intervals across 30 participants.\n"
             "Panels use different horizontal scales. Each model’s rival is listed in the report.",
             fontsize=9, color="#454545")
    fig.savefig(HERE / "comparison.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
