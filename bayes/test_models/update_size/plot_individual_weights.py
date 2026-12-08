"""Plot participant-specific cross-validated likelihood powers and held-out gains."""

import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".work" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / ".work"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    with (HERE / "free_ab/participant_estimates.csv").open() as stream:
        people = list(csv.DictReader(stream))
    with np.load(HERE / "free_ab/heldout.npz") as data:
        assert [p["id"] for p in people] == data["subjects"].tolist()
        gain = (data["free"] - data["blind"]).mean(axis=(1, 2))
    fig, (weights, losses) = plt.subplots(
        1, 2, figsize=(9, 8.5), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
    idx = np.arange(len(people))
    for key, name, offset, color in (("A", "After overshooting", -.13, "#8e3e75"),
                                     ("B", "After undershooting", .13, "#137c81")):
        values = np.array([[float(p[f"{key}_{q}"]) for p in people]
                           for q in ("q25", "median", "q75")])
        weights.hlines(idx + offset, values[0], values[2], color=color, linewidth=1.3)
        weights.scatter(values[1], idx + offset, s=16, color=color, label=name, zorder=3)
    weights.set_xscale("log")
    weights.set_xticks([.001, .01, .1, 1, 10, 100, 1000])
    weights.set_xticklabels([".001", ".01", ".1", "1", "10", "100", "1,000"])
    weights.axvline(1, ls="--", color="#535353", lw=1)
    weights.set_xlabel("Likelihood exponent (log scale)")
    weights.set_yticks(idx, [str(i + 1) for i in idx])
    weights.set_ylabel("Participant in estimates file")
    weights.invert_yaxis()
    weights.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2,
                   fontsize=9, frameon=False, borderaxespad=0)
    losses.axvline(0, color="#535353", lw=1)
    losses.barh(idx, gain, color=np.where(gain > 0, "#137c81", "#c4977a"), height=.56)
    losses.set_xlabel("Held-out gain over one fitted weight\n(nats per response)")
    losses.set_title("Does a second weight help?", fontsize=11, loc="left")
    for ax in (weights, losses):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.grid(axis="y", alpha=.12)
        ax.set_axisbelow(True)
    fig.suptitle("Each participant’s fitted evidence weights after a miss", x=.085,
                 y=.985, ha="left", fontsize=16, weight="bold")
    fig.text(.085, .944, "Dots show medians across training folds. Lines show the middle half of fitted values.",
             fontsize=10)
    fig.subplots_adjust(top=.875, bottom=.09, left=.09, right=.98, wspace=.09)
    fig.savefig(HERE / "individual_weights.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
