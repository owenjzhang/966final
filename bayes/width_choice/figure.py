"""Two pictures of the width models, for the 18 participants who change width regularly.

Left: how often the large paddle is chosen next, by the size of the last error
and the paddle in use, against the held-out predictions of the belief model
with no reward term. Right: held-out log loss of the main models.

Run:  uv run --with numpy --with scipy --with matplotlib python bayes/width_choice/figure.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import load_data

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, SECOND, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def binned(values, cur, err, who, width, edges):
    """Mean over participants (and its s.e.m.) of `values` per error bin, for trials with this paddle."""
    mean, sem = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        per = []
        for s in np.flatnonzero(who):
            m = (cur[s] == width) & (err[s] >= lo) & (err[s] < hi)
            if m.sum() >= 5:
                per.append(values[s][m].mean())
        per = np.array(per)
        mean.append(per.mean())
        sem.append(per.std(ddof=1) / np.sqrt(per.size))
    return np.array(mean), np.array(sem)


def main():
    data = load_data()
    results = json.loads((HERE / "results.json").read_text())
    preds = np.load(HERE / "heldout_predictions.npz")
    who = np.array(results["regular_switcher"])
    nxt, cur, err = data["large"][:, :, 1:], data["large"][:, :, :-1], np.abs(data["pe"][:, :, :-1])
    edges = np.arange(0, 91, 10)
    x = (edges[:-1] + edges[1:]) / 2

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": SECOND,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.2, 1]}, facecolor=SURFACE)
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
        a.tick_params(length=0, labelcolor=SECOND)

    for width, colour, label, edge in ((0, BLUE, "small paddle in use", 30), (1, ORANGE, "large paddle in use", 60)):
        obs, sem = binned(nxt, cur, err, who, width, edges)
        model, _ = binned(preds["bayes"], cur, err, who, width, edges)
        ax.plot(x, model, color=colour, lw=2, zorder=2)
        ax.errorbar(x, obs, yerr=sem, fmt="o", ms=6.5, color=colour, mec=SURFACE, mew=1.5, elinewidth=1.2, zorder=3)
        ax.axvline(edge, color=colour, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(edge + 1.5, 0.02 if width == 0 else 0.30, f"edge of the\n{label.split()[0]} paddle", color=SECOND, fontsize=8.5, va="bottom")
        ax.text(3, 0.90 if width == 1 else 0.17, label, color=SECOND, ha="left", fontsize=9.5, fontweight="bold")
    ax.plot([], [], "o", color=MUTED, ms=6.5, label="participants (mean ± s.e.m.)")
    ax.plot([], [], color=MUTED, lw=2, label="belief model with no reward term, held-out blocks")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.16), fontsize=9, labelcolor=SECOND, ncol=1)
    ax.set_xlim(0, 90); ax.set_ylim(0, 1.04)
    ax.set_xticks(edges[::1]); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("size of the last error (degrees between beam and paddle centre)")
    ax.set_ylabel("share choosing the large paddle next")
    ax.set_title("No jump where a catch turns into a miss", loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)

    rows = [("repeat-the-width tendency only", "stick"), ("reward learner, width used", "q_chosen"),
            ("reward learner, both widths", "q_fictive"), ("ideal observer of the beams", "ideal_observer_stick"),
            ("last error only, no belief", "last_error"), ("belief from own errors (Bayes)", "bayes"),
            ("Bayes + extra push after a miss", "bayes_miss_step")]
    vals = [np.array(results["models"][k]["per_participant"])[who] for _, k in rows]
    means = [v.mean() for v in vals]
    ys = np.arange(len(rows))[::-1]
    bx.hlines(ys, 0.29, means, color=GRID, lw=1)
    bx.plot(means, ys, "o", color=BLUE, ms=8, mec=SURFACE, mew=1.5)
    for y, m in zip(ys, means):
        bx.text(m + 0.004, y, f"{m:.3f}", va="center", color=INK, fontsize=9.5)
    bx.set_yticks(ys); bx.set_yticklabels([r[0] for r in rows], color=INK)
    bx.set_xlim(0.29, 0.415); bx.set_ylim(-0.6, len(rows) - 0.4)
    bx.xaxis.grid(True, color=GRID, lw=0.8); bx.set_axisbelow(True); bx.spines["left"].set_visible(False)
    bx.set_xlabel("held-out log loss, nats per choice (lower is better)")
    bx.set_title("A reward term adds almost nothing", loc="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.suptitle("Choosing the paddle width: 18 participants who change it regularly", x=0.012, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "width_models.png", dpi=170, facecolor=SURFACE)
    print("wrote width_models.png")


if __name__ == "__main__":
    main()
