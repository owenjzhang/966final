"""Idea 7: the paired comparisons, fitted weights and binned rates quoted in results/idea_7.md.

Run from scratch/claude after width_models:  python3 -m lab.ideas.width_summary
"""

import json

import numpy as np

from lab import protocol

rec = json.loads((protocol.RESULTS / "idea_7_width_results.json").read_text())
M = rec["models"]
both = np.array(rec["both_paddle"])
rest = ~both
L = lambda name: np.array(M[name]["losses"])
STICKY = "stickiness (a switch rate per width)"
CELLS = "width x outcome (four cells)"


def versus(a, b, mask=both):
    c = protocol.compare(L(a)[mask], L(b)[mask])
    return f"{c['mean']:+.4f} ± {c['se']:.4f} ({c['better']}/{c['worse']}, p={c['wilcoxon_p']:.4f})"


print("== Paired comparisons, both-paddle participants (first minus second; negative = first is better)")
pairs = [
    ("stickiness + last outcome (missed)", STICKY),
    (CELLS, "stickiness + last outcome (missed)"),
    ("stickiness + points received", "stickiness + last outcome (missed)"),
    ("four cells + reward prediction error", CELLS),
    ("four cells + learner's surprise", CELLS),
    ("four cells + size of the error", CELLS),
    ("four cells + error relative to the paddle", CELLS),
    ("four cells + beam's distance from the learner's prediction", CELLS),
    ("four cells + what the other paddle would have earned", CELLS),
    ("four cells + error + what the other paddle would have earned", "four cells + size of the error"),
    ("four cells + main learner's gain from wide", CELLS),
    ("four cells + main learner's spread of prediction", CELLS),
    ("four cells + main learner's chance of high noise", CELLS),
    ("four cells + the hidden noise level (not knowable)", CELLS),
    ("four cells + outcomes of the three trials before", CELLS),
    ("four cells + recent misses (half-life 2)", CELLS),
    ("four cells + recent misses (half-life 5)", CELLS),
    ("four cells + recent misses (half-life 10)", CELLS),
    ("four cells + recent points (half-life 5)", CELLS),
    ("four cells + recent widths (half-life 5)", CELLS),
    ("four cells + error relative to the paddle", "stickiness + error relative to the paddle"),
    ("four cells + size of the error", "stickiness + size of the error"),
    ("four cells + learner's surprise", "four cells + size of the error"),
    ("four cells + error relative to the paddle", "four cells + size of the error"),
    ("four cells + beam's distance from the learner's prediction", "four cells + error relative to the paddle"),
    ("four cells + size of the error + main learner's gain", "four cells + size of the error"),
    ("four cells + size of the error + main learner's gain", "four cells + main learner's gain from wide"),
    ("four cells + error + gain + recent misses + recent widths", "four cells + size of the error + main learner's gain"),
    ("everything", "four cells + error + gain + recent misses + recent widths"),
    ("authors' rule (move chance, then best or previous width)", STICKY),
    ("authors' rule (move chance, then best or previous width)", "stickiness + last outcome (missed)"),
    ("main learner's best width, with an error rate", "base rate"),
    ("main learner's gain from wide alone (no stickiness)", "base rate"),
    ("stickiness + main learner's gain from wide", "stickiness + last outcome (missed)"),
]
for a, b in pairs:
    print(f"  {a}\n      vs {b}: {versus(a, b)}")

print("\n== All 30 participants")
for name in ("base rate", "same as last time, one switch rate", STICKY, "authors' rule (move chance, then best or previous width)",
             "stickiness + last outcome (missed)", CELLS, "four cells + size of the error",
             "four cells + main learner's gain from wide", "four cells + size of the error + main learner's gain",
             "four cells + error + gain + recent misses + recent widths", "everything"):
    everyone = np.ones(both.size, bool)
    print(f"  {name:<58s} {L(name).mean():.4f} ± {L(name).std(ddof=1) / np.sqrt(L(name).size):.4f}   vs stickiness {versus(name, STICKY, everyone)}")
print("\n== Both-paddle participants: standard error of each model's own mean")
for name in ("base rate", STICKY, CELLS, "four cells + size of the error + main learner's gain", "everything"):
    x = L(name)[both]
    print(f"  {name:<58s} {x.mean():.4f} ± {x.std(ddof=1) / np.sqrt(x.size):.4f}")

print("\n== The other 9 participants (one width on under 20% of trials): losses")
for name in ("base rate", STICKY, "stickiness + last outcome (missed)", CELLS, "four cells + size of the error",
             "four cells + size of the error + main learner's gain"):
    print(f"  {name:<58s} {L(name)[rest].mean():.4f}   vs stickiness {versus(name, STICKY, rest)}   worst participant {(L(name) - L(STICKY))[rest].max():+.3f}")

print("\n== Fitted weights (mean over a participant's folds), both-paddle participants")


def weights(name):
    th = np.array(M[name]["theta"]).mean(axis=1)          # [subject, parameter]
    return dict(zip(M[name]["names"], th.T))


def show(name, keys):
    w = weights(name)
    print(f"  {name}")
    for k in keys:
        x = w[k][both]
        print(f"      {k:<14s} median {np.median(x):+.2f}, quartiles {np.quantile(x, .25):+.2f} to {np.quantile(x, .75):+.2f}, "
              f"positive for {(x > 0).sum()} of {x.size}, at a limit of 12 for {(np.abs(x) > 11.99).sum()}")


show("stickiness (a switch rate per width)", ["const", "prev_wide"])
show("stickiness + last outcome (missed)", ["const", "prev_wide", "missed"])
show(CELLS, ["const", "prev_wide", "missed", "missed_x_wide"])
show("four cells + size of the error", ["missed", "error"])
show("four cells + error relative to the paddle", ["missed", "rel_error"])
show("four cells + learner's surprise", ["missed", "surprise"])
show("four cells + reward prediction error", ["missed", "rpe"])
show("four cells + main learner's gain from wide", ["missed", "gain_wide"])
show("four cells + size of the error + main learner's gain", ["missed", "error", "gain_wide"])
show("four cells + outcomes of the three trials before", ["missed", "missed_lag1", "missed_lag2", "missed_lag3"])
show("four cells + recent widths (half-life 5)", ["wide_avg5"])
show("four cells + error + gain + recent misses + recent widths", ["missed", "error", "gain_wide", "miss_avg5", "wide_avg5"])

# What the four-cell weights mean as chances, for the median participant
w = weights(CELLS)
p = lambda x: 1 / (1 + np.exp(-x))
c, pw, m, mx = (w[k][both] for k in ("const", "prev_wide", "missed", "missed_x_wide"))
print("\n== Four cells as chances of choosing wide next (median over both-paddle participants)")
print(f"  narrow, caught {np.median(p(c)):.1%}; narrow, missed {np.median(p(c + m)):.1%}; "
      f"wide, caught {np.median(p(c + pw)):.1%}; wide, missed {np.median(p(c + pw + m + mx)):.1%}")

# Binned rates: how the chance of switching depends on where the beam landed
d = protocol.data()
wide = (d.width > 90).astype(float)
prev_w, next_w = wide[:, :, :-1], wide[:, :, 1:]
e = np.abs(protocol.circ_diff(d.obs, d.paddle))[:, :, :-1]
print("\n== Switching by where the beam landed (mean over both-paddle participants with at least 8 cases in the bin)")
for label, w_, flip, edges in (("narrow paddle (edge at 30): share switching to wide", 0, False, [0, 10, 20, 30, 40, 50, 60, 90, 180]),
                               ("wide paddle (edge at 60): share switching to narrow", 1, True, [0, 10, 20, 30, 40, 50, 60, 75, 180])):
    print(f"  {label}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        vals = []
        for s in np.flatnonzero(both):
            sel = (prev_w[s] == w_) & (e[s] >= lo) & (e[s] < hi)
            if sel.sum() >= 8:
                y = next_w[s][sel]
                vals.append((1 - y).mean() if flip else y.mean())
        if vals:
            print(f"      error {lo:>3d} to {hi:<3d}: {100 * np.mean(vals):5.1f}% ± {100 * np.std(vals, ddof=1) / np.sqrt(len(vals)):.1f} ({len(vals)} participants)")
