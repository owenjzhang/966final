"""Idea 7: what the paddle-width choices look like, before any model.

Run from scratch/claude:  python3 -m lab.ideas.width_describe

Everything is about the width chosen for trial t + 1 (the scored response), given what
happened on trial t. "Both-paddle participants" used each width on 20 to 80% of trials.
"""

import numpy as np
from scipy import stats

from lab import exact, protocol
from lab.ideas import width_features

d = protocol.data()
S, B, T = d.obs.shape
wide = (d.width > 90).astype(float)                      # [subject, block, trial]
caught = d.hit.astype(float)
prev_w, next_w = wide[:, :, :-1], wide[:, :, 1:]          # width on trial t, and on t + 1
miss = 1 - caught[:, :, :-1]
switch = (prev_w != next_w).astype(float)
change = protocol.circ_diff(d.paddle[:, :, 1:], d.paddle[:, :, :-1])
moved = (np.abs(change) > 1e-9).astype(float)
cache = width_features.cached()

share = wide.mean(axis=(1, 2))
BOTH = (share >= 0.2) & (share <= 0.8)


def mean_se(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), x.std(ddof=1) / np.sqrt(x.size), x.size


def paired(a, b, label, unit="points"):
    """Within-participant difference a - b over participants where both exist."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    diff = (a - b)[ok]
    scale, digits = (100, 1) if unit == "points" else (1, 3)
    p = stats.wilcoxon(diff).pvalue if diff.size > 5 and np.any(diff != 0) else float("nan")
    print(f"  {label}: {scale * a[ok].mean():.{digits}f} vs {scale * b[ok].mean():.{digits}f}; difference {scale * diff.mean():+.{digits}f} ± "
          f"{scale * diff.std(ddof=1) / np.sqrt(diff.size):.{digits}f} {unit}, higher for {(diff > 0).sum()} of {diff.size}, p = {p:.4f}")
    return diff


def rate(mask, values, min_n=8):
    """Per-participant mean of values where mask holds (nan if fewer than min_n cases)."""
    out = np.full(S, np.nan)
    for s in range(S):
        m = mask[s] > 0.5
        if m.sum() >= min_n:
            out[s] = values[s][m].mean()
    return out


print("== How often each width is used")
print(f"  wide paddle overall: {wide.mean():.1%} of trials; per participant: min {share.min():.1%}, quartiles "
      f"{np.quantile(share, .25):.1%} / {np.median(share):.1%} / {np.quantile(share, .75):.1%}, max {share.max():.1%}")
print(f"  both-paddle participants (each width on 20-80% of trials): {BOTH.sum()} of {S}; "
      f"under 5% wide: {(share < .05).sum()}, over 95% wide: {(share > .95).sum()}, "
      f"5-20% wide: {((share >= .05) & (share < .2)).sum()}, 80-95% wide: {((share > .8) & (share <= .95)).sum()}")
print("  share wide, sorted:", " ".join(f"{x:.0%}" for x in np.sort(share)))

print("\n== How sticky the width is")
sw = switch.mean(axis=(1, 2))
print(f"  width changes on {switch.mean():.1%} of responses overall; per participant median {np.median(sw):.1%} "
      f"(quartiles {np.quantile(sw, .25):.1%} to {np.quantile(sw, .75):.1%}; both-paddle group median {np.median(sw[BOTH]):.1%})")
print(f"  for comparison, the paddle's location changes on {moved.mean():.1%} of responses")
runs = []
for s in range(S):
    for b in range(B):
        w = wide[s, b]
        edges = np.flatnonzero(np.diff(w) != 0)
        runs += list(np.diff(np.concatenate([[-1], edges, [T - 1]])))
print(f"  runs of the same width: median {np.median(runs):.0f} trials, mean {np.mean(runs):.1f}; "
      f"blocks with no width change at all: {np.mean([np.ptp(wide[s, b]) == 0 for s in range(S) for b in range(B)]):.1%}")
print(f"  a width change comes with a location change {moved[switch > 0].mean():.1%} of the time "
      f"(location changes on {moved[switch == 0].mean():.1%} of responses without a width change)")

print("\n== Does the last outcome change the next width? (both-paddle participants, within participant)")
for label, group in (("both-paddle participants", BOTH), ("all participants with enough cases", np.ones(S, bool))):
    print(f" {label}:")
    g = lambda x: np.where(group, x, np.nan)
    a = paired(g(rate((prev_w == 0) & (miss == 1), next_w)), g(rate((prev_w == 0) & (miss == 0), next_w)),
               "narrow paddle: switch to wide after a miss vs after a catch")
    b_ = paired(g(rate((prev_w == 1) & (miss == 0), 1 - next_w)), g(rate((prev_w == 1) & (miss == 1), 1 - next_w)),
                "wide paddle: switch to narrow after a catch vs after a miss")
print(" pooled over the both-paddle participants' responses:")
for w_, name in ((0, "narrow"), (1, "wide")):
    for m_, out in ((0, "catch"), (1, "miss")):
        sel = (prev_w == w_) & (miss == m_) & BOTH[:, None, None]
        print(f"   after a {out} with the {name} paddle: {sel.sum():6d} responses, next paddle wide {next_w[sel].mean():.1%}")

print("\n== Does it last? Switches to wide from the narrow paddle, by the outcome one trial further back (both-paddle group)")
n0 = (prev_w[:, :, 1:] == 0); m0 = miss[:, :, 1:]; m1 = miss[:, :, :-1]; nw = next_w[:, :, 1:]
paired(np.where(BOTH, rate(n0 & (m0 == 0) & (m1 == 1), nw), np.nan), np.where(BOTH, rate(n0 & (m0 == 0) & (m1 == 0), nw), np.nan),
       "narrow, beam t caught: switch to wide when t-1 was missed vs caught")
paired(np.where(BOTH, rate(n0 & (m0 == 1) & (m1 == 1), nw), np.nan), np.where(BOTH, rate(n0 & (m0 == 1) & (m1 == 0), nw), np.nan),
       "narrow, beam t missed: switch to wide when t-1 was also missed vs caught")
w0 = (prev_w[:, :, 1:] == 1)
paired(np.where(BOTH, rate(w0 & (m0 == 0) & (m1 == 0), 1 - nw), np.nan), np.where(BOTH, rate(w0 & (m0 == 0) & (m1 == 1), 1 - nw), np.nan),
       "wide, beam t caught: switch to narrow when t-1 was caught vs missed")

print("\n== Is the width related to how noisy things really are, and to what the main learner believes?")
hi = cache["true_high"]
paired(rate(hi == 1, wide), rate(hi == 0, wide), "wide paddle used when the hidden noise is high vs low (all)")
paired(np.where(BOTH, rate(hi == 1, wide), np.nan), np.where(BOTH, rate(hi == 0, wide), np.nan),
       "the same, both-paddle participants")
ideal_next = cache["main_ideal_wide"][:, :, :-1]
paired(np.where(BOTH, rate(ideal_next == 1, next_w), np.nan), np.where(BOTH, rate(ideal_next == 0, next_w), np.nan),
       "wide chosen when the main learner's best paddle is wide vs narrow (both-paddle)")
print(f"  the main learner's best paddle is wide on {cache['main_ideal_wide'].mean():.1%} of trials; participants agree with it on "
      f"{(ideal_next == next_w).mean():.1%} of responses (both-paddle group {(ideal_next == next_w)[BOTH].mean():.1%}); "
      f"it changes its best paddle on {np.mean(np.diff(cache['main_ideal_wide'], axis=2) != 0):.1%} of trials")
corr = [np.corrcoef(cache["main_p_high"][s, :, :-1].ravel(), next_w[s].ravel())[0, 1] for s in np.flatnonzero(BOTH)]
print(f"  correlation between the main learner's probability of high noise and the next width, per both-paddle participant: "
      f"median {np.median(corr):.2f}, range {min(corr):.2f} to {max(corr):.2f}, positive for {(np.array(corr) > 0).sum()} of {len(corr)}")

print("\n== Is the chosen width related to how far the paddle then moves? (responses where it moved, both-paddle group)")
e = np.abs(protocol.circ_diff(d.obs, d.paddle))[:, :, :-1]
toward = change * np.sign(protocol.circ_diff(d.obs, d.paddle)[:, :, :-1])
frac = np.where(e > 1, toward / np.maximum(e, 1), np.nan)
for lo, hi_ in ((10, 30), (30, 60), (60, 180)):
    sel = (moved > 0) & (e >= lo) & (e < hi_) & ~np.isnan(frac)
    med = lambda w_: np.array([np.median(frac[s][sel[s] & (prev_w[s] == w_)]) if (sel[s] & (prev_w[s] == w_)).sum() >= 8 else np.nan for s in range(S)])
    paired(np.where(BOTH, med(0), np.nan), np.where(BOTH, med(1), np.nan),
           f"errors of {lo} to {hi_} degrees: share of the error corrected, narrow vs wide paddle", unit="(share of the error)")
np.save(protocol.RESULTS / "width_both_paddle_mask.npy", BOTH)
