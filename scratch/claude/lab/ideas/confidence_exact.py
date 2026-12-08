"""Idea 6, exact check with the engine: confidence powers by size of surprise, on a small grid.

Run from scratch/claude:  python3 -m lab.ideas.confidence_exact

The bell-curve learner used in confidence_models.py stops matching the engine
once a belief gets wider than about 45 degrees, which is where a free
confidence rule tends to go. This repeats the test with the engine's own grid
learner, which is exact for confidence powers that differ between up to 8
kinds of trial. The kinds here are four levels of surprise, from the plain
constant_noise learner of that participant and fold:

    |z| under 0.5, 0.5 to 1.2, 1.2 to 2, over 2

and the power of a kind is exp(level + slope * (its typical |z| - 0.8)), the
same rule as P1. Settings searched for every participant and fold:

    noise SD   constant_noise's fitted value times 0.7, 1, 1.5 or 2.2 (capped at 60)
    level      -0.7, 0 or +0.7  (power 0.5, 1 or 2 at typical surprise)
    slope      -0.6, -0.3, 0, +0.3 or +0.6

The move formula is the current best one, started from its saved fit. The
setting with the best training likelihood is kept. The comparison is with the
best setting among those with level 0 and slope 0 (noise SD only), so both
sides search the same noise SDs.
"""

import itertools
import time

import numpy as np

from lab import exact, fit, protocol

THREADS = 2
EDGES = np.array([0.5, 1.2, 2.0])
FACTORS = (0.7, 1.0, 1.5, 2.2)
LEVELS = (-0.7, 0.0, 0.7)
SLOPES = (-0.6, -0.3, 0.0, 0.3, 0.6)
BASE = fit.baseline_result("position")
MODEL = fit.compose(fit.position_move())


def kinds(s, f):
    """Each trial's level of surprise, 0 to 3, from the plain learner: [block, trial]."""
    q = exact.cached()
    d = protocol.data()
    z = np.abs(protocol.circ_diff(d.obs[s], q["pred_mean"][s, f]) / q["pred_sd"][s, f])
    return np.searchsorted(EDGES, z, side="right").astype(np.uint8), z


def one_subject(s):
    d = protocol.data()
    noise0 = protocol.fold_values("constant_noise", "noise_sd")[s]
    out = []
    for f in range(protocol.N_FOLDS):
        cond, z = kinds(s, f)
        typical = np.array([z[cond == k].mean() if (cond == k).any() else 0.0 for k in range(4)])
        rows = []
        for factor, level, slope in itertools.product(FACTORS, LEVELS, SLOPES):
            noise = min(noise0[f] * factor, 60.0)
            powers = np.clip(np.exp(level + slope * (typical - 0.8)), 1 / 8, 8.0)
            plain = level == 0.0 and slope == 0.0
            ideal = exact.engine_ideal(d.obs[s], noise, None if plain else cond, powers=() if plain else tuple(powers))
            feat = fit.features_with(s, {"ideal": ideal})
            theta, train, heldout = fit.fit_fold(MODEL, feat, f, [BASE.theta[s, f]], only_extra=True)
            rows.append((factor, level, slope, train, heldout.sum()))
        out.append(rows)
    return np.array(out)       # [fold, setting, 5]


def main():
    from joblib import Parallel, delayed
    start = time.time()
    done = np.array(Parallel(n_jobs=THREADS)(delayed(one_subject)(s) for s in range(30)))   # [subject, fold, setting, 5]
    np.save(protocol.CACHE / "confidence_exact_grid.npy", done)
    factor, level, slope, train, held = (done[..., k] for k in range(5))
    n = protocol.N_RESP * protocol.N_BLOCKS

    def pick(mask):
        t = np.where(mask, train, -np.inf)
        best = t.argmax(axis=2)
        s, f = np.meshgrid(np.arange(30), np.arange(protocol.N_FOLDS), indexing="ij")
        return -held[s, f, best].sum(axis=1) / n, best

    plain = (level == 0) & (slope == 0)
    loss_plain, _ = pick(plain)
    loss_slope, best_slope = pick(level == 0)
    loss_full, best_full = pick(np.ones_like(plain, bool))
    s, f = np.meshgrid(np.arange(30), np.arange(protocol.N_FOLDS), indexing="ij")
    print(f"{time.time() - start:.0f} s")
    protocol.row("exact: noise SD only (same grid)", loss_plain, 5, against=("paper", "position"))
    for name, loss, best, n_par in (("exact: + slope (level fixed at 0)", loss_slope, best_slope, 6),
                                    ("exact: + level and slope", loss_full, best_full, 7)):
        c = protocol.compare(loss, loss_plain)
        chosen = slope[s, f, best]
        per = np.median(chosen, axis=1)
        print(f"{name:<40s} {loss.mean():.4f}  vs noise SD only: {c['mean']:+.4f} ± {c['se']:.4f} "
              f"({c['better']}/{c['worse']}, p={c['wilcoxon_p']:.3f}); chosen slope below/zero/above 0 in "
              f"{(chosen < 0).sum()}/{(chosen == 0).sum()}/{(chosen > 0).sum()} folds; participants' median slope "
              f"below/zero/above 0: {(per < 0).sum()}/{(per == 0).sum()}/{(per > 0).sum()}")
        protocol.save_result("confidence_exact_" + ("slope" if n_par == 6 else "level_slope"), loss, n_par,
                             "Engine-exact check: confidence power by four levels of surprise, small grid; "
                             + name, vs_noise_only=c, loss_noise_only=float(loss_plain.mean()),
                             folds_slope_below_zero_above=[int((chosen < 0).sum()), int((chosen == 0).sum()),
                                                           int((chosen > 0).sum())])


if __name__ == "__main__":
    main()
