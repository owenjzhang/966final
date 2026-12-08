"""Shared helpers for the reward ideas (1: points, 2: reward prediction error, 4: loss asymmetry).

Every variant is one call to run(): it fits the model for all 30 participants,
prints the standard row, and saves the per-participant losses
(lab/results/reward_<label>.json) and the fitted values
(lab/results/reward_fits/<label>.npz) so the report can be rebuilt without refitting.

What was decided before any result was looked at (the primary test of each idea):
  idea 1, move probability:  the current best formula plus a points column (a);
                             the sharp test is points in place of the caught/missed
                             split, same number of fitted numbers (b).
  idea 1, evidence:          one number scaling evidence with points lost, against a
                             free multiplier per kind of trial.
  idea 2, move probability:  the current best formula plus the reward prediction error.
  idea 2, evidence:          log evidence multiplier = k x reward prediction error.
  idea 4:                    the idea-2 primaries with separate weights for better-
                             and worse-than-expected outcomes.
Everything else in these scripts is a variant, and every variant run is reported.
"""

import json
import sys
import time

import numpy as np

from lab import fit, protocol

THREADS = 2
FITS = protocol.RESULTS / "reward_fits"
BASE = fit.baseline_result("position")
BASE_REFIT = fit.baseline_result("position_refit")
PAPER = fit.baseline_result("paper")
PAPER_REFIT = fit.baseline_result("paper_refit")
NOISE_FIXED = np.log(protocol.fold_values("constant_noise", "noise_sd"))   # [subject, fold]
QUICK = "--quick" in sys.argv
SUBJECTS = list(range(0, 30, 6)) if QUICK else None


def run(label, description, model, warm=None, only_warm=False, against=("paper", "position"), fixed_learner=True,
        features_fn=fit.features):
    """Fit, report, save. Skips the fit if this label was already saved (delete the files to redo)."""
    path = FITS / f"{label}.npz"
    n_numbers = model.n_params + (1 if fixed_learner else 0)   # count the noise SD too, as bayes/results.md does
    if path.exists() and not QUICK:
        z = np.load(path)
        loss, theta = z["loss"], z["theta"]
    else:
        start = time.time()
        res = fit.fit(model, features_fn=features_fn, subjects=SUBJECTS, threads=THREADS, warm=warm, only_warm=only_warm)
        loss, theta = res.loss, res.theta
        if QUICK:
            base = protocol.baselines()[against[-1]][SUBJECTS]
            c = protocol.compare(loss, base)
            print(f"[quick] {label:<28s} {loss.mean():.4f} vs {against[-1]} on the same {len(SUBJECTS)}: "
                  f"{c['mean']:+.4f} ± {c['se']:.4f}   ({time.time() - start:.0f}s)")
            return None
        np.savez(path, loss=loss, theta=theta, train_ll=res.train_ll, heldout_ll=res.heldout_ll,
                 names=np.array(model.names), seconds=time.time() - start)
    protocol.row(label, loss, n_numbers, against=against)
    protocol.save_result(f"reward_{label}", loss, n_numbers, description, names=list(model.names),
                         theta_median=np.median(np.median(theta, axis=1), axis=0).tolist())
    return loss, theta


def columns(names, fn, starts=None):
    """A columns model for the chance of moving with no base formula: log odds = sum of weight x column."""
    return fit.columns_move(fn, names, starts=starts)


def replace_split_warm(extra=0):
    """Starts for [const, slope, moved_last_time, k, ...extra] from the position fit.

    With const = (floor + after_miss) / 2 and k = (floor - after_miss) / 2 the
    narrow-catch and miss levels of the position formula are reproduced when the
    fourth column is +1 after a narrow catch and -1 after a miss.
    """
    def warm(s, f):
        floor, slope, moved, miss, log_kappa = BASE.theta[s, f]
        const, k = (floor + miss) / 2, (floor - miss) / 2
        return [[np.clip(const, -12, 12), slope, moved, np.clip(k, -12, 12)] + [0.0] * extra + [log_kappa]]
    return warm


def learner_starts(n_rule, base=BASE_REFIT, alternates=(0.0, 0.7, -0.7)):
    """Starts for [log_noise_sd, n_rule rule numbers, then the base formula's numbers].

    The base's own fit (noise SD refitted) with the rule numbers at 0, +0.7 and
    -0.7, and the rule at 0 from two other noise SDs.
    """
    def warm(s, f):
        theta = list(base.theta[s, f])            # [log_noise_sd, move..., log_kappa]
        out = [[theta[0]] + [a] * n_rule + theta[1:] for a in alternates]
        out += [[np.log(sd)] + [0.0] * n_rule + theta[1:] for sd in (6.0, 35.0)]
        return out
    return warm


def summarize(theta, names, which):
    """Per-participant medians over folds of some fitted numbers: median, quartiles, how many positive."""
    per_subject = np.median(theta, axis=1)
    out = {}
    for name in which:
        v = per_subject[:, list(names).index(name)]
        out[name] = dict(median=float(np.median(v)), q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)),
                         positive=int((v > 0).sum()), negative=int((v < 0).sum()),
                         at_bound=int((np.abs(theta[:, :, list(names).index(name)]) > 11.99).sum()))
    return out
