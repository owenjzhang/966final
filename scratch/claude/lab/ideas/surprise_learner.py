"""Idea 3, learner side: is a surprising beam given more (or less) weight when the belief is updated?

Run from scratch/claude:  python3 -m lab.ideas.surprise_learner            (about 3 minutes, 2 processes)
                          python3 -m lab.ideas.surprise_learner --quick

The bell-curve learner multiplies each beam's evidence by exp(k * s), where s
is how surprising the beam was to the learner itself: either its surprise
(minus log density, minus log 360, so 0 = as surprising as under a flat
belief) or the beam's distance from the learner's expectation in units of its
spread. k = 0 is the plain learner; k > 0 means surprising beams move the
belief more (a belief in jumps); k < 0 means they are discounted (treated as
outliers). The noise SD is refitted, so compare with the `_refit` baselines.

Decided before looking: primary is the surprise version with the current
best move formula (label idea3_evidence_by_surprise).
"""

import sys

import numpy as np

from lab import fit, protocol

QUICK = "--quick" in sys.argv
SUBJECTS = list(range(0, 30, 5)) if QUICK else None
THREADS = 2


def learner(term):
    return fit.gauss_learner(
        ["log_noise_sd", f"k_{term}"], [fit.LOG_NOISE_SD_BOUNDS, (-2.0, 2.0)], [[np.log(17.0), 0.0]],
        lambda th, ft: dict(noise_sd=np.exp(th[0]), evidence_terms={term: th[1]}))


def run(label, text, term, move, base_name, refit_name):
    model = fit.compose(move, learner=learner(term))
    base = fit.baseline_result(base_name)
    res = fit.fit(model, subjects=SUBJECTS, threads=THREADS, warm=fit.learner_warm(base, extra=[0.0]), only_warm=True)
    k = res.theta[:, :, 1]
    if QUICK:
        c = protocol.compare(res.loss, protocol.baselines()[refit_name][SUBJECTS])
        print(f"{label:<34s} {model.n_params} {res.loss.mean():.4f}  vs {refit_name} on the same 6: {c['mean']:+.4f} ± {c['se']:.4f}  median k {np.median(k):+.3f}")
    else:
        protocol.row(label, res.loss, model.n_params, against=("paper_refit", refit_name) if refit_name != "paper_refit" else ("paper_refit", "position_refit"))
        per_subject = np.median(k, axis=1)
        protocol.save_result(label, res.loss, model.n_params, text,
                             vs_refit=protocol.compare(res.loss, protocol.baselines()[refit_name]), refit_baseline=refit_name,
                             k_median=float(np.median(k)), k_quartiles=np.quantile(k, [0.25, 0.75]).tolist(),
                             k_positive_participants=int((per_subject > 0.02).sum()),
                             k_negative_participants=int((per_subject < -0.02).sum()),
                             k_at_bound_folds=int((np.abs(k) > 1.999).sum()),
                             noise_sd_median=float(np.median(np.exp(res.theta[:, :, 0]))))
        print(f"    k: median {np.median(k):+.3f}, quartiles {np.quantile(k, .25):+.3f} to {np.quantile(k, .75):+.3f}; "
              f"participants with k > 0.02: {(per_subject > 0.02).sum()}, < -0.02: {(per_subject < -0.02).sum()}; "
              f"folds at a bound: {(np.abs(k) > 1.999).sum()}; median noise SD {np.median(np.exp(res.theta[:, :, 0])):.1f}")
    return res


if __name__ == "__main__":
    run("idea3_evidence_by_surprise", "PRIMARY (learner side). Evidence multiplied by exp(k * surprise); current best move formula; noise SD refitted.",
        "surprise", fit.position_move(), "position", "position_refit")
    run("idea3_evidence_by_absz", "Evidence multiplied by exp(k * distance from the learner's expectation in spread units); current best move formula.",
        "abs_z", fit.position_move(), "position", "position_refit")
    run("idea3_evidence_by_surprise_paper", "Evidence multiplied by exp(k * surprise); the paper's move formula; noise SD refitted.",
        "surprise", fit.paper_move(), "paper", "paper_refit")
    run("idea3_evidence_by_absz_paper", "Evidence multiplied by exp(k * distance from the learner's expectation in spread units); the paper's move formula.",
        "abs_z", fit.paper_move(), "paper", "paper_refit")
