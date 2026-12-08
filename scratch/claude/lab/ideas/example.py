"""Four worked examples of testing an idea with the harness. Copy the one closest to yours.

Run from scratch/claude:  python3 -m lab.ideas.example           (all 30 participants, about a minute)
                          python3 -m lab.ideas.example --quick   (6 participants)

Each example builds on the current best formula for the chance of moving
(fit.position_move: after a caught beam, log odds = floor + slope * r +
moved_last_time; after a missed beam, a constant), starts from its saved fit,
and reports the result in the standard format.
"""

import sys

import numpy as np

from lab import fit, protocol

SUBJECTS = list(range(0, 30, 5)) if "--quick" in sys.argv else None
BASE = fit.baseline_result("position")          # the saved fit of the base formula, to start from
BASE_REFIT = fit.baseline_result("position_refit")   # the same with the noise SD fitted too


def report(name, model, res, against="position"):
    if SUBJECTS is None:
        protocol.row(name, res.loss, model.n_params, against=("paper", against))
    else:  # a subset: compare with the same participants of the base formula
        base = protocol.baselines()[against][SUBJECTS]
        c = protocol.compare(res.loss, base)
        print(f"{name:<46s} {res.loss.mean():.4f}  vs {against} on the same {len(SUBJECTS)}: {c['mean']:+.4f} ± {c['se']:.4f}")



# 1. A move-probability column from the data alone: points received on the last trial (in tens).
def example_data_column():
    move = fit.position_move(lambda ft: [ft["received"] / 10], ["points"])
    model = fit.compose(move)
    res = fit.fit(model, subjects=SUBJECTS, warm=fit.warm_from(BASE, model))
    report("example 1: + points received", model, res)
    return res


# 2. A learner-derived column: the learner's surprise at the last beam (fixed constant_noise learner).
def example_learner_column():
    move = fit.position_move(lambda ft: [ft["surprise"] - 5.0], ["surprise"])   # centred, so the start (0) is neutral
    model = fit.compose(move)
    res = fit.fit(model, subjects=SUBJECTS, warm=fit.warm_from(BASE, model))
    report("example 2: + learner's surprise", model, res)
    return res


# 3. A landing-point variant: a move is aimed between the learner's ideal location and the beam.
#    aim = ideal + w * (beam - ideal), with w = logistic(a + b * surprise).
def example_target():
    def aim(th, ft):
        w = 1 / (1 + np.exp(-(th[0] + th[1] * (ft["surprise"] - 5.0))))
        return ft["ideal"] + w * protocol.circ_diff(ft["beam"], ft["ideal"])
    target = fit.Part(["mix_const", "mix_surprise"], [(-12, 12), (-5, 5)], [[-6.0, 0.0]], aim)   # start: w near 0
    model = fit.compose(fit.position_move(), target=target)
    res = fit.fit(model, subjects=SUBJECTS, warm=fit.warm_from(BASE, model))
    report("example 3: aim between ideal and beam", model, res)
    return res


# 4. An evidence rule through the bell-curve learner: the beam's evidence is multiplied by
#    exp(k * rpe / 10), so with k < 0 a worse-than-expected outcome means a bigger correction.
#    The learner's noise SD is fitted too, since the rule changes what it should be.
#    gauss.TERMS lists the learner quantities a rule may use; a data-only part goes in log_evidence.
def example_evidence_rule():
    learner = fit.gauss_learner(
        ["log_noise_sd", "k_rpe"], [fit.LOG_NOISE_SD_BOUNDS, (-3.0, 3.0)], [[np.log(17.0), 0.0]],
        lambda th, ft: dict(noise_sd=np.exp(th[0]), evidence_terms={"rpe10": th[1]}))
    model = fit.compose(fit.position_move(), learner=learner)
    # Start from the base formula's fit with its noise SD refitted and k = 0 (the plain learner),
    # and compare with that same base, so the only difference is the rule.
    res = fit.fit(model, subjects=SUBJECTS, warm=fit.warm_from(BASE_REFIT, model), only_warm=True)
    report("example 4: evidence scaled by reward surprise", model, res, against="position_refit")
    return res


if __name__ == "__main__":
    for example in (example_data_column, example_learner_column, example_target, example_evidence_rule):
        example()
