"""Ideas 1, 2 and 4 as evidence weights in the learner.

Run from scratch/claude:  python3 -m lab.ideas.reward_evidence [--quick]

The beam's likelihood is raised to a multiplier before the belief is updated
(above 1: a bigger correction). The multiplier of the reference kind of trial
(a narrow-paddle catch, or a reward prediction error of zero) is 1; the noise
SD is refitted in every model, because scaling all the evidence is the same
as changing the noise SD.

The bell-curve learner is used throughout (the harness found it matches the
engine's learner exactly for evidence multipliers), so each model is compared
with the same response formula with its noise SD refitted the same way:
"position_refit" (3.4294) and "paper_refit" (3.4853). reward_check.py rescales
one kind-of-trial model with the engine's exact learner.
"""

import numpy as np

from lab import fit
from lab.ideas.reward_lib import BASE_REFIT, PAPER_REFIT, learner_starts, run

K = (-4.16, 4.16)        # log multiplier between 1/64 and 64, the engine models' range
KR = (-3.0, 3.0)         # per ten points of reward prediction error

miss_T = lambda ft: 1 - ft["caught_T"]
wide_catch_T = lambda ft: ft["caught_T"] * ft["wide_T"]
lost_T = lambda ft: miss_T(ft) + 0.25 * wide_catch_T(ft)      # points lost out of the 20 between +10 and -10

_kinds3 = lambda th, ft: (th[1] * miss_T(ft) * (1 - ft["wide_T"]) + th[2] * miss_T(ft) * ft["wide_T"]
                          + th[3] * wide_catch_T(ft))

RULES = {
    # label: (description, names, bounds, rule)
    "e1_binary": ("Evidence from missed beams gets its own multiplier (this is evidence_mult).",
                  ["k_miss"], [K], lambda th, ft: dict(log_evidence=th[1] * miss_T(ft))),
    "e1_points": ("Evidence scales with points lost: one number; a wide catch gets a quarter of a miss's log multiplier.",
                  ["k_points"], [K], lambda th, ft: dict(log_evidence=th[1] * lost_T(ft))),
    "e1_free": ("Free multipliers for missed beams and for wide-paddle catches.",
                ["k_miss", "k_wide_catch"], [K, K],
                lambda th, ft: dict(log_evidence=th[1] * miss_T(ft) + th[2] * wide_catch_T(ft))),
    "e1_free3": ("Free multipliers for narrow misses, wide misses and wide catches (this is evidence_mult_width).",
                 ["k_miss_narrow", "k_miss_wide", "k_wide_catch"], [K, K, K],
                 lambda th, ft: dict(log_evidence=th[1] * miss_T(ft) * (1 - ft["wide_T"]) + th[2] * miss_T(ft) * ft["wide_T"]
                                     + th[3] * wide_catch_T(ft))),
    "e2_rpe": ("Log evidence multiplier = k x reward prediction error.",
               ["k_rpe"], [KR], lambda th, ft: dict(evidence_terms={"rpe10": th[1]})),
    "e2_rpe_miss": ("A multiplier for missed beams plus k x reward prediction error.",
                    ["k_miss", "k_rpe"], [K, KR],
                    lambda th, ft: dict(log_evidence=th[1] * miss_T(ft), evidence_terms={"rpe10": th[2]})),
    "e2_expected": ("Log evidence multiplier = k x points the learner expected (no received points).",
                    ["k_expected"], [KR], lambda th, ft: dict(evidence_terms={"expected10": th[1]})),
    "e4_gain_loss": ("Separate weights for better-than-expected and worse-than-expected outcomes.",
                     ["k_gain", "k_loss"], [KR, KR],
                     lambda th, ft: dict(evidence_terms={"gain10": th[1], "loss10": th[2]})),
    # Added after the first results: a catch is always better than expected and a miss always worse, and a
    # wide catch is always a smaller gain than a narrow one, so the two rules above could be the kinds of
    # trial in disguise. These add the prediction error on top of a free multiplier per kind of trial.
    "e2_rpe_free3": ("Free multipliers for the three other kinds of trial, plus k x reward prediction error.",
                     ["k_miss_narrow", "k_miss_wide", "k_wide_catch", "k_rpe"], [K, K, K, KR],
                     lambda th, ft: dict(log_evidence=_kinds3(th, ft), evidence_terms={"rpe10": th[4]})),
    "e4_gain_loss_free3": ("Free multipliers for the three other kinds of trial, plus separate weights for better- "
                           "and worse-than-expected outcomes.",
                           ["k_miss_narrow", "k_miss_wide", "k_wide_catch", "k_gain", "k_loss"], [K, K, K, KR, KR],
                           lambda th, ft: dict(log_evidence=_kinds3(th, ft),
                                               evidence_terms={"gain10": th[4], "loss10": th[5]})),
}


def build(label, move):
    description, names, bounds, rule = RULES[label]
    learner = fit.gauss_learner(["log_noise_sd", *names], [fit.LOG_NOISE_SD_BOUNDS, *bounds],
                                [[np.log(17.0)] + [0.0] * len(names)],
                                lambda th, ft: dict(noise_sd=np.exp(th[0]), **rule(th, ft)))
    return description, fit.compose(move, learner=learner), len(names)


if __name__ == "__main__":
    for label in RULES:
        description, model, n_rule = build(label, fit.position_move())
        run(f"{label}_position", description + " Response: the current best formula.", model,
            warm=learner_starts(n_rule, BASE_REFIT), only_warm=True, against=("paper_refit", "position_refit"),
            fixed_learner=False)
    for label in [k for k in RULES if not k.endswith("free3") or k == "e1_free3"]:
        description, model, n_rule = build(label, fit.paper_move())
        run(f"{label}_paper", description + " Response: the paper's formula.", model,
            warm=learner_starts(n_rule, PAPER_REFIT), only_warm=True, against=("paper_refit", "position_refit"),
            fixed_learner=False)
