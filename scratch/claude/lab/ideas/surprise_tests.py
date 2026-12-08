"""Idea 3: does the chance of moving follow the learner's surprise or the beam's position on the paddle?

Run from scratch/claude:  python3 -m lab.ideas.surprise_tests            (about 10 minutes, 2 processes)
                          python3 -m lab.ideas.surprise_tests --quick    (6 participants)

The current best formula ("position") says: after a caught beam,
log odds of moving = floor + slope * r + m * (moved on the previous response),
with r the error as a fraction of half the paddle's width; after a missed
beam, one constant. Here the term in r is swapped for other measures of how
far off the beam was, everything else kept the same:

  r          error from the paddle's centre / half the paddle's width      (the baseline)
  e          the same error in degrees (in units of 30 degrees)            paddle reference, no paddle scale
  abs_z      |beam - where the learner expected it| / the learner's spread  learner reference, learner scale
  zh         |beam - where the learner expected it| / half the paddle's width   learner reference, paddle scale
  surprise   minus log density of the beam under the learner's prediction  (abs_z squared / 2, plus the spread's term)

The learner is the fixed constant_noise learner of each participant and fold
(exact quantities from lab/exact.py). "Pure" versions drop the caught/missed
split altogether, which is the cleanest form of "behaviour follows
statistical surprise, not the visible outcome".

Decided before looking at results: the primary comparison is `surprise` in
place of r (label idea3_surprise_for_r); the others are the variants listed.
"""

import sys

import numpy as np

from lab import fit, protocol

QUICK = "--quick" in sys.argv
SUBJECTS = list(range(0, 30, 5)) if QUICK else None
THREADS = 2
BASE = fit.baseline_result("position")
SURPRISE_CENTRE = 4.5      # about the least surprise a beam can carry; keeps the floor readable


def measure(name):
    """A function feat -> [block, 99] giving one measure of how far off the beam was."""
    return {
        "r": lambda ft: ft["r"],
        "e": lambda ft: ft["e"] / 30.0,
        "abs_z": lambda ft: np.abs(ft["z"]),
        "zh": lambda ft: np.abs(protocol.circ_diff(ft["beam"], ft["pred_mean"])) / (ft["width"] / 2),
        "surprise": lambda ft: ft["surprise"] - SURPRISE_CENTRE,
    }[name]


# Spread-out starts: floor, one slope per measure, moved_last_time, after_miss.
def starts(n_slopes):
    rows = [[0, 0, 0, 0], [-3, 5, 2, 3], [-1, 2, 1, 2], [-5, 8, 2, 6], [2, 2, 0, 4], [-3, 1, 2, 3], [-2, 0.5, 1, 4]]
    return [[row[0]] + [row[1]] * n_slopes + row[2:] for row in rows]


def caught_model(measures):
    """floor + a slope per measure + moved_last_time on caught beams; a constant after a miss."""
    fns = [measure(m) for m in measures]

    def columns(ft):
        c = ft["caught"]
        return [c] + [c * fn(ft) for fn in fns] + [c * ft["moved_last_time"], 1 - c]
    names = ["floor"] + [f"slope_{m}" for m in measures] + ["moved_last_time", "after_miss"]
    return fit.compose(fit.columns_move(columns, names, starts(len(measures))))


def pure_model(name, cap=None):
    """No caught/missed split: floor + slope * measure + moved_last_time, for every response."""
    fn = measure(name)

    def columns(ft):
        x = fn(ft)
        return [np.ones_like(x), x if cap is None else np.minimum(x, cap), ft["moved_last_time"]]
    return fit.compose(fit.columns_move(columns, ["floor", f"slope_{name}", "moved_last_time"],
                                        [row[:3] for row in starts(1)]))


def after_miss_model(name):
    """The baseline plus a slope on a measure after missed beams (where the baseline has only a constant)."""
    fn = measure(name)
    return fit.compose(fit.position_move(lambda ft: [(1 - ft["caught"]) * fn(ft)], [f"miss_{name}"]))


def run(label, text, model, warm_base=None):
    warm = None if warm_base is None else fit.warm_from(warm_base, model)
    res = fit.fit(model, subjects=SUBJECTS, threads=THREADS, warm=warm)
    if QUICK:
        c = protocol.compare(res.loss, protocol.baselines()["position"][SUBJECTS])
        print(f"{label:<34s} {model.n_params} {res.loss.mean():.4f}  vs position on the same 6: {c['mean']:+.4f} ± {c['se']:.4f}")
    else:
        protocol.row(label, res.loss, model.n_params)
        names = model.names
        protocol.save_result(label, res.loss, model.n_params, text,
                             median_theta=dict(zip(names, np.median(res.theta.reshape(-1, len(names)), axis=0))),
                             theta=res.theta.tolist(), names=names)
    return res


if __name__ == "__main__":
    out = {}
    # In place of r, on caught beams.
    out["r"] = run("idea3_check_position", "Check: the baseline formula refitted by this script (should equal `position`).",
                   caught_model(["r"]))
    out["surprise"] = run("idea3_surprise_for_r", "PRIMARY. The learner's surprise in place of position on the paddle, on caught beams.",
                          caught_model(["surprise"]))
    out["abs_z"] = run("idea3_absz_for_r", "The beam's distance from where the learner expected it, in units of the learner's spread, in place of position.",
                       caught_model(["abs_z"]))
    out["e"] = run("idea3_degrees_for_r", "The error from the paddle's centre in degrees, in place of position (paddle reference, no paddle scale).",
                   caught_model(["e"]))
    out["zh"] = run("idea3_zh_for_r", "The beam's distance from where the learner expected it, as a fraction of half the paddle's width, in place of position.",
                    caught_model(["zh"]))
    # Both together.
    out["r+surprise"] = run("idea3_position_plus_surprise", "Position and the learner's surprise together, on caught beams.",
                            caught_model(["r", "surprise"]), warm_base=out["r"])
    out["r+abs_z"] = run("idea3_position_plus_absz", "Position and the distance from the learner's expectation (in spread units) together, on caught beams.",
                         caught_model(["r", "abs_z"]), warm_base=out["r"])
    # After misses, where the baseline has only a constant.
    out["miss_surprise"] = run("idea3_surprise_after_miss", "The baseline plus a slope on the learner's surprise after missed beams.",
                               after_miss_model("surprise"), warm_base=BASE)
    out["miss_abs_z"] = run("idea3_absz_after_miss", "The baseline plus a slope on the distance from the learner's expectation after missed beams.",
                            after_miss_model("abs_z"), warm_base=BASE)
    out["miss_r"] = run("idea3_position_after_miss", "The baseline plus a slope on position (how far outside the paddle) after missed beams.",
                        after_miss_model("r"), warm_base=BASE)
    # No caught/missed split at all.
    out["pure_surprise"] = run("idea3_pure_surprise", "No caught/missed split: floor + slope * surprise + moved last time, for every response.",
                               pure_model("surprise"))
    out["pure_abs_z"] = run("idea3_pure_absz", "No caught/missed split: floor + slope * distance from the learner's expectation (spread units) + moved last time.",
                            pure_model("abs_z"))
    out["pure_r"] = run("idea3_pure_position", "No caught/missed split: floor + slope * position capped at the edge + moved last time.",
                        pure_model("r", cap=1.0))

    if not QUICK:
        np.savez(protocol.RESULTS / "idea3_losses.npz", **{k: v.loss for k, v in out.items()})
