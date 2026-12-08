"""Ideas 1, 2 and 4 in the chance of moving. Learner fixed at constant_noise's fit (exact quantities).

Run from scratch/claude:  python3 -m lab.ideas.reward_move [--quick]

Base ("position", 3.4295): after a caught beam, log odds = floor + slope * r + m * moved last time;
after a missed beam, a constant.
Units of the new columns: points and reward prediction error in tens of points.
"""

import numpy as np

from lab import fit
from lab.ideas.reward_lib import BASE, columns, replace_split_warm, run

pts = lambda ft: ft["received"] / 10                       # +1 narrow catch, +0.5 wide catch, -1 miss
rpe = lambda ft: ft["rpe"] / 10
exp_ = lambda ft: ft["expected_points"] / 10
gain = lambda ft: np.maximum(ft["rpe"], 0) / 10
loss = lambda ft: np.maximum(-ft["rpe"], 0) / 10
base3 = lambda ft: [np.ones_like(ft["r"]), ft["caught"] * ft["r"], ft["caught"] * ft["moved_last_time"]]
size = lambda ft: [np.ones_like(ft["r"]), ft["e"] / 30]     # no position terms: error size only
SIZE_STARTS = [[0, 0], [-1, 2], [-3, 4], [1, 1]]


def added(label, description, extra, names):
    model = fit.compose(fit.position_move(extra, names))
    return run(label, description, model, warm=fit.warm_from(BASE, model))


def replaced(label, description, extra, names):
    """The caught/missed split of the base formula replaced by extra columns (the first is +1/-1-like)."""
    starts = [[0, 0, 0] + [0] * len(names), [1, 4, 1.5] + [-3] + [0] * (len(names) - 1),
              [0, 5, 2] + [-1] + [0] * (len(names) - 1), [-2, 3, 1] + [0] * len(names)]
    model = fit.compose(columns(["const", "slope", "moved_last_time", *names],
                                lambda ft: base3(ft) + list(extra(ft)), starts))
    return run(label, description, model, warm=replace_split_warm(len(names) - 1))


def size_only(label, description, extra, names):
    starts = [s + [0] * len(names) for s in SIZE_STARTS] + [[-1, 2] + [1] * len(names), [-1, 2] + [-1] * len(names)]
    model = fit.compose(columns(["const", "size", *names], lambda ft: size(ft) + list(extra(ft)), starts))
    return run(label, description, model)


if __name__ == "__main__":
    # ---- Idea 1: points
    added("m1a_points_added", "Current best formula plus a points column (equivalently: wide catches get their own floor).",
          lambda ft: [pts(ft)], ["points"])
    replaced("m1b_points_replace", "Points in place of the caught/missed split: one constant plus a weight on points, "
             "so a wide catch sits a quarter of the way from a narrow catch to a miss.", lambda ft: [pts(ft)], ["points"])
    size_only("m1c_size", "No position terms: log odds = constant + weight x size of the error.", lambda ft: [], [])
    size_only("m1c_size_outcome", "Error size plus a constant shift after a miss.", lambda ft: [1 - ft["caught"]], ["miss"])
    size_only("m1c_size_points", "Error size plus a weight on points.", lambda ft: [pts(ft)], ["points"])
    size_only("m1c_size_free", "Error size plus free shifts after a miss and after a wide catch.",
              lambda ft: [1 - ft["caught"], ft["caught"] * ft["wide"]], ["miss", "wide_catch"])

    # ---- Idea 2: reward prediction error
    added("m2a_rpe_added", "Current best formula plus the reward prediction error (received minus expected points).",
          lambda ft: [rpe(ft)], ["rpe"])
    added("m2a_rpe_capped", "The same with the reward prediction error capped at 10 points either way.",
          lambda ft: [np.clip(rpe(ft), -1, 1)], ["rpe_capped"])
    added("m2a_expected_added", "Current best formula plus the points the learner expected (no received points).",
          lambda ft: [exp_(ft)], ["expected"])
    added("m2a_points_expected", "Current best formula plus points received and points expected, with separate weights.",
          lambda ft: [pts(ft), exp_(ft)], ["points", "expected"])
    replaced("m2b_rpe_replace", "The reward prediction error in place of the caught/missed split.",
             lambda ft: [rpe(ft)], ["rpe"])
    model = fit.compose(columns(["const", "rpe", "moved_last_time"],
                                lambda ft: [np.ones_like(ft["r"]), rpe(ft), ft["caught"] * ft["moved_last_time"]],
                                [[0, 0, 0], [1, -2, 1.5], [0, -1, 1], [2, -3, 2]]))
    run("m2b_rpe_only", "The reward prediction error in place of both position and the caught/missed split.", model)
    size_only("m2c_size_rpe", "Error size plus the reward prediction error (no position terms).",
              lambda ft: [rpe(ft)], ["rpe"])

    # ---- Idea 4: separate weights for better and worse than expected
    added("m4a_gain_loss_added", "Current best formula plus separate weights for better-than-expected and "
          "worse-than-expected outcomes.", lambda ft: [gain(ft), loss(ft)], ["gain", "loss"])
    model = fit.compose(columns(["const", "slope", "moved_last_time", "gain", "loss"],
                                lambda ft: base3(ft) + [gain(ft), loss(ft)],
                                [[0, 0, 0, 0, 0], [0, 4, 1.5, -2, 3], [1, 5, 2, -3, 2], [-2, 4, 1, 0, 4]]))

    def warm(s, f):   # from the rpe-replacement shape: const, slope, moved, then gain = -k, loss = +k
        floor, slope, moved, miss, log_kappa = BASE.theta[s, f]
        const, k = (floor + miss) / 2, (floor - miss) / 2
        return [[np.clip(const, -12, 12), slope, moved, np.clip(k, -12, 12), np.clip(-k, -12, 12), log_kappa]]
    run("m4b_gain_loss_replace", "Separate weights for better- and worse-than-expected outcomes in place of the "
        "caught/missed split.", model, warm=warm)
    size_only("m4c_size_gain_loss", "Error size plus separate weights for better- and worse-than-expected outcomes.",
              lambda ft: [gain(ft), loss(ft)], ["gain", "loss"])
