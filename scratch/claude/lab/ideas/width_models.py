"""Idea 7: predicting the NEXT PADDLE WIDTH, to test "a catch builds confidence, a miss weakens it".

Run from scratch/claude:  python3 -m lab.ideas.width_models          (a few minutes, 2 processes)
                          python3 -m lab.ideas.width_models --quick  (6 participants)

What is predicted: whether the participant's paddle on trial t + 1 is the wide one, given
everything up to and including trial t's beam. Same participants, blocks, folds and scored
responses as everywhere else in lab/ (the width on trials 2 to 100 of each block, 1,485 per
participant; fitted per participant on a fold's 12 training blocks, scored on its 3 held-out
blocks). The score is the mean negative log probability of the width actually chosen, in nats
per response. IT IS NOT COMPARABLE with the location log losses elsewhere: it is a two-way
choice, so 0.693 is a coin flip and 0 is perfect.

Every model here gives log odds of choosing the wide paddle as a weighted sum of columns
(weights within +-12, probability kept between 0.0001 and 0.9999, as the engine does for its
column models), except the authors' rule, which has its own form. Results are written to
lab/results/idea_7_width_results.json.
"""

import json
import sys
import time

import numpy as np

from lab import exact, fit, protocol
from lab.ideas import width_features

FLOOR = 1e-4
EMA_START = 0.23            # the overall miss rate; where a running average starts in each block
HALF_LIVES = (2, 5, 10)     # trials


# ---------------------------------------------------------------------------
# Features: the harness's, plus what this idea needs
# ---------------------------------------------------------------------------

def _lagged(x_T, k):
    """x on trial t - k, for the response after trial t (0 where the block has not got that far)."""
    out = np.zeros((x_T.shape[0], protocol.N_RESP))
    if k == 0:
        return x_T[:, :protocol.N_RESP].copy()
    out[:, k:] = x_T[:, :protocol.N_RESP - k]
    return out


def _running(x_T, half_life, start):
    """Running average of x over trials before t (not including t), for the response after trial t."""
    alpha = 1 - 2 ** (-1 / half_life)
    out = np.empty((x_T.shape[0], protocol.N_RESP))
    level = np.full(x_T.shape[0], start)
    for t in range(protocol.N_RESP):
        out[:, t] = level
        level = (1 - alpha) * level + alpha * x_T[:, t]
    return out


def features(s, f):
    """fit.features plus: the main learner's view of the next trial, lags, and running averages."""
    ft = fit.features(s, f)
    c = width_features.cached()
    m = slice(0, protocol.N_RESP)
    for k in ("main_ideal_wide", "main_gain_wide", "main_p_high", "main_pred_sd"):
        ft[k] = c[k][s][:, m]                       # the main learner's belief about trial t + 1
    ft["true_high_next"] = c["true_high"][s][:, 1:]  # hidden noise level on trial t + 1 (never seen)
    miss_T = 1 - ft["caught_T"]
    ft["missed"] = 1 - ft["caught"]
    for k in (1, 2, 3):
        ft[f"missed_lag{k}"] = _lagged(miss_T, k)
    for h in HALF_LIVES:
        ft[f"miss_avg{h}"] = _running(miss_T, h, EMA_START)
        ft[f"wide_avg{h}"] = _running(ft["wide_T"], h, 0.5)
    # Points the OTHER paddle would have earned at the same location on trial t, minus points received,
    # signed so that positive favours the wide paddle (in tens of points).
    other = np.where(ft["wide"] > 0, np.where(ft["e"] < 30, 10.0, -10.0), np.where(ft["e"] < 60, 5.0, -10.0))
    ft["other_paddle_gain"] = (other - ft["received"]) * np.where(ft["wide"] > 0, -1.0, 1.0) / 10
    ft["points_avg5"] = _running(np.where(ft["caught_T"] > 0, np.where(ft["wide_T"] > 0, 5.0, 10.0), -10.0) / 10, 5, 0.3)
    return ft


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def choice_loglik(log_odds, ft):
    p = FLOOR + (1 - 2 * FLOOR) * 0.5 * (1 + np.tanh(0.5 * log_odds))
    return np.where(ft["next_wide"] > 0.5, np.log(p), np.log1p(-p))


def logit_model(names, columns, starts=None):
    """Log odds of choosing wide next = weighted sum of columns(feat)."""
    def loglik(theta, ft):
        return choice_loglik(sum(w * c for w, c in zip(theta, columns(ft))), ft)
    return fit.Model(list(names), [(-12.0, 12.0)] * len(names), starts or [[0.0] * len(names)], loglik)


ONE = lambda ft: np.ones_like(ft["wide"])
STICKY = (["const", "prev_wide"], lambda ft: [ONE(ft), ft["wide"]])
# Previous width x last outcome, all four cells: the richest thing the last trial's outcome can say.
CELLS = (["const", "prev_wide", "missed", "missed_x_wide"],
         lambda ft: [ONE(ft), ft["wide"], ft["missed"], ft["missed"] * ft["wide"]])


def plus(base, names, columns):
    return logit_model(base[0] + list(names), lambda ft: base[1](ft) + list(columns(ft)))


def authors_rule():
    """The paper's response rule, for width only.

    The paddle is moved with the paper's chance (from the size of the error); if moved, the width
    is the main learner's reward-maximizing width, otherwise the previous width; either way the
    other width is chosen with probability epsilon_w.
    """
    def loglik(theta, ft):
        p_move = fit.paper_p(ft["e"], np.exp(theta[0]), theta[1])
        eps = theta[2]
        q = lambda target: np.where(target > 0.5, 1 - eps, eps)        # chance of wide given the intended width
        p = p_move * q(ft["main_ideal_wide"]) + (1 - p_move) * q(ft["wide"])
        p = np.clip(p, FLOOR, 1 - FLOOR)
        return np.where(ft["next_wide"] > 0.5, np.log(p), np.log1p(-p))
    starts = [[np.log(s), l, e] for s in (3.0, 15.0, 40.0) for l in (0.05, 0.4) for e in (0.02, 0.2)]
    return fit.Model(["log_sigma_resp", "p_stay_lapse", "epsilon_w"],
                     [(np.log(1), np.log(60)), (1e-4, 0.9999), (1e-4, 0.5)], starts, loglik)


def models():
    c = lambda *keys: (lambda ft: [ft[k] for k in keys])
    out = {}
    # --- Baselines
    out["base rate"] = logit_model(["const"], lambda ft: [ONE(ft)])
    out["same as last time, one switch rate"] = logit_model(["stay"], lambda ft: [2 * ft["wide"] - 1], [[2.0]])
    out["stickiness (a switch rate per width)"] = logit_model(*STICKY, [[-2.0, 4.0]])
    out["main learner's best width, with an error rate"] = logit_model(["follow"], lambda ft: [2 * ft["main_ideal_wide"] - 1], [[1.0]])
    out["authors' rule (move chance, then best or previous width)"] = authors_rule()
    # --- One thing added to stickiness
    out["stickiness + last outcome (missed)"] = plus(STICKY, ["missed"], c("missed"))
    out["stickiness + points received"] = plus(STICKY, ["points"], lambda ft: [ft["received"] / 10])
    out["points received alone (no stickiness)"] = logit_model(["const", "points"], lambda ft: [ONE(ft), ft["received"] / 10])
    out["stickiness + reward prediction error"] = plus(STICKY, ["rpe"], lambda ft: [ft["rpe"] / 10])
    out["stickiness + learner's surprise at the beam"] = plus(STICKY, ["surprise"], lambda ft: [ft["surprise"] - 5.0])
    out["stickiness + size of the error"] = plus(STICKY, ["error"], lambda ft: [ft["e"] / 30])
    out["stickiness + error relative to the paddle"] = plus(STICKY, ["rel_error"], lambda ft: [np.minimum(ft["r"], 3.0)])
    out["stickiness + main learner's gain from wide"] = plus(STICKY, ["gain_wide"], c("main_gain_wide"))
    out["stickiness + main learner's chance of high noise"] = plus(STICKY, ["p_high"], lambda ft: [ft["main_p_high"] - 0.5])
    out["stickiness + main learner's best width"] = plus(STICKY, ["ideal_wide"], c("main_ideal_wide"))
    out["stickiness + main learner's spread of prediction"] = plus(STICKY, ["pred_sd"], lambda ft: [(ft["main_pred_sd"] - 30) / 10])
    out["stickiness + beam's distance from the learner's prediction"] = plus(STICKY, ["abs_z"], lambda ft: [np.minimum(np.abs(ft["z"]), 6.0)])
    out["stickiness + recent misses (half-life 5)"] = plus(STICKY, ["miss_avg5"], lambda ft: [ft["miss_avg5"] - EMA_START])
    # --- Previous width x outcome (four cells), then one thing added to that
    out["width x outcome (four cells)"] = logit_model(*CELLS, [[-2.0, 4.0, 0.0, 0.0]])
    out["four cells + reward prediction error"] = plus(CELLS, ["rpe"], lambda ft: [ft["rpe"] / 10])
    out["four cells + learner's surprise"] = plus(CELLS, ["surprise"], lambda ft: [ft["surprise"] - 5.0])
    out["four cells + size of the error"] = plus(CELLS, ["error"], lambda ft: [ft["e"] / 30])
    out["four cells + error relative to the paddle"] = plus(CELLS, ["rel_error"], lambda ft: [np.minimum(ft["r"], 3.0)])
    out["four cells + size of the error, a slope per width"] = plus(CELLS, ["error_narrow", "error_wide"],
                                                                    lambda ft: [ft["e"] / 30 * (1 - ft["wide"]), ft["e"] / 30 * ft["wide"]])
    out["four cells + beam's distance from the learner's prediction"] = plus(CELLS, ["abs_z"], lambda ft: [np.minimum(np.abs(ft["z"]), 6.0)])
    out["four cells + main learner's spread of prediction"] = plus(CELLS, ["pred_sd"], lambda ft: [(ft["main_pred_sd"] - 30) / 10])
    out["four cells + what the other paddle would have earned"] = plus(CELLS, ["other_paddle_gain"], c("other_paddle_gain"))
    out["four cells + error + what the other paddle would have earned"] = plus(
        CELLS, ["error", "other_paddle_gain"], lambda ft: [ft["e"] / 30, ft["other_paddle_gain"]])
    out["four cells + main learner's gain from wide"] = plus(CELLS, ["gain_wide"], c("main_gain_wide"))
    out["four cells + main learner's chance of high noise"] = plus(CELLS, ["p_high"], lambda ft: [ft["main_p_high"] - 0.5])
    out["four cells + outcomes of the three trials before"] = plus(CELLS, ["missed_lag1", "missed_lag2", "missed_lag3"],
                                                                   c("missed_lag1", "missed_lag2", "missed_lag3"))
    for h in HALF_LIVES:
        out[f"four cells + recent misses (half-life {h})"] = plus(CELLS, [f"miss_avg{h}"], lambda ft, h=h: [ft[f"miss_avg{h}"] - EMA_START])
    out["four cells + recent points (half-life 5)"] = plus(CELLS, ["points_avg5"], lambda ft: [ft["points_avg5"] - 0.3])
    out["four cells + recent widths (half-life 5)"] = plus(CELLS, ["wide_avg5"], lambda ft: [ft["wide_avg5"] - 0.5])
    out["four cells + the hidden noise level (not knowable)"] = plus(CELLS, ["true_high"], lambda ft: [ft["true_high_next"] - 0.5])
    # --- Combinations: which of history, the learner's uncertainty and surprise survive together
    out["four cells + recent misses + recent widths"] = plus(CELLS, ["miss_avg5", "wide_avg5"],
                                                           lambda ft: [ft["miss_avg5"] - EMA_START, ft["wide_avg5"] - 0.5])
    out["four cells + recent misses + main learner's gain"] = plus(CELLS, ["miss_avg5", "gain_wide"],
                                                                 lambda ft: [ft["miss_avg5"] - EMA_START, ft["main_gain_wide"]])
    out["four cells + recent misses + recent widths + gain"] = plus(
        CELLS, ["miss_avg5", "wide_avg5", "gain_wide"],
        lambda ft: [ft["miss_avg5"] - EMA_START, ft["wide_avg5"] - 0.5, ft["main_gain_wide"]])
    out["four cells + size of the error + main learner's gain"] = plus(CELLS, ["error", "gain_wide"],
                                                                     lambda ft: [ft["e"] / 30, ft["main_gain_wide"]])
    out["four cells + error + gain + recent misses + recent widths"] = plus(
        CELLS, ["error", "gain_wide", "miss_avg5", "wide_avg5"],
        lambda ft: [ft["e"] / 30, ft["main_gain_wide"], ft["miss_avg5"] - EMA_START, ft["wide_avg5"] - 0.5])
    out["everything"] = plus(CELLS, ["miss_avg5", "wide_avg5", "gain_wide", "surprise", "rpe", "rel_error"],
                             lambda ft: [ft["miss_avg5"] - EMA_START, ft["wide_avg5"] - 0.5, ft["main_gain_wide"],
                                         ft["surprise"] - 5.0, ft["rpe"] / 10, np.minimum(ft["r"], 3.0)])
    # --- No stickiness: how far the learner's uncertainty gets on its own
    out["main learner's gain from wide alone (no stickiness)"] = logit_model(["const", "gain_wide"], lambda ft: [ONE(ft), ft["main_gain_wide"]])
    return out


# ---------------------------------------------------------------------------
# Running and reporting
# ---------------------------------------------------------------------------

STICKY_NAME = "stickiness (a switch rate per width)"
CELLS_NAME = "width x outcome (four cells)"


def report(name, loss, n_params, base, both):
    def versus(mask):
        c = protocol.compare(loss[mask], base[mask])
        return f"{loss[mask].mean():.4f} | {c['mean']:+.4f} ± {c['se']:.4f} ({c['better']}/{c['worse']})"
    everyone = np.ones(loss.size, bool)
    print(f"{name:<58s} {n_params:>2} | all: {versus(everyone)} | both-paddle: {versus(both)}")


def main():
    quick = "--quick" in sys.argv
    subjects = list(range(0, 30, 5)) if quick else list(range(30))
    both_all = np.load(protocol.RESULTS / "width_both_paddle_mask.npy")
    both = both_all[subjects]
    todo = models()
    out, start = {}, time.time()
    print(f"{'model':<58s}  n | held-out log loss for the width choice | change from stickiness ± se (better/worse)")
    for name, model in todo.items():
        res = fit.fit(model, features_fn=features, subjects=subjects, threads=2)
        out[name] = dict(n_params=model.n_params, losses=res.loss, theta=res.theta, names=model.names, train_ll=res.train_ll)
        report(name, res.loss, model.n_params, out.get(STICKY_NAME, out[name])["losses"], both)
    print(f"({time.time() - start:.0f} s)")
    if quick:
        return
    record = {"note": "Held-out log loss for the NEXT PADDLE WIDTH (a two-way choice, nats per response). "
                      "Not comparable with location log losses.",
              "subjects": protocol.data().ids, "both_paddle": both_all.tolist(),
              "models": {name: {"n_params": r["n_params"], "names": r["names"], "losses": r["losses"].tolist(),
                                "theta": r["theta"].tolist(), "train_ll": r["train_ll"].tolist()} for name, r in out.items()}}
    (protocol.RESULTS / "idea_7_width_results.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
