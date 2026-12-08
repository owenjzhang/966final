"""Slow, plain definition of the learner. The C++ core must match it.

The learner is a Bayesian observer of a drifting mean, as in baseline_paper,
with two additions:

1. Its noise SD levels and drift SD (volatility) levels are arguments. With the
   defaults, (10, 30) for both, it is baseline_paper's main random-walk model.
   With one level each it is a learner with a fixed noise SD and a fixed drift
   SD; noise SD fitted per person with drift SD 15 is the paper's
   constant-noise model.
2. Evidence multipliers. Every trial carries a condition code chosen by the
   model (for example 0 = beam missed, 1 = beam caught). When the belief is
   updated on a beam, the likelihood of that beam is raised to the multiplier
   of the trial's condition. All multipliers equal to 1 leaves the learner
   unchanged.

Raising a Gaussian likelihood to a power b is the same as treating that beam
as if its noise SD were smaller by a factor sqrt(b), so b > 1 means a bigger
correction and b < 1 a smaller one.

3. Confidence powers. After the belief has been updated on a beam, the whole
   updated belief is raised to the power of the trial's condition and
   renormalized, before the drift step. A power above 1 sharpens the belief
   (more confident), below 1 flattens it (less confident), and 1 leaves it
   alone. For a bell-shaped belief this keeps the best guess where it is and
   divides its variance by the power, so it changes how strongly the learner
   reacts to later beams, not to the current one.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e, logsumexp, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "baseline_paper"))
import model as base  # noqa: E402

MAIN_LEVELS = (10.0, 30.0)


def caught(obs, paddle, width):
    """Whether the paddle on each trial caught that trial's beam (the paper's rule)."""
    return np.abs(base.circ_diff(obs, paddle)) < width / 2


def _switch(n, must_change):
    """Transition matrix of a level that changes with probability 1/16.

    At a change the level either always moves to the other value (noise SD) or
    is redrawn from all values, possibly staying (volatility).
    """
    if n == 1:
        return np.ones((1, 1))
    redraw = 1 - np.eye(2) if must_change else np.full((2, 2), 0.5)
    return (1 - base.P_CHANGE) * np.eye(2) + base.P_CHANGE * redraw


def predictive_beliefs(obs, cond, mults, sd_levels=MAIN_LEVELS, vol_levels=MAIN_LEVELS, powers=None):
    """Belief over the next trial's (mean, noise SD, volatility) after each observation.

    cond: each trial's condition code. mults: the evidence multiplier of each code.
    powers: the confidence power of each code (None: all 1).
    """
    sd, vol = np.asarray(sd_levels, float), np.asarray(vol_levels, float)
    step = base.circ_diff(base.MEAN_GRID[:, None], base.MEAN_GRID[None, :])
    mean_step = np.stack([base._normal_pdf(step, v) for v in vol])
    mean_step /= mean_step.sum(axis=1, keepdims=True)
    sd_switch, vol_switch = _switch(sd.size, True), _switch(vol.size, False)

    obs = np.asarray(obs, dtype=float)
    prior = np.full((base.MEAN_GRID.size, sd.size, vol.size), 1 / (base.MEAN_GRID.size * sd.size * vol.size))
    out = np.empty((obs.size, *prior.shape))
    for t, x in enumerate(obs):
        # The likelihood raised to the trial's multiplier, up to a constant factor
        # (which the normalization below removes). Done with logs so that large
        # multipliers do not underflow.
        z = base.circ_diff(x, base.MEAN_GRID)[:, None] / sd[None, :]
        log_lik = -0.5 * z ** 2 - np.log(sd[None, :])  # log of the normal pdf, up to a constant
        post = prior * np.exp(mults[cond[t]] * (log_lik - log_lik.max()))[:, :, None]
        post /= post.sum()
        if powers is not None and powers[cond[t]] != 1:
            post = post ** powers[cond[t]]
            post /= post.sum()
        switched = np.einsum("ab,vc,mbc->mav", sd_switch, vol_switch, post)
        prior = np.einsum("vnm,mav->nav", mean_step, switched)
        out[t] = prior
    return out


_reward_tables = {}


def _expected_reward_table(sd_levels):
    """base._expected_reward_table for the given noise SD levels."""
    key = tuple(sd_levels)
    if key not in _reward_tables:
        rel = base.circ_diff(base.LOC_GRID[None, :], base.MEAN_GRID[:, None])
        low = rel[:, None, :, None] - base.WIDTHS / 2
        high = rel[:, None, :, None] + base.WIDTHS / 2
        sd = np.asarray(sd_levels, float)[None, :, None, None]
        cdf = lambda x: ndtr(x / sd)
        center = cdf(high) - cdf(low)
        left_wrap = (cdf(high) - cdf(-180)) + (cdf(180) - cdf(low + 360))
        right_wrap = (cdf(high - 360) - cdf(-180)) + (cdf(180) - cdf(low))
        catch = np.where((low >= -180) & (high <= 180), center,
                         np.where((low < -180) & (high <= 180), left_wrap, right_wrap))
        reward = base.CATCH_REWARD * catch + base.MISS_REWARD * (1 - catch)
        _reward_tables[key] = reward.reshape(base.MEAN_GRID.size * len(key), -1)
    return _reward_tables[key]


def ideal_paddle(obs, cond, mults, sd_levels=MAIN_LEVELS, vol_levels=MAIN_LEVELS, powers=None):
    """Reward-maximizing (location, width) for the next trial after each observation."""
    beliefs = predictive_beliefs(obs, cond, mults, sd_levels, vol_levels, powers).sum(axis=3)
    with np.errstate(all="ignore"):
        expected = beliefs.reshape(len(beliefs), -1) @ _expected_reward_table(sd_levels)
    best = expected.argmax(axis=1)
    return base.LOC_GRID[best // 2], base.WIDTHS[best % 2]


def location_log_likelihood(obs, paddle, ideal, params, group=None):
    """Log density of each next paddle location in one block, with response groups.

    This is base.location_log_likelihood, except that the move probability's two
    parameters may differ between groups of trials. group[t] is the group of
    trial t and governs the response made after it (paddle[t + 1]).
    params: a (sigma_resp, p_stay_lapse) pair per group, then move_sd_deg.
    With one group it equals base.location_log_likelihood.
    """
    params = np.asarray(params, float)
    n_groups = (params.size - 1) // 2
    group = np.zeros(len(obs), int) if group is None else np.asarray(group, int)
    sigma_resp = params[0:2 * n_groups:2][group[:-1]]
    p_stay_lapse = params[1:2 * n_groups:2][group[:-1]]
    prev, nxt = paddle[:-1], paddle[1:]
    miss = np.abs(base.circ_diff(obs[:-1], prev))
    p_move = (1 - p_stay_lapse) * (ndtr(miss / sigma_resp) - 0.5) / (ndtr(180 / sigma_resp) - 0.5)
    kappa_move = base.kappa_from_circular_sd(params[-1])
    with np.errstate(divide="ignore"):
        moved = np.log(p_move) + base._von_mises_logpdf(nxt, ideal[:-1], kappa_move)
        stayed = np.log1p(-p_move) + base._von_mises_logpdf(nxt, prev, base.KAPPA_NO_MOVE)
    return logsumexp(np.stack([moved, stayed]), axis=0)


MOVE_FLOOR = 1e-4  # the column model keeps the chance of moving between this and one minus this


def location_log_likelihood_columns(obs, paddle, ideal, columns, params):
    """Log density of each next paddle location in one block, with the column model of moving.

    The chance of moving the paddle after trial t comes from a weighted sum of
    that trial's column values:
        log odds = sum over k of params[k] * columns[t, k]
        chance of moving = MOVE_FLOOR + (1 - 2 MOVE_FLOOR) / (1 + exp(-log odds)).
    There is no intercept unless a column of ones supplies it. The floor keeps
    the chance between 0.0001 and 0.9999 whatever the weights say, so that a
    single response the weights called impossible cannot cost more than about
    9 nats. Everything else is base.location_log_likelihood: if the paddle
    moves it lands around ideal[t] with circular SD params[-1] (move_sd_deg);
    otherwise it stays within about a degree of where it was.
    columns: [trial, column]. params: one weight per column, then move_sd_deg.
    """
    params = np.asarray(params, float)
    log_odds = np.asarray(columns, float)[:-1] @ params[:-1]
    logistic = 0.5 * (1 + np.tanh(0.5 * log_odds))
    p_move = MOVE_FLOOR + (1 - 2 * MOVE_FLOOR) * logistic
    p_stay = MOVE_FLOOR + (1 - 2 * MOVE_FLOOR) * (1 - logistic)
    prev, nxt = paddle[:-1], paddle[1:]
    kappa_move = base.kappa_from_circular_sd(params[-1])
    moved = np.log(p_move) + base._von_mises_logpdf(nxt, ideal[:-1], kappa_move)
    stayed = np.log(p_stay) + base._von_mises_logpdf(nxt, prev, base.KAPPA_NO_MOVE)
    return np.logaddexp(moved, stayed)


# The landing model: the column model of moving, plus a fitted aim and scatter for the moves.

SCATTERS = ("one_width", "two_widths", "by_distance", "two_widths_by_distance")
# Either concentration of the scatter is kept within these: from flat to as tight as
# a paddle that stayed (no tighter, or a fit could relabel stays as very exact moves).
KAPPA_LIMITS = (1e-3, base.KAPPA_NO_MOVE)
DISTANCE_SCALE = 15.0        # degrees; the distance at which the scatter's growth sets in


def kappa_from_sd(sd_deg):
    """Von Mises concentration with circular SD sd_deg, for any SD (base's version is for 0.5 to 40)."""
    target = np.exp(-0.5 * np.deg2rad(sd_deg) ** 2)
    return float(np.exp(brentq(lambda log_kappa: i1e(np.exp(log_kappa)) / i0e(np.exp(log_kappa)) - target,
                               np.log(1e-300), np.log(1e8), xtol=1e-15, rtol=1e-15)))


def sd_from_kappa(kappa):
    """Circular SD in degrees of a von Mises with concentration kappa."""
    return float(np.rad2deg(np.sqrt(-2 * np.log(i1e(kappa) / i0e(kappa)))))


def location_log_likelihood_landing(paddle, ideal, columns, anchors, aim_columns, params, scatter="one_width"):
    """Log density of each next paddle location in one block, with a fitted aim and scatter.

    Whether the paddle moves is the column model, exactly as in
    location_log_likelihood_columns. What changes is where a move lands.

    The aim. The paper's model aims every move at the learner's ideal location.
    Here the aim is the ideal location shifted toward other locations, the
    anchors (for example the beam that just landed, or the paddle's old location):
        aim = ideal + sum over j of weight[j] * aim_columns[t, j] * (anchors[t, j] - ideal)
    with one fitted weight per term, and (anchor - ideal) the signed circular
    difference. A weight of 1 on one anchor with a column of ones puts the aim
    on that anchor; all weights 0 leaves it on the ideal location. Two terms on
    the same anchor with different columns let that anchor's pull depend on
    something in the data, such as the size of the error.

    The scatter around the aim, by `scatter`:
        "one_width"     a von Mises with circular SD move_sd_deg (the paper's);
        "two_widths"    a share wide_share of landings comes from a second von
                        Mises around the same aim, with circular SD wide_sd_deg;
        "by_distance"   the width grows with the distance the move has to go,
                        from the old paddle location to the aim: the
                        concentration is divided by (1 + distance / 15) ** (2 * distance_power),
                        so the SD is multiplied by about (1 + distance / 15) ** distance_power;
        "two_widths_by_distance"   both.
    Each concentration is kept within KAPPA_LIMITS whatever the parameters say.

    paddle, ideal: [trial]. columns: [trial, column]. anchors, aim_columns:
    [trial, term]; like the columns, their values for trial t govern the
    response made after it. params: one weight per column, one weight per aim
    term, then the scatter's numbers in the order move_sd_deg, wide_share,
    wide_sd_deg, distance_power (those the scatter has). A wide_share of
    exactly 0 means no wide component.
    """
    params = np.asarray(params, float)
    columns, anchors, aim_columns = (np.asarray(a, float)[:-1] for a in (columns, anchors, aim_columns))
    n_columns, n_aim = columns.shape[1], anchors.shape[1]
    weights, aim_weights, numbers = params[:n_columns], params[n_columns:n_columns + n_aim], list(params[n_columns + n_aim:])
    two_widths, by_distance = scatter in ("two_widths", "two_widths_by_distance"), scatter in ("by_distance", "two_widths_by_distance")
    move_sd = numbers.pop(0)
    wide_share, wide_sd = (numbers.pop(0), numbers.pop(0)) if two_widths else (0.0, None)
    distance_power = numbers.pop(0) if by_distance else 0.0

    logistic = 0.5 * (1 + np.tanh(0.5 * (columns @ weights)))
    p_move = MOVE_FLOOR + (1 - 2 * MOVE_FLOOR) * logistic
    p_stay = MOVE_FLOOR + (1 - 2 * MOVE_FLOOR) * (1 - logistic)

    prev, nxt, ideal = paddle[:-1], paddle[1:], np.asarray(ideal, float)[:-1]
    aim = ideal + (aim_columns * base.circ_diff(anchors, ideal[:, None])) @ aim_weights
    distance = np.abs(base.circ_diff(aim, prev))                       # how far the move has to go
    shrink = (1 + distance / DISTANCE_SCALE) ** (-2 * distance_power)
    kappa = np.clip(kappa_from_sd(move_sd) * shrink, *KAPPA_LIMITS)
    landing = base._von_mises_logpdf(nxt, aim, kappa)
    if wide_share > 0:
        kappa_wide = np.clip(kappa_from_sd(wide_sd) * shrink, *KAPPA_LIMITS)
        landing = np.logaddexp(np.log1p(-wide_share) + landing,
                               np.log(wide_share) + base._von_mises_logpdf(nxt, aim, kappa_wide))
    moved = np.log(p_move) + landing
    stayed = np.log(p_stay) + base._von_mises_logpdf(nxt, prev, base.KAPPA_NO_MOVE)
    return np.logaddexp(moved, stayed)


def rule_log_density(move, gate, aim, error, values, execution="minimum", lapse=False):
    """Log density (per degree) of each response of a rule model (core/rule.py), one response at a time.

    move: the responses, new paddle location minus old, in degrees.
    gate, aim: each response's gate and aim columns, [response, column].
    error: each response's last error (used by the "nudge" execution term only).
    values: the fitted numbers as reported, in the order gate weights, aim
        weights, min_move_deg (when there is an execution term), move_sd_deg,
        wide_sd_deg, wide_share, distance_power, lapse_share (when lapse).
    """
    from scipy.stats import vonmises
    values = list(values)
    k, j = gate.shape[1], aim.shape[1]
    gate_weights, aim_weights, rest = values[:k], values[k:k + j], values[k + j:]
    min_move = rest.pop(0) if execution else 0.0
    narrow, wide, wide_share, power = rest[:4]
    lapse_share = rest[4] if lapse else 0.0
    out = np.empty(len(move))
    for t in range(len(move)):
        log_odds = sum(w * c for w, c in zip(gate_weights, gate[t]))
        p_move = min(max(1 / (1 + np.exp(-log_odds)), 0.0001), 0.9999)
        intended = sum(w * c for w, c in zip(aim_weights, aim[t]))
        if execution == "minimum":
            executed = np.sign(intended) * np.sqrt(intended ** 2 + min_move ** 2)
        elif execution == "added":
            executed = intended + np.sign(intended) * min_move
        elif execution == "nudge":
            executed = intended + min_move * np.tanh(error[t] / 10.0)
        else:
            executed = intended
        growth = (1 + abs(executed) / DISTANCE_SCALE) ** power
        landing = 0.0
        for share, width in ((1 - wide_share, narrow * growth), (wide_share, wide * growth)):
            kappa = 3283.0 / (1 + width ** 2)
            landing += share * vonmises.pdf(np.deg2rad(move[t] - executed), kappa) * np.pi / 180
        landing = (1 - lapse_share) * landing + lapse_share / 360
        stay = vonmises.pdf(np.deg2rad(move[t]), 3283.0) * np.pi / 180
        out[t] = np.log((1 - p_move) * stay + p_move * landing)
    return out
