"""Random-walk Bayesian model of Foucault, Weber & Hunt (eLife 2026), paddle location only.

Reimplements the main random-walk model of
https://github.com/cedricfoucault/infer-pred (config/model/main/random-walk.yaml,
analysis/infer_pred_model.py, analysis/observation_model.py) in one file.

Two parts:
  1. A learner with no free parameters. It filters the beam locations on a grid
     and returns the reward-maximizing paddle for the next trial.
  2. A response model with three free parameters that gives a probability
     density over the participant's next paddle location.

Paddle width is not predicted. The learner still chooses a width when it
maximizes reward (as in the paper), but only its location is used, and the
response likelihood covers location alone.

All angles are in degrees on the circle [0, 360).
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e, logsumexp, ndtr

# Learner: hidden-state grid and assumed dynamics.
MEAN_GRID = np.arange(0.0, 360.0, 1.0)
SD_LEVELS = np.array([10.0, 30.0])    # observation noise levels
VOL_LEVELS = np.array([10.0, 30.0])   # random-walk step SD levels
P_CHANGE = 1 / 16

# Task: paddle choices and payoffs.
LOC_GRID = np.arange(0, 360, 0.1)
WIDTHS = np.array([60.0, 120.0])
CATCH_REWARD = np.array([10.0, 5.0])  # per width
MISS_REWARD = -10.0

# Response model: concentration of the "did not move" component (about 1 degree SD).
KAPPA_NO_MOVE = 3283.0


def circ_diff(a, b):
    """Signed circular difference a - b, in [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0


def _normal_pdf(x, sd):
    return np.exp(-0.5 * (x / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


# ---------------------------------------------------------------------------
# Learner
# ---------------------------------------------------------------------------

def _transition_parts():
    """Transition factors, each indexed [to, from].

    mean_step[v] is the mean's random-walk matrix when the new volatility is
    VOL_LEVELS[v]. The SD always switches at a change point; the volatility is
    redrawn uniformly from both levels, so it switches half as often.
    """
    step = circ_diff(MEAN_GRID[:, None], MEAN_GRID[None, :])
    mean_step = np.stack([_normal_pdf(step, v) for v in VOL_LEVELS])
    mean_step /= mean_step.sum(axis=1, keepdims=True)
    sd_switch = (1 - P_CHANGE) * np.eye(2) + P_CHANGE * (1 - np.eye(2))
    vol_switch = (1 - P_CHANGE) * np.eye(2) + P_CHANGE * np.full((2, 2), 0.5)
    return mean_step, sd_switch, vol_switch


def predictive_beliefs(obs):
    """Belief over the next trial's hidden state after each observation.

    Returns an array of shape (len(obs), 360, 2, 2) indexed
    [trial, mean, sd, volatility]; entry t is p(h_{t+1} | x_1..x_t).
    """
    mean_step, sd_switch, vol_switch = _transition_parts()
    obs = np.asarray(obs, dtype=float)
    prior = np.full((MEAN_GRID.size, 2, 2), 1 / (MEAN_GRID.size * 4))
    out = np.empty((obs.size, *prior.shape))
    for t, x in enumerate(obs):
        lik = _normal_pdf(circ_diff(x, MEAN_GRID)[:, None], SD_LEVELS[None, :])
        post = prior * lik[:, :, None]
        post /= post.sum()
        # Predict: switch SD and volatility, then step the mean with the new volatility.
        switched = np.einsum("ab,vc,mbc->mav", sd_switch, vol_switch, post)
        prior = np.einsum("vnm,mav->nav", mean_step, switched)
        out[t] = prior
    return out


def _expected_reward_table():
    """Expected reward of each paddle given each (mean, sd).

    Shape (360 * 2, 3600 * 2): rows are (mean, sd) pairs, columns are
    (location, width) pairs, with the last index of each pair varying fastest.
    """
    rel = circ_diff(LOC_GRID[None, :], MEAN_GRID[:, None])           # (mean, loc)
    low = (rel[:, None, :, None] - WIDTHS / 2)                       # (mean, 1, loc, width)
    high = (rel[:, None, :, None] + WIDTHS / 2)
    sd = SD_LEVELS[None, :, None, None]
    cdf = lambda x: ndtr(x / sd)
    # Probability mass of the paddle interval, wrapping around +-180 from the mean.
    center = cdf(high) - cdf(low)
    left_wrap = (cdf(high) - cdf(-180)) + (cdf(180) - cdf(low + 360))
    right_wrap = (cdf(high - 360) - cdf(-180)) + (cdf(180) - cdf(low))
    is_center = (low >= -180) & (high <= 180)
    is_left_wrap = (low < -180) & (high <= 180)
    catch = np.where(is_center, center, np.where(is_left_wrap, left_wrap, right_wrap))
    reward = CATCH_REWARD * catch + MISS_REWARD * (1 - catch)
    return reward.reshape(MEAN_GRID.size * 2, LOC_GRID.size * 2)


_REWARD_TABLE = None


def ideal_paddle(obs):
    """Reward-maximizing paddle for the next trial after each observation.

    Returns (location, width), each of shape (len(obs),). Entry t is the
    paddle for trial t + 1, chosen after seeing obs[t].
    """
    global _REWARD_TABLE
    if _REWARD_TABLE is None:
        _REWARD_TABLE = _expected_reward_table()
    beliefs = predictive_beliefs(obs).sum(axis=3)                    # drop volatility
    # macOS Accelerate raises spurious floating-point warnings in matmul; the result is finite.
    with np.errstate(all="ignore"):
        expected = beliefs.reshape(len(beliefs), -1) @ _REWARD_TABLE
    best = expected.argmax(axis=1)
    return LOC_GRID[best // 2], WIDTHS[best % 2]


# ---------------------------------------------------------------------------
# Response model (location only)
# ---------------------------------------------------------------------------

def kappa_from_circular_sd(sd_deg):
    """Von Mises concentration with the given circular SD in degrees."""
    sd_rad = np.deg2rad(sd_deg)
    target = np.exp(-0.5 * sd_rad ** 2)
    f = lambda kappa: i1e(kappa) / i0e(kappa) - target
    upper = max(1.0, 2.0 / sd_rad ** 2)
    while f(upper) < 0:
        upper *= 2.0
    return brentq(f, 1e-12, upper)


def _von_mises_logpdf(angle, center, kappa):
    """Log density per degree."""
    delta = np.deg2rad(circ_diff(angle, center))
    log_i0 = np.log(i0e(kappa)) + kappa
    return kappa * np.cos(delta) - np.log(2 * np.pi) - log_i0 + np.log(np.pi / 180)


def location_log_likelihood(obs, paddle, ideal, sigma_resp, p_stay_lapse, move_sd_deg):
    """Log density of each next paddle location within one block.

    obs, paddle: the block's beam and paddle locations, length n.
    ideal: ideal next location after each observation (from ideal_paddle), length n.
    Returns n - 1 values; entry t scores paddle[t + 1].

    The paddle moves with a probability that grows with the last miss
    |obs[t] - paddle[t]|. If it moves, it lands near ideal[t]; otherwise it
    stays near paddle[t].
    """
    prev, nxt = paddle[:-1], paddle[1:]
    miss = np.abs(circ_diff(obs[:-1], prev))
    p_move = (1 - p_stay_lapse) * (ndtr(miss / sigma_resp) - 0.5) / (ndtr(180 / sigma_resp) - 0.5)
    kappa_move = kappa_from_circular_sd(move_sd_deg)
    with np.errstate(divide="ignore"):
        moved = np.log(p_move) + _von_mises_logpdf(nxt, ideal[:-1], kappa_move)
        stayed = np.log1p(-p_move) + _von_mises_logpdf(nxt, prev, KAPPA_NO_MOVE)
    return logsumexp(np.stack([moved, stayed]), axis=0)
