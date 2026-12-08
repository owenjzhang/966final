"""A fast bell-curve version of the constant-noise learner, for rules the engine cannot express.

The engine's learner keeps a belief over 360 possible means. For the
constant-noise learner (one noise SD, one drift SD) that belief is very nearly
a bell curve, so it can be tracked with two numbers, a centre and a variance.
That is what this does, on the circle. It is an approximation (verify.py
measures how good), but it is thousands of times faster than the exact
definition and, unlike the engine, it lets the evidence multiplier and the
confidence power of a trial depend on anything, including quantities that
come from the learner itself on that trial (its surprise, the reward it
expected), and it lets the learner's parameters be optimized smoothly.

One trial, in order:
  1. Before the beam: the learner expects it at pred_mean, give or take pred_sd.
     From that: surprise at the beam, the points it expected from the
     participant's actual paddle, the reward prediction error.
  2. Update on the beam, with the beam's likelihood raised to `evidence`
     (1 = the plain learner; above 1 = a bigger correction).
  3. Raise the updated belief to `power` (above 1 sharpens it, below 1 flattens it).
  4. Drift: the variance grows by drift_sd squared.
The ideal paddle location for the next trial is the belief's centre.

`evidence` and `power` can each be: None (1 everywhere), an array [block, trial],
or a function q -> array [block] called once per trial with the dict q of that
trial's quantities from step 1 (all arrays [block]):
    t, x (the beam), paddle, width, hit, received, expected_points, rpe,
    pred_mean, pred_sd, surprise, z (signed error / pred_sd), flat
`flat` is True while the belief is still flat (a block's first trial): there
pred_mean is the participant's paddle location (a placeholder), pred_sd is the
SD of a uniform spread, and surprise and expected_points are exact for a flat belief.

Two entry points:
  run(...)        rules are arbitrary Python (arrays or functions). About 3 ms for one
                  participant's 15 blocks; fine for one-off runs, slow inside a fit.
  run_fast(...)   compiled; about 60 times faster. Rules are restricted to
                  log(multiplier) = a data-only array + a weighted sum of the learner's own
                  quantities on that trial (TERMS). Use this inside fits.
Both return the same outputs and agree to rounding (verify.py checks it).
"""

import math

import numpy as np
from numba import njit
from scipy.special import ndtr

from .protocol import MISS_POINTS, circ_diff

DRIFT_SD = 15.0
UNIFORM_SD = 360.0 / np.sqrt(12.0)
_WRAPS = np.array([-360.0, 0.0, 360.0])


def _density(d, sd):
    """Density per degree of a bell curve wrapped onto the circle, at distance d from its centre."""
    z = (d[..., None] + _WRAPS) / sd[..., None]
    wrapped = (np.exp(-0.5 * z ** 2)).sum(axis=-1) / (sd * np.sqrt(2 * np.pi))
    return np.maximum(wrapped, 1e-300)


def _catch(d, half, sd):
    """Chance the paddle catches the beam; d is the paddle's centre minus the expected beam location."""
    lo = (d[..., None] - half[..., None] + _WRAPS) / sd[..., None]
    hi = (d[..., None] + half[..., None] + _WRAPS) / sd[..., None]
    return np.clip((ndtr(hi) - ndtr(lo)).sum(axis=-1), 0.0, 1.0)


def run(obs, paddle, width, noise_sd, drift_sd=DRIFT_SD, evidence=None, power=None, round_ideal=False):
    """Run the learner over some blocks. obs, paddle, width: [block, trial].

    Returns a dict of [block, trial] arrays: pred_mean, pred_sd, surprise,
    expected_points, received, rpe, z (all for trial t, before its beam),
    evidence, power (what was applied on trial t), post_sd (the belief's SD
    after steps 2 and 3), and ideal (the ideal paddle location for trial t + 1).
    round_ideal=True rounds ideal to the engine's 0.1-degree grid; leave it off
    when optimizing learner parameters, so the fit is smooth.
    """
    obs, paddle, width = (np.atleast_2d(np.asarray(a, float)) for a in (obs, paddle, width))
    n_blocks, n_trials = obs.shape
    half = width / 2
    catch_points = np.where(width > 90, 5.0, 10.0)
    hit = np.abs(circ_diff(obs, paddle)) < half
    received = np.where(hit, catch_points, MISS_POINTS)
    keys = ("pred_mean", "pred_sd", "surprise", "expected_points", "rpe", "z", "evidence", "power", "post_sd", "ideal")
    out = {k: np.empty(obs.shape) for k in keys}
    out["received"] = received
    noise_var = float(noise_sd) ** 2
    mu = paddle[:, 0].copy()
    var = np.full(n_blocks, np.inf)          # flat belief
    as_rule = lambda r: r if callable(r) else (lambda q, r=r: 1.0 if r is None else np.asarray(r)[:, q["t"]])
    evidence_rule, power_rule = as_rule(evidence), as_rule(power)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for t in range(n_trials):
            x = obs[:, t]
            flat = ~np.isfinite(var)
            centre = np.where(flat, paddle[:, t], mu)
            pred_sd = np.where(flat, UNIFORM_SD, np.sqrt(np.where(flat, 0.0, var) + noise_var))
            d = circ_diff(x, centre)
            surprise = np.where(flat, np.log(360.0), -np.log(_density(d, pred_sd)))
            p_catch = np.where(flat, width[:, t] / 360.0, _catch(circ_diff(paddle[:, t], centre), half[:, t], pred_sd))
            expected = catch_points[:, t] * p_catch + MISS_POINTS * (1 - p_catch)
            q = dict(t=t, x=x, paddle=paddle[:, t], width=width[:, t], hit=hit[:, t], received=received[:, t],
                     expected_points=expected, rpe=received[:, t] - expected, pred_mean=centre, pred_sd=pred_sd,
                     surprise=surprise, z=d / pred_sd, flat=flat)
            beta = np.broadcast_to(np.asarray(evidence_rule(q), float), (n_blocks,))
            gamma = np.broadcast_to(np.asarray(power_rule(q), float), (n_blocks,))
            # Step 2: update. From a flat belief the result is the beam's own likelihood.
            beam_var = noise_var / beta                       # infinite when beta is 0: the beam is ignored
            gain = np.where(flat, 1.0, var / (var + beam_var))
            gain = np.where(np.isfinite(beam_var), gain, 0.0)
            mu = np.where(flat & (gain == 0), mu, (centre + gain * d) % 360.0)
            post_var = np.where(flat, beam_var, (1 - gain) * var)
            # Step 3: confidence power. Step 4: drift.
            post_var = post_var / gamma
            var = post_var + drift_sd ** 2
            for k, v in (("pred_mean", centre), ("pred_sd", pred_sd), ("surprise", surprise),
                         ("expected_points", expected), ("rpe", q["rpe"]), ("z", q["z"]),
                         ("evidence", beta), ("power", gamma), ("post_sd", np.sqrt(post_var)), ("ideal", mu)):
                out[k][:, t] = v
    if round_ideal:
        out["ideal"] = np.round(out["ideal"] * 10) / 10 % 360.0
    return out


# ---------------------------------------------------------------------------
# The compiled version
# ---------------------------------------------------------------------------

# The learner's own quantities on a trial that a run_fast rule may use, in this order.
TERMS = (
    "rpe10",       # reward prediction error in tens of points: (received - expected) / 10
    "gain10",      # its positive part: better than expected
    "loss10",      # its negative part, as a positive number: worse than expected
    "surprise",    # minus log density of the beam under the learner's prediction, minus log(360)
                   # (so 0 means "as surprising as under a flat belief"; typical values -1.5 to +2)
    "abs_z",       # |beam - expected location| / pred_sd
    "received10",  # points received / 10: 1, 0.5 or -1
    "expected10",  # points the learner expected from the paddle / 10
)
_LOG360 = math.log(360.0)


@njit(cache=True)
def _cd(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


@njit(cache=True)
def _phi(x):
    return 0.5 * (1.0 + math.erf(x * 0.7071067811865476))


@njit(cache=True)
def _kernel(obs, paddle, width, noise_var, drift_var, log_ev, ev_coef, log_pw, pw_coef, out):
    n_blocks, n_trials = obs.shape
    terms = np.empty(7)
    for b in range(n_blocks):
        flat = True
        mu = paddle[b, 0]
        var = 0.0
        for t in range(n_trials):
            x = obs[b, t]
            half = width[b, t] / 2
            catch_points = 5.0 if width[b, t] > 90 else 10.0
            received = catch_points if abs(_cd(x, paddle[b, t])) < half else -10.0
            if flat:
                centre = paddle[b, t]
                pred_sd = 103.92304845413264
                d = _cd(x, centre)
                surprise = _LOG360
                p_catch = width[b, t] / 360.0
            else:
                centre = mu
                pred_sd = math.sqrt(var + noise_var)
                d = _cd(x, centre)
                dp = _cd(paddle[b, t], centre)
                density = 0.0
                p_catch = 0.0
                for wrap in (-360.0, 0.0, 360.0):
                    z = (d + wrap) / pred_sd
                    density += math.exp(-0.5 * z * z)
                    p_catch += _phi((dp + half + wrap) / pred_sd) - _phi((dp - half + wrap) / pred_sd)
                density = max(density / (pred_sd * 2.5066282746310002), 1e-300)
                surprise = -math.log(density)
                p_catch = min(max(p_catch, 0.0), 1.0)
            expected = catch_points * p_catch - 10.0 * (1 - p_catch)
            rpe = received - expected
            terms[0] = rpe / 10
            terms[1] = max(rpe, 0.0) / 10
            terms[2] = max(-rpe, 0.0) / 10
            terms[3] = surprise - _LOG360
            terms[4] = abs(d) / pred_sd
            terms[5] = received / 10
            terms[6] = expected / 10
            log_beta = log_ev[b, t]
            log_gamma = log_pw[b, t]
            for k in range(7):
                log_beta += ev_coef[k] * terms[k]
                log_gamma += pw_coef[k] * terms[k]
            beta = math.exp(min(max(log_beta, -50.0), 50.0))
            gamma = math.exp(min(max(log_gamma, -50.0), 50.0))
            beam_var = noise_var / beta
            if flat:
                mu = x % 360.0
                post_var = beam_var
                flat = False
            else:
                gain = var / (var + beam_var)
                mu = (centre + gain * d) % 360.0
                post_var = (1 - gain) * var
            post_var = post_var / gamma
            var = post_var + drift_var
            out[0, b, t] = centre
            out[1, b, t] = pred_sd
            out[2, b, t] = surprise
            out[3, b, t] = expected
            out[4, b, t] = rpe
            out[5, b, t] = d / pred_sd
            out[6, b, t] = beta
            out[7, b, t] = gamma
            out[8, b, t] = math.sqrt(post_var)
            out[9, b, t] = mu
            out[10, b, t] = received


_OUT_KEYS = ("pred_mean", "pred_sd", "surprise", "expected_points", "rpe", "z", "evidence", "power", "post_sd",
             "ideal", "received")


def _rule(log_base, terms, shape):
    base = np.zeros(shape) if log_base is None else np.ascontiguousarray(np.broadcast_to(np.asarray(log_base, float), shape))
    coef = np.zeros(len(TERMS))
    for name, value in (terms or {}).items():
        coef[TERMS.index(name)] = value
    return base, coef


def run_fast(obs, paddle, width, noise_sd, drift_sd=DRIFT_SD, log_evidence=None, evidence_terms=None,
             log_power=None, power_terms=None, round_ideal=False):
    """The same learner as run(), compiled, with rules of a fixed form.

    On each trial
        log(evidence multiplier) = log_evidence + sum of evidence_terms[name] * (that quantity on this trial)
        log(confidence power)    = log_power    + sum of power_terms[name]    * (that quantity on this trial)
    log_evidence, log_power: None (0), a number, or an array [block, trial] built
    from the data alone (for example log(m) on missed trials and 0 on caught ones).
    evidence_terms, power_terms: dicts {name: weight} over TERMS, the learner's own
    quantities on that trial, in the units listed there. Everything left out is 0,
    which is the plain learner.
    Returns the same dict as run().
    """
    obs, paddle, width = (np.ascontiguousarray(np.atleast_2d(np.asarray(a, float))) for a in (obs, paddle, width))
    log_ev, ev_coef = _rule(log_evidence, evidence_terms, obs.shape)
    log_pw, pw_coef = _rule(log_power, power_terms, obs.shape)
    out = np.empty((len(_OUT_KEYS), *obs.shape))
    _kernel(obs, paddle, width, float(noise_sd) ** 2, float(drift_sd) ** 2, log_ev, ev_coef, log_pw, pw_coef, out)
    result = dict(zip(_OUT_KEYS, out))
    if round_ideal:
        result["ideal"] = np.round(result["ideal"] * 10) / 10 % 360.0
    return result


def wide_share(q, noise_sd, limit=45.0):
    """Share of trials on which the belief, before the beam, was wider than `limit` degrees (SD).

    The bell-curve learner matches the engine's grid learner exactly while the
    belief stays narrower than about 30 degrees, and starts to depart beyond
    about 45, because a wide belief wraps around the circle and stops being a
    bell curve. Plain learners and evidence multipliers never get there;
    strong flattening (confidence powers well below 1) with a large noise SD does.
    Check this for any fitted rule that flattens the belief: above a few percent,
    treat differences smaller than about 0.003 in log loss as unreliable.
    A block's first trial (flat belief by definition) is not counted.
    """
    belief_sd = np.sqrt(np.maximum(q["pred_sd"][:, 1:] ** 2 - float(noise_sd) ** 2, 0.0))
    return float(np.mean(belief_sd > limit))
