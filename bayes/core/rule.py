"""Rule models: the paddle is shifted by a rule applied to what just happened. No Bayesian learner.

A rule model predicts each response (the paddle's location for the next trial)
from the paddle's current location and a handful of numbers computed from the
block so far. It has three parts, each a short list of fitted numbers:

1. Whether the paddle moves. The log odds of moving are a weighted sum of
   "gate" columns (one fitted weight per column), exactly as in the engine's
   column model. The chance of moving is kept between 0.0001 and 0.9999.
2. Where a move is aimed. The intended shift, in degrees from the paddle's
   current location, is a weighted sum of "aim" columns (one fitted weight per
   column). With a single column equal to the last error this is "shift the
   paddle by a fixed share of the error".
   An optional execution term then turns the intended shift into the shift
   that is carried out. "minimum": the executed distance is
   sqrt(intended**2 + min_move_deg**2), so very small moves do not happen and
   long moves are unchanged. (Half the participants moved the paddle with the
   arrow keys, where one tap already moves it several degrees.)
3. How a move scatters around its aim. Two widths, a narrow one (move_sd_deg)
   and a wide one (wide_sd_deg) that holds a share of the landings
   (wide_share). Both grow with the length of the move as
   (1 + distance / 15) ** distance_power.

A response that stays is a spike on the current location with concentration
3283 (about 1 degree), the same convention as every other model here. A width
w is turned into a von Mises concentration as 3283 / (1 + w**2): the width
with 1 degree added in quadrature, so nothing is ever sharper than the spike.

Fitting is by maximum likelihood on a fold's training blocks with a mild
penalty, PENALTY / 2 times the sum of squared gate and aim weights, the same
for everyone (L-BFGS with exact gradients, from several starts).

    data = engine.load_data()
    trials = rule.Trials(data)                    # ready-made columns
    model = rule.Rule(gate, gate_names, aim, aim_names, aim_starts)
    fit = rule.cross_validate(data, [model])      # the project's five folds
    rule.run_model(folder, build)                 # fit, print, write results.json

reference.rule_log_density is the slow plain definition of the density;
check.py compares the two.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # the parallelism is over participants, one thread each

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit, i0e, i1e  # noqa: E402

from . import engine  # noqa: E402

N_FOLDS = engine.N_FOLDS
N_INNER = 4            # inner folds, inside a fold's 12 training blocks, for choosing between designs
KAPPA_MAX = 3283.0     # concentration of a response that stays; nothing is sharper
D2R = np.pi / 180.0
LOG_DEG = np.log(D2R)  # densities are per degree
LOGIT_CLIP = float(np.log(0.9999 / 0.0001))  # the chance of moving stays in [0.0001, 0.9999]
PENALTY = 0.1          # strength of the pull of gate and aim weights toward 0
DISTANCE_SCALE = 15.0  # degrees; scatter grows as (1 + distance / 15) ** distance_power
NUDGE_SCALE = 10.0     # degrees; the "nudge" execution term saturates at errors of about this size
NEUTRAL_FRACTION = 0.6  # where the recent update fraction starts in every block

GATE_BOUND = 12.0
AIM_BOUND = 3.0
EXECUTIONS = (None, "minimum", "added", "nudge")
SCATTER_NAMES = ("move_sd_deg", "wide_sd_deg", "wide_share", "distance_power")
# Inner coordinates of the scatter: log narrow width, log(wide / narrow), log odds of the wide share, power.
SCATTER_BOUNDS = ((np.log(0.3), np.log(60.0)), (0.2, 5.0), (-8.0, 3.0), (-0.5, 2.5))
MIN_MOVE_BOUNDS = (np.log(0.01), np.log(40.0))
LAPSE_BOUNDS = (-12.0, -1.0)
# Each fit starts from these scatters and execution sizes (crossed with the rule's aim starts).
STARTS = ((3.0, 3.0, 0.2, 0.5, 3.0), (6.0, 2.5, 0.1, 0.0, 8.0))  # narrow, wide / narrow, share, power, min move


# ---------------------------------------------------------------------------
# Ready-made columns
# ---------------------------------------------------------------------------

class Trials:
    """What is known when each response is made. Arrays are [subject, block, response].

    Response t of a block is the choice of the paddle's location for trial
    t + 1, made after trial t's beam (t = 0..98). Everything here uses only
    trials 0..t of the same block, except `move`, which is the response itself.
    """

    def __init__(self, data):
        paddle, obs = data.paddle, data.obs
        self.move = engine.circ_diff(paddle[:, :, 1:], paddle[:, :, :-1])  # the response: new minus old location
        self.moved = np.abs(self.move) > 1e-9
        self.error = engine.circ_diff(obs, paddle)[:, :, :-1]              # last beam minus the paddle
        self.half = data.width[:, :, :-1] / 2                               # half the paddle's width
        self.size = np.abs(self.error)
        self.relative = self.size / self.half                               # error in half paddle widths
        self.caught = (self.size < self.half).astype(float)
        self.wide = (self.half > 45).astype(float)
        self.one = np.ones(self.error.shape)
        # Whether the previous response was a move (0 for a block's first response).
        self.moved_last = np.zeros(self.error.shape)
        self.moved_last[:, :, 1:] = self.moved[:, :, :-1]
        # Length of the run of stays that ends at the previous response.
        self.stay_run = np.zeros(self.error.shape)
        for t in range(1, self.error.shape[2]):
            self.stay_run[:, :, t] = np.where(self.moved[:, :, t - 1], 0.0, self.stay_run[:, :, t - 1] + 1)

    def split_at(self, edge):
        """The error cut at `edge` degrees from the paddle's centre: the part inside, the part beyond."""
        sign = np.sign(self.error)
        return sign * np.minimum(self.size, edge), sign * np.maximum(self.size - edge, 0.0)

    def stay_rate(self, memory):
        """Share of recent responses that were stays: a running average with a memory of about `memory` responses."""
        rate = np.zeros(self.error.shape)
        current = np.full(self.error.shape[:2], 0.3)
        for t in range(1, self.error.shape[2]):
            current = current + ((~self.moved[:, :, t - 1]).astype(float) - current) / memory
            rate[:, :, t] = current
        rate[:, :, 0] = 0.3
        return rate

    def recent_fraction(self, memory, minimum_error=5.0):
        """The person's own recent update fraction: move / error, averaged over about the last `memory` moves.

        Only moves made after an error larger than `minimum_error` degrees
        count, each fraction is kept between -0.5 and 1.5, and every block
        starts at NEUTRAL_FRACTION. Stays leave it unchanged.
        """
        recent = np.zeros(self.error.shape)
        current = np.full(self.error.shape[:2], NEUTRAL_FRACTION)
        recent[:, :, 0] = current
        for t in range(1, self.error.shape[2]):
            counts = self.moved[:, :, t - 1] & (self.size[:, :, t - 1] > minimum_error)
            safe = np.where(counts, self.error[:, :, t - 1], 1.0)
            fraction = np.clip(self.move[:, :, t - 1] / safe, -0.5, 1.5)
            current = np.where(counts, current + (fraction - current) / memory, current)
            recent[:, :, t] = current
        return recent


def keyboard_users(data):
    """True for participants whose moves are all multiples of 1.5 degrees (the arrow keys' step)."""
    move = Trials(data).move
    steps = move / 1.5
    on_grid = np.abs(steps - np.round(steps)) < 1e-6
    moved = np.abs(move) > 1e-9
    return (on_grid & moved).sum(axis=(1, 2)) / np.maximum(moved.sum(axis=(1, 2)), 1) > 0.9


# ---------------------------------------------------------------------------
# A rule and its density
# ---------------------------------------------------------------------------

@dataclass
class Rule:
    """One rule model. Column arrays are [subject, block, response, column]."""
    gate: np.ndarray            # columns whose weighted sum is the log odds of moving
    gate_names: tuple
    aim: np.ndarray             # columns (degrees) whose weighted sum is the intended shift
    aim_names: tuple
    aim_starts: tuple = ()      # dicts {aim name: starting weight}; missing names start at 0
    execution: str = "minimum"  # None, "minimum", "added" or "nudge" (see _executed)
    error: np.ndarray = None    # [subject, block, response]; needed by "nudge" only
    lapse: bool = False         # a flat component over the whole circle among the moves
    penalty: float = PENALTY
    label: str = ""             # recorded in results when a model chooses between several rules

    @property
    def names(self):
        """Names of the fitted numbers, in the order of a parameter vector."""
        execution = ("min_move_deg",) if self.execution else ()
        return (*self.gate_names, *self.aim_names, *execution, *SCATTER_NAMES, *(("lapse_share",) if self.lapse else ()))

    def rows(self, s, blocks, trials):
        """Participant s's responses in the given blocks, flattened, as the arrays the density needs."""
        error = self.error if self.error is not None else trials.error
        flat = lambda x: x[s][blocks].reshape(-1, *x.shape[3:])
        return flat(trials.move), flat(self.gate), flat(self.aim), flat(error)


def _layout(rule):
    k, j = len(rule.gate_names), len(rule.aim_names)
    m = k + j if rule.execution else None
    sc = k + j + (1 if rule.execution else 0)
    return k, j, m, sc


def _executed(rule, shift, log_m, error):
    """Executed shift, and its derivatives with respect to the intended shift and to log(min_move_deg)."""
    if not rule.execution:
        return shift, np.ones_like(shift), None
    m = np.exp(log_m)
    sign = np.sign(shift)
    if rule.execution == "minimum":   # distance sqrt(intended^2 + m^2), same direction
        root = np.sqrt(shift * shift + m * m)
        return sign * root, np.abs(shift) / root, sign * m * m / root
    if rule.execution == "added":     # distance intended + m
        return shift + m * sign, np.ones_like(shift), m * sign
    if rule.execution == "nudge":     # a fixed extra step toward the beam, fading out for tiny errors
        step = np.tanh(error / NUDGE_SCALE)
        return shift + m * step, np.ones_like(shift), m * step
    raise ValueError(rule.execution)


def _dot(a, b):
    """a @ b. (macOS's Accelerate raises spurious floating-point warnings in matmul; the results are finite.)"""
    with np.errstate(all="ignore"):
        return a @ b


def _log_von_mises(c_minus_1, kappa):
    return kappa * c_minus_1 - np.log(2 * np.pi * i0e(kappa)) + LOG_DEG


def log_density(rule, theta, rows, want_grad=False):
    """Log density (per degree) of each response in rows, at inner coordinates theta.

    With want_grad, also the gradient of each response's log density, [response, parameter].
    """
    move, gate, aim, error = rows
    k, j, m, sc = _layout(rule)
    eta_raw = _dot(gate, theta[:k])
    eta = np.clip(eta_raw, -LOGIT_CLIP, LOGIT_CLIP)
    log_p_move, log_p_stay = -np.logaddexp(0.0, -eta), -np.logaddexp(0.0, eta)
    shift = _dot(aim, theta[k:k + j])
    mu, dmu_dshift, dmu_dlogm = _executed(rule, shift, theta[m] if rule.execution else None, error)
    log_narrow, rho, omega, power = theta[sc:sc + 4]
    distance = np.abs(mu)
    growth = np.log1p(distance / DISTANCE_SCALE)
    var_n = np.exp(2 * (log_narrow + power * growth))
    var_w = var_n * np.exp(2 * rho)
    kap_n, kap_w = KAPPA_MAX / (1 + var_n), KAPPA_MAX / (1 + var_w)
    delta = (move - mu) * D2R
    c1 = np.cos(delta) - 1.0
    log_w, log_1w = -np.logaddexp(0.0, -omega), -np.logaddexp(0.0, omega)
    parts = [log_p_stay + _log_von_mises(np.cos(move * D2R) - 1.0, KAPPA_MAX),
             log_p_move + log_1w + _log_von_mises(c1, kap_n),
             log_p_move + log_w + _log_von_mises(c1, kap_w)]
    if rule.lapse:
        lam = theta[sc + 4]
        log_eps, log_1eps = -np.logaddexp(0.0, -lam), -np.logaddexp(0.0, lam)
        parts[1] += log_1eps
        parts[2] += log_1eps
        parts.append(log_p_move + log_eps - np.log(360.0))
    parts = np.stack(parts, axis=1)
    top = parts.max(axis=1)
    total = top + np.log(np.exp(parts - top[:, None]).sum(axis=1))
    if not want_grad:
        return total

    share = np.exp(parts - total[:, None])       # each component's share of the response's density
    r_n, r_w = share[:, 1], share[:, 2]
    r_move = 1.0 - share[:, 0]
    grad = np.zeros((len(move), len(theta)))
    d_eta = np.where(np.abs(eta_raw) < LOGIT_CLIP, r_move - np.exp(log_p_move), 0.0)
    grad[:, :k] = gate * d_eta[:, None]
    # Widths: d log f / d kappa = cos(delta) - I1(kappa) / I0(kappa); d kappa / d log width = -2 kappa var / (1 + var).
    h_n = r_n * (c1 + 1.0 - i1e(kap_n) / i0e(kap_n)) * (-2.0 * kap_n * var_n / (1 + var_n))
    h_w = r_w * (c1 + 1.0 - i1e(kap_w) / i0e(kap_w)) * (-2.0 * kap_w * var_w / (1 + var_w))
    d_mu = (r_n * kap_n + r_w * kap_w) * np.sin(delta) * D2R \
        + (h_n + h_w) * power / (DISTANCE_SCALE + distance) * np.sign(mu)
    grad[:, k:k + j] = aim * (d_mu * dmu_dshift)[:, None]
    if rule.execution:
        grad[:, m] = d_mu * dmu_dlogm
    grad[:, sc] = h_n + h_w
    grad[:, sc + 1] = h_w
    grad[:, sc + 2] = r_w - np.exp(log_w) * (r_n + r_w)
    grad[:, sc + 3] = (h_n + h_w) * growth
    if rule.lapse:
        grad[:, sc + 4] = share[:, 3] - np.exp(log_eps) * r_move
    return total, grad


def predict(rule, theta, rows):
    """What the rule predicts for each response in rows, piece by piece.

    Returns a dict of arrays: p_move (the chance of moving), intended (the
    intended shift), executed (the shift a move is aimed at after the
    execution term), narrow_width and wide_width (the two scatter widths at
    that distance, degrees) and wide_share.
    """
    move, gate, aim, error = rows
    k, j, m, sc = _layout(rule)
    eta = np.clip(_dot(gate, theta[:k]), -LOGIT_CLIP, LOGIT_CLIP)
    intended = _dot(aim, theta[k:k + j])
    executed = _executed(rule, intended, theta[m] if rule.execution else None, error)[0]
    log_narrow, rho, omega, power = theta[sc:sc + 4]
    narrow = np.exp(log_narrow + power * np.log1p(np.abs(executed) / DISTANCE_SCALE))
    return {"p_move": expit(eta), "intended": intended, "executed": executed, "narrow_width": narrow,
            "wide_width": narrow * np.exp(rho), "wide_share": np.full(len(move), expit(omega))}


def report(rule, theta):
    """Inner coordinates turned into the fitted numbers that are reported (same order as rule.names)."""
    k, j, m, sc = _layout(rule)
    out = list(theta[:k + j])
    if rule.execution:
        out.append(np.exp(theta[m]))
    out += [np.exp(theta[sc]), np.exp(theta[sc] + theta[sc + 1]), expit(theta[sc + 2]), theta[sc + 3]]
    if rule.lapse:
        out.append(expit(theta[sc + 4]))
    return np.array(out)


def inner(rule, values):
    """Reported fitted numbers turned back into inner coordinates."""
    values = np.asarray(values, float)
    k, j, m, sc = _layout(rule)
    theta = np.zeros(len(rule.names))
    theta[:k + j] = values[:k + j]
    if rule.execution:
        theta[m] = np.log(values[m])
    narrow, wide, share, power = values[sc:sc + 4]
    theta[sc:sc + 4] = np.log(narrow), np.log(wide / narrow), np.log(share / (1 - share)), power
    if rule.lapse:
        theta[sc + 4] = np.log(values[sc + 4] / (1 - values[sc + 4]))
    return theta


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _bounds(rule):
    k, j, m, sc = _layout(rule)
    bounds = [(-GATE_BOUND, GATE_BOUND)] * k + [(-AIM_BOUND, AIM_BOUND)] * j
    if rule.execution:
        bounds.append(MIN_MOVE_BOUNDS)
    bounds += list(SCATTER_BOUNDS)
    if rule.lapse:
        bounds.append(LAPSE_BOUNDS)
    return bounds


def _gate_start(rule, rows):
    """Gate weights from a plain logistic fit of moved-or-not: nearly the final answer, so every start shares it."""
    move, gate = rows[0], rows[1]
    sign = np.where(np.abs(move) > 1e-9, 1.0, -1.0)

    def objective(w):
        z = sign * _dot(gate, w)
        return np.logaddexp(0.0, -z).sum() + 0.5 * rule.penalty * w @ w, -_dot(gate.T, sign * expit(-z)) + rule.penalty * w

    k = gate.shape[1]
    return minimize(objective, np.zeros(k), jac=True, method="L-BFGS-B", bounds=[(-GATE_BOUND, GATE_BOUND)] * k).x


def fit(rule, rows, starts=STARTS):
    """Penalised maximum likelihood on rows. Returns (inner coordinates, summed log likelihood without the penalty)."""
    k, j, m, sc = _layout(rule)
    penalised = np.zeros(len(rule.names))
    penalised[:k + j] = rule.penalty

    def objective(theta):
        ll, grad = log_density(rule, theta, rows, want_grad=True)
        return -ll.sum() + 0.5 * penalised @ (theta * theta), -grad.sum(axis=0) + penalised * theta

    gate_start = _gate_start(rule, rows)
    bounds = _bounds(rule)
    best = None
    for aim_start in (rule.aim_starts or ({},)):
        for narrow, ratio, share, power, min_move in starts:
            theta = np.zeros(len(rule.names))
            theta[:k] = gate_start
            theta[k:k + j] = [aim_start.get(name, 0.0) for name in rule.aim_names]
            if rule.execution:
                theta[m] = np.log(min_move)
            theta[sc:sc + 4] = np.log(narrow), np.log(ratio), np.log(share / (1 - share)), power
            if rule.lapse:
                theta[sc + 4] = -5.0
            found = minimize(objective, theta, jac=True, method="L-BFGS-B", bounds=bounds,
                             options={"maxiter": 500, "maxfun": 700, "ftol": 1e-10, "gtol": 1e-6})
            if best is None or found.fun < best.fun:
                best = found
    return best.x, float(log_density(rule, best.x, rows).sum())


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

@dataclass
class Fit:
    params: np.ndarray       # [subject, fold, number]: the fitted numbers, in rule.names order
    chosen: np.ndarray       # [subject, fold]: which of the candidate rules the fold's training blocks chose
    heldout: np.ndarray      # [subject, block, response]: held-out log density of every response
    train_ll: np.ndarray     # [subject, fold]: summed log likelihood of the fold's training blocks
    seconds: float = 0.0

    @property
    def losses(self):
        """Held-out log loss of each participant."""
        return -self.heldout.mean(axis=(1, 2))


def _subject(rules, trials, s, n_blocks):
    """All five folds of one participant: fit each candidate rule, keep the best training fit, score the held-out blocks."""
    blocks = np.arange(n_blocks)
    n_numbers = max(len(rule.names) for rule in rules)
    params = np.full((N_FOLDS, n_numbers), np.nan)
    chosen, train_ll = np.zeros(N_FOLDS, int), np.zeros(N_FOLDS)
    heldout = np.zeros(trials.move.shape[1:])
    for f in range(N_FOLDS):
        train, test = blocks[blocks % N_FOLDS != f], blocks[blocks % N_FOLDS == f]
        best = None
        for index, rule in enumerate(rules):
            theta, ll = fit(rule, rule.rows(s, train, trials))
            score = ll - 0.5 * rule.penalty * (theta[:len(rule.gate_names) + len(rule.aim_names)] ** 2).sum()
            if best is None or score > best[0]:
                best = (score, index, theta, ll)
        _, index, theta, ll = best
        rule = rules[index]
        params[f, :len(rule.names)] = report(rule, theta)
        chosen[f], train_ll[f] = index, ll
        heldout[test] = log_density(rule, theta, rule.rows(s, test, trials)).reshape(len(test), -1)
    return params, chosen, heldout, train_ll


def cross_validate(data, rules, n_jobs=engine.N_THREADS):
    """The project's five folds (fold f holds out blocks f, f + 5, f + 10), fitted per participant.

    rules: one Rule, or several candidates that differ in a setting that is
    not fitted by gradient (for example a learner's noise SD); each fold then
    keeps the candidate that fits its training blocks best.
    """
    rules = [rules] if isinstance(rules, Rule) else list(rules)
    trials = Trials(data)
    start = time.time()
    done = Parallel(n_jobs=n_jobs)(delayed(_subject)(rules, trials, s, data.obs.shape[1]) for s in range(len(data.ids)))
    params, chosen, heldout, train_ll = (np.array(x) for x in zip(*done))
    return Fit(params, chosen, heldout, train_ll, time.time() - start)


def _subject_inner(rule, trials, s, n_blocks):
    blocks = np.arange(n_blocks)
    total, count = 0.0, 0
    for f in range(N_FOLDS):
        train = blocks[blocks % N_FOLDS != f]
        for g in range(N_INNER):
            test = train[g::N_INNER]
            keep = np.setdiff1d(train, test)
            theta, _ = fit(rule, rule.rows(s, keep, trials))
            ll = log_density(rule, theta, rule.rows(s, test, trials))
            total, count = total + ll.sum(), count + ll.size
    return -total / count


def inner_scores(data, rule, n_jobs=engine.N_THREADS):
    """Each participant's inner cross-validated log loss, for choosing between designs.

    Inside every fold's 12 training blocks, 4 inner folds of 3 blocks each
    are held out in turn. The fold's own held-out blocks are never touched.
    """
    trials = Trials(data)
    return np.array(Parallel(n_jobs=n_jobs)(
        delayed(_subject_inner)(rule, trials, s, data.obs.shape[1]) for s in range(len(data.ids))))


# ---------------------------------------------------------------------------
# Running a model
# ---------------------------------------------------------------------------

def run_model(folder, build, extra=None):
    """Fit a rule model, print its summary, and write results.json into its folder.

    folder: the model's folder; its name is the model's name.
    build(data): the Rule, or a list of candidate Rules (see cross_validate).
    extra: anything else to record in the summary.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, default=None, help="only the first N participants (nothing is written)")
    parser.add_argument("--threads", type=int, default=engine.N_THREADS)
    args = parser.parse_args()
    data = engine.load_data(args.subjects)
    rules = build(data)
    rules = [rules] if isinstance(rules, Rule) else list(rules)
    fitted = cross_validate(data, rules, args.threads)
    losses = fitted.losses
    n = len(losses)
    names = rules[0].names
    summary = {
        "model": folder.name,
        "dataset": "random-walk-env",
        "heldout_log_loss_mean": float(losses.mean()),
        "heldout_log_loss_sem": float(losses.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        "n_subjects": n,
        "n_responses": n * data.n_responses,
        "fitted_parameters": len(names) + (1 if len(rules) > 1 else 0),
        "search": "L-BFGS from several starts, penalised maximum likelihood (core/rule.py)",
        "penalty": rules[0].penalty,
        "execution": rules[0].execution,
        "seconds": fitted.seconds,
        "threads": args.threads,
        **(extra or {}),
    }
    print(json.dumps(summary, indent=1))
    if args.subjects is not None:
        print("partial run: nothing written")
        return data, fitted
    n_blocks, n_responses = fitted.heldout.shape[1:]
    test_blocks = lambda f: list(range(f, n_blocks, N_FOLDS))
    subjects = [{
        "subject": data.ids[s],
        "heldout_log_loss": float(losses[s]),
        "n_responses": data.n_responses,
        "folds": [{
            "test_blocks": test_blocks(f),
            **({"chosen": rules[fitted.chosen[s, f]].label} if len(rules) > 1 else {}),
            "params": dict(zip(rules[fitted.chosen[s, f]].names, fitted.params[s, f].tolist())),
            "heldout_log_loss": float(-fitted.heldout[s, test_blocks(f)].mean()),
            "train_log_likelihood": float(fitted.train_ll[s, f]),
        } for f in range(N_FOLDS)],
    } for s in range(n)]
    (folder / "results.json").write_text(json.dumps({**summary, "subjects": subjects}, indent=1))
    return data, fitted
