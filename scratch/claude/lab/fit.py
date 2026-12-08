"""Fit a response model per participant and fold, and score it on the held-out blocks.

The response model, as in the paper and the engine: after each trial the
participant either moves the paddle (it then lands around a target location,
with a scatter move_sd_deg), or leaves it within about a degree of where it
was. A model here chooses

    the chance of moving      move(theta, feat)    -> probability per response
    where a move is aimed     target(theta, feat)  -> location per response (default: the learner's ideal)
    optionally, a learner     learner(theta, feat) -> replaces the learner-derived entries of feat

and the harness fits all their parameters together, plus move_sd_deg, by
maximum likelihood on a fold's 12 training blocks (L-BFGS-B from every start
given), then scores the 3 held-out blocks.

`feat` is a dict of arrays for one participant under one fold's learner, for
some blocks. Every array is [block, 99] (one entry per scored response: the
response made after trial t, which sets the paddle for trial t + 1) except
keys ending in "_T", which are [block, 100] (one entry per trial; the raw
series a learner needs). See features() for the list.

Quick use:

    model = fit.compose(move=fit.columns_move(lambda ft: [ft["caught"], ft["caught"] * ft["r"], 1 - ft["caught"]],
                                              ["floor", "slope", "after_miss"]))
    res = fit.fit(model)                 # all 30 participants, 4 processes
    protocol.row("my idea", res.loss, model.n_params)

A model that needs something else entirely (for example predicting the next
paddle width) can be written directly as Model(names, bounds, starts, loglik),
with loglik(theta, feat) -> log probability per response, [block, 99].
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import i0e, i1e, ndtr

from . import exact, gauss, protocol
from .protocol import N_FOLDS, N_RESP, circ_diff

KAPPA_STAY = 3283.0                 # the "did not move" bell: about 1 degree
MOVE_FLOOR = 1e-4                   # the engine's floor on the chance of moving, for column models


# ---------------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------------

def von_mises_logpdf(delta_deg, kappa):
    """Log density per degree of a von Mises at an angle delta_deg from its centre."""
    return kappa * np.cos(np.deg2rad(delta_deg)) - np.log(2 * np.pi) - (np.log(i0e(kappa)) + kappa) + np.log(np.pi / 180)


def kappa_from_sd(sd_deg):
    """Von Mises concentration with circular SD sd_deg (the paper's conversion)."""
    sd = np.deg2rad(sd_deg)
    target = np.exp(-0.5 * sd * sd)
    f = lambda k: i1e(k) / i0e(k) - target
    hi = max(1.0, 2.0 / sd ** 2)
    while f(hi) < 0:
        hi *= 2
    return brentq(f, 1e-12, hi)


def sd_from_kappa(kappa):
    return np.rad2deg(np.sqrt(-2 * np.log(i1e(kappa) / i0e(kappa))))


LOG_KAPPA_BOUNDS = (np.log(kappa_from_sd(40.0)), np.log(kappa_from_sd(0.5)))   # move_sd_deg from 40 down to 0.5
LOG_KAPPA_STARTS = (np.log(kappa_from_sd(8.0)), np.log(kappa_from_sd(20.0)))


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def features(s, f):
    """Everything known about participant s's responses, with the learner of fold f, for all 15 blocks.

    The learner is the fixed constant_noise learner of that participant and
    fold (exact, from exact.cached()). Arrays are [block, 99] unless the key
    ends in _T ([block, 100]).

    From the data alone:
      beam        where trial t's beam landed
      prev, nxt   the paddle's location on trial t, and on trial t + 1 (the response being predicted)
      width, next_width     the paddle's width on trial t and on trial t + 1 (60 or 120)
      wide, next_wide       the same as 0/1
      e           size of the error, |beam - prev|
      signed_e    beam - prev, signed
      r           e / half the paddle's width (below 1: caught)
      caught      1 if trial t's beam was caught
      received    points on trial t (+10, +5, -10)
      change, moved         nxt - prev, and whether it is non-zero
      moved_last_time       whether the previous response was a move (0 at a block's first trial)
      log_stay    log density of nxt under "did not move"
      trial       t, 0 to 98
      obs_T, paddle_T, width_T      the raw series, [block, 100]
      caught_T, wide_T              caught and wide for every trial, [block, 100] (for learner rules)
    From the learner (replaced if the model has its own learner):
      ideal       the learner's ideal location for trial t + 1
      pred_mean, pred_sd, surprise, expected_points, rpe    see exact.py; for trial t
      z           (beam - pred_mean) / pred_sd
    """
    q = exact.cached()
    return features_with(s, {k: q[k][s, f] for k in ("ideal", "pred_mean", "pred_sd", "surprise", "expected_points")})


def features_with(s, learner_q):
    """feat for participant s with learner output of your own, for all 15 blocks.

    learner_q: dict of [block, 100] arrays, as returned by gauss.run or
    exact.quantities; or just {"ideal": ...} (for example from exact.engine_ideal),
    in which case the other learner-derived entries are absent.
    """
    d = protocol.data()
    feat = from_series(d.obs[s], d.paddle[s], d.width[s])
    feat.update(learner_entries(learner_q, feat))
    return feat


def from_series(obs, paddle, width):
    """The learner-independent entries of feat, from raw [block, trial] series."""
    m = slice(0, obs.shape[1] - 1)
    change = circ_diff(paddle[:, 1:], paddle[:, :-1])
    moved = np.abs(change) > 1e-9
    moved_last = np.zeros(change.shape)
    moved_last[:, 1:] = moved[:, :-1]
    signed_e = circ_diff(obs, paddle)[:, m]
    wide = (width > 90).astype(float)
    caught = (np.abs(signed_e) < width[:, m] / 2).astype(float)
    return dict(
        beam=obs[:, m], prev=paddle[:, m], nxt=paddle[:, 1:], width=width[:, m], next_width=width[:, 1:],
        wide=wide[:, m], next_wide=wide[:, 1:], e=np.abs(signed_e), signed_e=signed_e,
        r=np.abs(signed_e) / (width[:, m] / 2), caught=caught,
        received=np.where(caught > 0, np.where(wide[:, m] > 0, 5.0, 10.0), protocol.MISS_POINTS),
        change=change, moved=moved.astype(float), moved_last_time=moved_last,
        log_stay=von_mises_logpdf(change, KAPPA_STAY),
        trial=np.tile(np.arange(obs.shape[1] - 1, dtype=float), (obs.shape[0], 1)),
        obs_T=obs, paddle_T=paddle, width_T=width,
        caught_T=(np.abs(circ_diff(obs, paddle)) < width / 2).astype(float), wide_T=wide)


def learner_entries(q, feat):
    """The learner-derived entries of feat, from per-trial learner output q ([block, 100] arrays)."""
    m = slice(0, feat["beam"].shape[1])
    out = {k: np.asarray(q[k])[:, m] for k in ("ideal", "pred_mean", "pred_sd", "surprise", "expected_points") if k in q}
    if "expected_points" in out:
        out["rpe"] = feat["received"] - out["expected_points"]
    if "pred_mean" in out:
        out["z"] = circ_diff(feat["beam"], out["pred_mean"]) / out["pred_sd"]
    return out


def take(feat, blocks):
    """feat restricted to some blocks (a boolean mask or an index array)."""
    return {k: v[blocks] for k, v in feat.items()}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

@dataclass
class Model:
    """names, bounds and starts are in the optimizer's own scale; loglik(theta, feat) -> [block, 99]."""
    names: list
    bounds: list
    starts: list                      # list of start vectors; every one is tried
    loglik: callable
    describe: callable = None         # optional: theta -> dict of readable values

    @property
    def n_params(self):
        """Fitted response (and learner) numbers, not counting the noise SD of a fixed learner."""
        return len(self.names)


@dataclass
class Part:
    """A piece of a model: its own parameter names, bounds, starts (a list of vectors), and its function."""
    names: list
    bounds: list
    starts: list
    fn: callable


def response_loglik(p_move, target, log_kappa, feat):
    """Log density of each response: a move landing around target, or a stay."""
    p = np.clip(p_move, 1e-12, 1 - 1e-12)
    moved = np.log(p) + von_mises_logpdf(circ_diff(feat["nxt"], target), np.exp(log_kappa))
    return np.logaddexp(moved, np.log1p(-p) + feat["log_stay"])


def compose(move, target=None, learner=None):
    """Build a Model from a move part, and optionally a target part and a learner part.

    Parameter order: learner's, move's, target's, then log_kappa (move_sd_deg in
    the optimizer's scale). Starts are the product of the parts' starts and two
    values of move_sd_deg (8 and 20 degrees).
    """
    parts = [p for p in (learner, move, target) if p is not None]
    names = [n for p in parts for n in p.names] + ["log_kappa"]
    bounds = [b for p in parts for b in p.bounds] + [LOG_KAPPA_BOUNDS]
    starts = [[]]
    for p in parts:
        starts = [a + list(b) for a in starts for b in (p.starts or [[]])]
    starts = [a + [k] for a in starts for k in LOG_KAPPA_STARTS]
    n_learner = len(learner.names) if learner is not None else 0
    in_learner = slice(0, n_learner)
    in_move = slice(n_learner, n_learner + len(move.names))
    in_target = slice(in_move.stop, len(names) - 1)

    def loglik(theta, feat):
        theta = np.asarray(theta, float)
        if learner is not None:
            feat = {**feat, **learner.fn(theta[in_learner], feat)}
        p_move = move.fn(theta[in_move], feat)
        aim = feat["ideal"] if target is None else target.fn(theta[in_target], feat)
        return response_loglik(p_move, aim, theta[-1], feat)

    def describe(theta):
        out = dict(zip(names, np.asarray(theta, float)))
        out["move_sd_deg"] = float(sd_from_kappa(np.exp(out.pop("log_kappa"))))
        return out

    return Model(names, bounds, starts, loglik, describe)


# The paper's chance of moving, and the per-outcome version (response_by_outcome).

def paper_p(e, sigma_resp, p_stay_lapse):
    return (1 - p_stay_lapse) * (ndtr(e / sigma_resp) - 0.5) / (ndtr(180 / sigma_resp) - 0.5)


_PAPER_STARTS = [[np.log(8), 0.05], [np.log(1.0), 0.05], [np.log(25), 0.05], [np.log(3), 0.3], [np.log(50), 0.02]]
_PAPER_BOUNDS = [(np.log(1), np.log(60)), (1e-4, 0.59)]


def paper_move():
    """Chance of moving from the size of the error only: log sigma_resp and p_stay_lapse."""
    return Part(["log_sigma_resp", "p_stay_lapse"], _PAPER_BOUNDS, _PAPER_STARTS,
                lambda th, ft: paper_p(ft["e"], np.exp(th[0]), th[1]))


def outcome_move():
    """The paper's formula with its two numbers fitted separately after a miss and after a catch."""
    def fn(th, ft):
        return np.where(ft["caught"] > 0.5, paper_p(ft["e"], np.exp(th[2]), th[3]),
                        paper_p(ft["e"], np.exp(th[0]), th[1]))
    return Part(["log_sigma_miss", "lapse_miss", "log_sigma_hit", "lapse_hit"], _PAPER_BOUNDS * 2,
                [a + b for a in _PAPER_STARTS[:3] for b in _PAPER_STARTS], fn)


def columns_move(columns, names, starts=None, bound=12.0):
    """Chance of moving whose log odds are a weighted sum of columns, as in the engine's column model.

    columns(feat) -> list of [block, 99] arrays, one per name (it may use
    learner-derived entries of feat). There is no intercept unless a column of
    ones supplies it. Weights are fitted in [-bound, bound]; the chance of
    moving is kept between 0.0001 and 0.9999 as the engine does.
    starts: list of weight vectors (default: all zeros). One start is not safe:
    this likelihood has more than one peak. Give several, or start from a fitted
    simpler model with warm_from().
    """
    def fn(th, ft):
        log_odds = sum(w * c for w, c in zip(th, columns(ft)))
        return MOVE_FLOOR + (1 - 2 * MOVE_FLOOR) * 0.5 * (1 + np.tanh(0.5 * log_odds))
    return Part(list(names), [(-bound, bound)] * len(names), starts or [[0.0] * len(names)], fn)


POSITION_STARTS = [[0, 0, 0, 0], [-3, 5, 2, 3], [-1, 2, 1, 2], [-5, 8, 2, 6], [2, 2, 0, 4], [-3, 5, 2, -2], [-8, 3, 3, 3]]


def position_move(extra_columns=None, extra_names=()):
    """The current best formula (response_by_position), optionally with more columns added.

    After a caught beam: log odds = floor + slope * r + moved_last_time * (moved on the
    previous response). After a missed beam: one constant.
    extra_columns(feat) -> list of extra [block, 99] columns, named by extra_names.
    Starts: seven spread-out weight vectors for the four base columns (zeros alone
    ends on a lower peak for two participants), with 0 for every extra column.
    For a model with extra columns, also pass warm=warm_from(baseline_result("position"), model)
    to fit(), so the fit starts from the base formula's solution and cannot fit
    its training blocks worse.
    """
    def columns(ft):
        c = ft["caught"]
        base = [c, c * ft["r"], c * ft["moved_last_time"], 1 - c]
        return base + (list(extra_columns(ft)) if extra_columns else [])
    starts = [start + [0.0] * len(extra_names) for start in POSITION_STARTS]
    return columns_move(columns, ["floor", "slope", "moved_last_time", "after_miss", *extra_names], starts)


def gauss_learner(names, bounds, starts, rule, fast=True):
    """A learner part built on the bell-curve learner, replacing the fixed learner.

    rule(theta, feat) -> dict of keyword arguments for gauss.run_fast (or, with
    fast=False, for gauss.run, which accepts arbitrary Python rules but is about
    60 times slower): at least noise_sd, and any of the rule arguments.
    theta holds this part's own parameters, in the optimizer's scale.
    The learner's parameters come first in the model's parameter list.
    """
    runner = gauss.run_fast if fast else gauss.run

    def fn(th, ft):
        q = runner(ft["obs_T"], ft["paddle_T"], ft["width_T"], **rule(th, ft))
        return learner_entries(q, ft)
    return Part(list(names), list(bounds), list(starts), fn)


LOG_NOISE_SD_BOUNDS = (np.log(2.0), np.log(60.0))    # the authors' range for the noise SD


def noise_learner():
    """The plain constant-noise learner with its noise SD fitted (bell-curve version): one parameter."""
    return gauss_learner(["log_noise_sd"], [LOG_NOISE_SD_BOUNDS], [[np.log(6.0)], [np.log(17.0)], [np.log(35.0)]],
                         lambda th, ft: dict(noise_sd=np.exp(th[0])))


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

@dataclass
class Result:
    loss: np.ndarray          # [subject] held-out log loss
    heldout_ll: np.ndarray    # [subject, block, 99] log density of each response, from the fold that held it out
    train_ll: np.ndarray      # [subject, fold]
    theta: np.ndarray         # [subject, fold, parameter], optimizer's scale
    names: list
    subjects: list


def fit_fold(model, feat, fold, extra_starts=(), only_extra=False):
    """Fit on the fold's training blocks; return theta, training log likelihood, held-out terms."""
    test = protocol.test_blocks(fold)[:feat["beam"].shape[0]]
    train, heldout = take(feat, ~test), take(feat, test)
    lo, hi = np.array(model.bounds, float).T
    objective = lambda x: -model.loglik(x, train).sum()
    best = None
    for start in ([] if only_extra else list(model.starts)) + [list(x) for x in extra_starts]:
        result = minimize(objective, np.clip(np.asarray(start, float), lo, hi), method="L-BFGS-B",
                          bounds=model.bounds)
        if best is None or result.fun < best.fun:
            best = result
    return best.x, -best.fun, model.loglik(best.x, heldout)


def _fit_subject(model, s, features_fn, warm, only_warm=False):
    out = []
    for f in range(N_FOLDS):
        extra = () if warm is None else warm(s, f)
        out.append(fit_fold(model, features_fn(s, f), f, extra, only_extra=only_warm))
    return out


def fit(model, features_fn=features, subjects=None, threads=4, warm=None, only_warm=False):
    """Fit a model for every participant and fold.

    features_fn(s, f) -> feat for all 15 blocks (default: the fixed constant_noise learner).
    warm(s, f) -> list of extra start vectors for that participant and fold (for example an
    earlier Result's theta, padded for new parameters), tried in addition to model.starts.
    only_warm: use only the warm starts, not model.starts (for slow models, where every start costs).
    threads: processes to use; keep it at 4 or below.
    """
    from joblib import Parallel, delayed
    d = protocol.data()
    subjects = list(range(len(d.ids))) if subjects is None else list(subjects)
    done = Parallel(n_jobs=min(threads, len(subjects)))(
        delayed(_fit_subject)(model, s, features_fn, warm, only_warm) for s in subjects)
    n_blocks = d.obs.shape[1]
    heldout = np.empty((len(subjects), n_blocks, N_RESP))
    for i, folds in enumerate(done):
        for f, (_, _, terms) in enumerate(folds):
            heldout[i, protocol.test_blocks(f)] = terms
    return Result(loss=-heldout.reshape(len(subjects), -1).mean(axis=1), heldout_ll=heldout,
                  train_ll=np.array([[fold[1] for fold in folds] for folds in done]),
                  theta=np.array([[fold[0] for fold in folds] for folds in done]),
                  names=list(model.names), subjects=subjects)


def warm_from(result, model, fill=None):
    """A warm(s, f) function for fit(): start `model` from an earlier Result's fitted values.

    Parameters are matched by name. A parameter the earlier fit did not have
    starts at fill[name] if given, else at its value in model.starts[0]. Use it
    whenever a model adds parameters to one already fitted (if the new
    parameters at their start values reproduce the old model, the new fit
    cannot be worse on the training blocks).
    """
    index = {s: i for i, s in enumerate(result.subjects)}
    old = {n: k for k, n in enumerate(result.names)}
    default = dict(zip(model.names, model.starts[0]))
    default.update(fill or {})

    def warm(s, f):
        theta = result.theta[index[s], f]
        return [[theta[old[n]] if n in old else default[n] for n in model.names]]
    return warm


def learner_warm(base, extra=(), other_noise_sds=(6.0, 35.0)):
    """A warm(s, f) function for a model made of a bell-curve learner plus the parts of a fitted model.

    The model's parameters must be [log_noise_sd, the learner's other parameters,
    then everything `base` has]. Starts: base's fit with the learner's other
    parameters at `extra` (their neutral values), at constant_noise's fitted noise
    SD for that participant and fold and at each of other_noise_sds. Pass
    only_warm=True to fit() so that only these three starts are used.
    """
    noise = np.log(protocol.fold_values("constant_noise", "noise_sd"))
    index = {s: i for i, s in enumerate(base.subjects)}

    def warm(s, f):
        rest = list(extra) + list(base.theta[index[s], f])
        return [[sd] + rest for sd in (noise[s, f], *np.log(other_noise_sds))]
    return warm


def baseline_result(key):
    """The saved fit of a harness baseline as a Result, to start extended models from.

    "paper", "outcome", "position": learner fixed at constant_noise's fit.
    "paper_refit", "position_refit": the same formulas with the noise SD fitted
    too (through the bell-curve learner); start models that have their own
    learner from these, and compare them with these.
    """
    z = np.load(protocol.CACHE / "baseline_fits.npz")
    move = {"paper": paper_move, "outcome": outcome_move, "position": position_move}[key.removesuffix("_refit")]()
    model = compose(move, learner=noise_learner() if key.endswith("_refit") else None)
    heldout = z[f"{key}_heldout_ll"]
    return Result(loss=-heldout.reshape(heldout.shape[0], -1).mean(axis=1), heldout_ll=heldout,
                  train_ll=z[f"{key}_train_ll"], theta=z[f"{key}_theta"], names=model.names,
                  subjects=list(range(heldout.shape[0])))
