"""Models of the paddle WIDTH (not its location), scored by held-out log loss.

Every model predicts the width chosen for trial t + 1 (large = 120 degrees,
small = 60) from what the participant has seen up to and including trial t.
The score is the mean negative log probability of the width actually chosen,
in nats per choice; guessing 50/50 scores ln 2 = 0.693.

Protocol, the same as for the location models (core/engine.py): per
participant, 5 folds over the 15 blocks (fold f holds out blocks f, f + 5,
f + 10), parameters fitted by maximum likelihood on the 12 training blocks,
the 3 held-out blocks scored at them. Trial 0 of a block is not scored, so a
block gives 99 choices.

The belief models share one recursion. L is the log odds that the noise is
currently high. After each beam

    L <- L + evidence(trial)          (Bayes: the log likelihood ratio)
    p <- sigmoid(L);  p <- p (1 - h) + (1 - p) h;  L <- logit(p)

and the next width is large with log odds  bias + beta * L + stick * (+1 if
the current width is large, -1 if small).

Fits are penalised maximum likelihood: PENALTY times half the squared distance
of each parameter from the value at which it does nothing, except the bias and
the stickiness. Without it, the belief models fit nonsense for participants
who change width two or three times in the whole session. `--penalty 0` turns
it off and writes results_unpenalised.json instead.

Run:  uv run --with numpy --with scipy python bayes/width_choice/evaluate.py
"""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data" / "random-walk-env"
N_FOLDS = 5
HAZARD = 1 / 16          # the paper's change probability for the noise level
DRIFT_SD = 15.0          # random-walk step of the hidden mean
SD_LEVELS = (10.0, 30.0)
LAPSE = 1e-4             # a choice's probability is kept between this and 1 minus this
PENALTY = 0.1            # see the note at the top; in nats, against a fold's ~1,188 training choices
UNPENALISED = ("bias", "stick")
KNOTS = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 180.0])  # for the free-shape evidence


def circ_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data():
    """Arrays [subject, block, trial]: beam, paddle location, large (0/1), true noise SD."""
    dirs = sorted(DATA_DIR.glob("sub-*"))
    out = {k: [] for k in ("obs", "paddle", "width", "hsd")}
    for d in dirs:
        blocks = [json.loads(p.read_text()) for p in d.glob("*_block-*.json")]
        blocks.sort(key=lambda b: b["blockIdx"])
        out["obs"].append([b["obs"] for b in blocks])
        out["paddle"].append([b["betloc"] for b in blocks])
        out["width"].append([b["betwid"] for b in blocks])
        out["hsd"].append([b["hsd"] for b in blocks])
    data = {k: np.array(v, float) for k, v in out.items()}
    data["ids"] = [d.name.removeprefix("sub-") for d in dirs]
    data["large"] = (data["width"] > 90).astype(float)
    data["pe"] = circ_diff(data["obs"], data["paddle"])
    data["miss"] = (np.abs(data["pe"]) >= data["width"] / 2).astype(float)  # catch needs |pe| < width / 2
    return data


# ---------------------------------------------------------------------------
# Ideal observer of the beams (no free parameters)
# ---------------------------------------------------------------------------

def _kernel_f(sd):
    k = np.exp(-0.5 * (circ_diff(np.arange(360.0), 0.0) / sd) ** 2)
    return np.fft.rfft(k / k.sum())


def beam_likelihood(obs):
    """Likelihood of each beam under each (mean, noise level): [..., 360, 2]."""
    d = circ_diff(obs[..., None], np.arange(360.0))
    return np.stack([np.exp(-0.5 * (d / sd) ** 2) / sd for sd in SD_LEVELS], axis=-1)


def ideal_observer_with_bonus(lik, bonus):
    """The ideal observer, except that after each beam the log odds of high
    noise get bonus added on top of the Bayesian update.

    lik [B, T, 360, 2], bonus [U, B, T]. Returns the log odds of high noise
    for the next trial, [U, B, T]. With bonus = 0 it is ideal_observer.
    """
    drift_f = _kernel_f(DRIFT_SD)[None, None, :, None]
    U, B, T = bonus.shape
    belief = np.full((U, B, 360, 2), 1 / 720)
    out = np.empty((U, B, T))
    for t in range(T):
        belief = belief * lik[None, :, t]
        belief[..., 1] *= np.exp(bonus[:, :, t, None])
        belief /= belief.sum(axis=(2, 3), keepdims=True)
        belief = (1 - HAZARD) * belief + HAZARD * belief[..., ::-1]
        belief = np.clip(np.fft.irfft(np.fft.rfft(belief, axis=2) * drift_f, n=360, axis=2), 0, None)
        p = np.clip(belief[..., 1].sum(axis=2) / belief.sum(axis=(2, 3)), 1e-6, 1 - 1e-6)
        out[:, :, t] = np.log(p) - np.log1p(-p)
    return out


def ideal_observer(obs):
    """Exact filter on a 1-degree grid of the mean times the two noise levels.

    obs is [n_blocks, n_trials]. Returns, for the trial after each beam:
      p_high   probability that the noise is high,
      best_large  1 if the reward-maximizing paddle (best location, best width) is the large one.
    """
    grid = np.arange(360.0)
    n_blocks, n_trials = obs.shape
    offsets = circ_diff(grid, 0.0)
    drift_f = _kernel_f(DRIFT_SD)
    noise_f = [_kernel_f(sd) for sd in SD_LEVELS]
    box_f = []
    for width in (60.0, 120.0):
        box = (np.abs(offsets) < width / 2).astype(float)
        box[np.abs(offsets) == width / 2] = 0.5
        box_f.append(np.fft.rfft(box))
    belief = np.full((n_blocks, 360, 2), 1 / 720)
    p_high = np.empty((n_blocks, n_trials))
    best_large = np.empty((n_blocks, n_trials))
    for t in range(n_trials):
        d = circ_diff(obs[:, t, None], grid[None, :])
        lik = np.stack([np.exp(-0.5 * (d / sd) ** 2) / sd for sd in SD_LEVELS], axis=2)
        belief = belief * lik
        belief /= belief.sum(axis=(1, 2), keepdims=True)
        belief = (1 - HAZARD) * belief + HAZARD * belief[:, :, ::-1]
        belief = np.fft.irfft(np.fft.rfft(belief, axis=1) * drift_f[None, :, None], n=360, axis=1)
        belief = np.clip(belief, 0, None)
        p_high[:, t] = belief[:, :, 1].sum(axis=1)
        # Predictive density of the next beam, then catch probability of each paddle.
        bf = np.fft.rfft(belief, axis=1)
        pred_f = bf[:, :, 0] * noise_f[0] + bf[:, :, 1] * noise_f[1]
        catch = [np.fft.irfft(pred_f * b, n=360, axis=1).max(axis=1) for b in box_f]
        value_small = 10 * catch[0] - 10 * (1 - catch[0])
        value_large = 5 * catch[1] - 10 * (1 - catch[1])
        best_large[:, t] = value_large > value_small
    return p_high, best_large


# ---------------------------------------------------------------------------
# Models. Each maps parameters [K, P] and a participant's blocks to the log
# odds of choosing large on the next trial, [K, n_blocks, 99].
# ---------------------------------------------------------------------------

def belief_recursion(evidence, hazard):
    """evidence [K, B, T], hazard [K]. Returns L after each trial's update and transition."""
    K, B, T = evidence.shape
    h = hazard[:, None]
    L = np.zeros((K, B))
    out = np.empty((K, B, T))
    for t in range(T):
        p = expit(L + evidence[:, :, t])
        p = p * (1 - h) + (1 - p) * h
        L = np.log(p) - np.log1p(-p)
        out[:, :, t] = L
    return out


class Model:
    """names, bounds [(lo, hi)], null (the value at which each parameter does nothing), starts."""
    parent = None

    def embed(self, parent_model, theta):
        """Parent's fitted parameters as this model's parameters (same name -> same value)."""
        x = np.array(self.null, float)
        for name, value in zip(parent_model.names, theta):
            if name in self.names:
                x[self.names.index(name)] = value
        return x

    def prepare(self, d, train):
        return None


class Stick(Model):
    name = "stick"
    names = ["bias", "stick"]
    bounds = [(-12, 12), (-12, 12)]
    null = [0, 0]
    starts = [[0, 1]]

    def logits(self, th, d, extra=None):
        return th[:, 0, None, None] + th[:, 1, None, None] * d["stay"][None]


class LastError(Model):
    """No belief: the last error's size plus stickiness."""
    name = "last_error"
    parent = "stick"
    names = ["bias", "stick", "abs_error", "sq_error"]
    bounds = [(-12, 12), (-12, 12), (-20, 20), (-20, 20)]
    null = [0, 0, 0, 0]
    starts = [[0, 1, 1, 0]]

    def logits(self, th, d, extra=None):
        a = np.abs(d["pe"]) / 30
        return (th[:, 0, None, None] + th[:, 1, None, None] * d["stay"][None]
                + th[:, 2, None, None] * a[None] + th[:, 3, None, None] * (a ** 2)[None])


class Readout(Model):
    """A belief computed without free parameters (the ideal observer's, or a calibrated one)."""

    def __init__(self, name, source, stick, parent=None):
        self.name, self.source, self.parent = name, source, parent
        self.names = ["bias", "beta"] + (["stick"] if stick else [])
        self.bounds = [(-12, 12), (0, 30)] + ([(-12, 12)] if stick else [])
        self.null = [0, 0] + ([0] if stick else [])
        self.starts = [[0, 1] + ([1] if stick else [])]

    def prepare(self, d, train):
        if self.source == "io":
            return d["io_logit"]
        # Calibrated on the participant's own errors: Gaussian with the SD their
        # errors really had under each true noise level, in the training blocks.
        pe, hsd = d["pe"][train], d["hsd"][train]
        s_lo = np.sqrt(np.mean(pe[hsd < 20] ** 2))
        s_hi = np.sqrt(np.mean(pe[hsd > 20] ** 2))
        llr = np.log(s_lo / s_hi) + 0.5 * d["pe"] ** 2 * (1 / s_lo ** 2 - 1 / s_hi ** 2)
        return belief_recursion(llr[None], np.array([HAZARD]))[0]

    def logits(self, th, d, extra):
        z = th[:, 0, None, None] + th[:, 1, None, None] * extra[None]
        if len(self.names) == 3:
            z = z + th[:, 2, None, None] * d["stay"][None]
        return z


class IdealBonus(Model):
    """The ideal observer of the beams, plus a push toward high noise beyond
    Bayes: the weighted sum of the given columns, added to its log odds after
    each beam. With the miss column this is the reward hypothesis; the other
    columns are controls (the participant's own error is not something the
    ideal observer knows, and a miss says something about its size)."""

    def __init__(self, name, columns, parent):
        self.name, self.columns, self.parent = name, columns, parent
        self.names = [f"io_{c}" for c in columns] + ["bias", "beta", "stick"]
        self.bounds = [(-10, 10)] * len(columns) + [(-12, 12), (0, 30), (-12, 12)]
        self.null = [0] * (len(columns) + 3)
        self.starts = [[0.5] * len(columns) + [0, 1, 1], [-0.5] * len(columns) + [0, 1, 1]]

    def logits(self, th, d, extra=None):
        n = len(self.columns)
        F = np.stack([IO_COLUMNS[c](d) for c in self.columns], axis=2)
        unique, index = np.unique(th[:, :n], axis=0, return_inverse=True)
        L = ideal_observer_with_bonus(d["io_lik"], np.einsum("uj,btj->ubt", unique, F))[index.ravel()]
        return th[:, n, None, None] + th[:, n + 1, None, None] * L + th[:, n + 2, None, None] * d["stay"][None]


class Belief(Model):
    """Regime belief driven by the participant's own errors, with fitted evidence.

    features(d) -> ([B, 99, J], names): the evidence is their weighted sum.
    kind: None; "mult" (the evidence is multiplied by exp(log_mult) after a
    miss); "resp" (a miss also shifts the next choice directly, outside the belief).
    """

    def __init__(self, name, features, parent, kind=None, starts=(), seed_from=None, n_random=0):
        self.name, self.features, self.parent, self.kind = name, features, parent, kind
        # seed_from: another model whose fit is also a start; n_random: extra random starts.
        # The free-shape models need both: from few starts their fits stop up to 6 nats short.
        self.seed_from, self.n_random = seed_from, n_random
        _, enames = features(None)
        self.n_e = len(enames)
        self.names = list(enames) + ["hazard_logit", "bias", "beta", "stick"]
        self.bounds = [(-20, 20)] * self.n_e + [(-7, 0), (-12, 12), (0, 30), (-12, 12)]
        self.null = [0.0] * self.n_e + [np.log(HAZARD / (1 - HAZARD)), 0, 0, 0]
        if kind == "mult":
            self.names.append("log_mult"); self.bounds.append((-3, 3)); self.null.append(0)
        if kind == "resp":
            self.names.append("resp_miss"); self.bounds.append((-12, 12)); self.null.append(0)
        self.starts = [list(s) for s in starts]

    def logits(self, th, d, extra=None):
        F, _ = self.features(d)
        n = self.n_e
        evidence = np.einsum("kj,btj->kbt", th[:, :n], F)
        if self.kind == "mult":
            evidence = evidence * np.exp(th[:, n + 4, None, None] * d["miss_t"][None])
        L = belief_recursion(evidence, expit(th[:, n]))
        z = th[:, n + 1, None, None] + th[:, n + 2, None, None] * L + th[:, n + 3, None, None] * d["stay"][None]
        if self.kind == "resp":
            z = z + th[:, n + 4, None, None] * d["miss_t"][None]
        return z


class QLearner(Model):
    """Reward learning with no belief about noise: a value per width.

    chosen: only the width used is updated, with the points it earned (/ 10).
    fictive: both widths are updated, each with the points it would have earned
    at the paddle's location.
    """

    def __init__(self, name, fictive):
        self.name, self.fictive, self.parent = name, fictive, "stick"
        self.names = ["rate_logit", "beta", "bias", "stick"]
        self.bounds = [(-7, 7), (-30, 30), (-12, 12), (-12, 12)]
        self.null = [0, 0, 0, 0]
        self.starts = [[-1, 1, 0, 1], [-1, -1, 0, 1], [1, 1, 0, 1]]

    def logits(self, th, d, extra=None):
        K = th.shape[0]
        B, T = d["stay"].shape
        rate = expit(th[:, 0])[:, None]
        a = np.abs(d["pe"])
        r_small = np.where(a < 30, 1.0, -1.0)
        r_large = np.where(a < 60, 0.5, -1.0)
        q = np.zeros((K, B, 2))
        out = np.empty((K, B, T))
        for t in range(T):
            if self.fictive:
                q[:, :, 0] += rate * (r_small[None, :, t] - q[:, :, 0])
                q[:, :, 1] += rate * (r_large[None, :, t] - q[:, :, 1])
            else:
                lg = d["large_t"][None, :, t]
                q[:, :, 0] += (1 - lg) * rate * (r_small[None, :, t] - q[:, :, 0])
                q[:, :, 1] += lg * rate * (r_large[None, :, t] - q[:, :, 1])
            out[:, :, t] = q[:, :, 1] - q[:, :, 0]
        return th[:, 2, None, None] + th[:, 1, None, None] * out + th[:, 3, None, None] * d["stay"][None]


# Evidence features. d is None when only the names are wanted.

def _f(columns, names):
    def features(d):
        if d is None:
            return None, names
        return np.stack([c(d) for c in columns], axis=2), names
    return features


def _one(d): return np.ones_like(d["pe"])
def _sq(d): return (d["pe"] / 30) ** 2
def _miss(d): return d["miss_t"]


def _other_edge(d):
    """Beyond the edge of the paddle NOT in use: 60 degrees with the small one, 30 with the large."""
    return (np.abs(d["pe"]) >= np.where(d["large_t"] > 0, 30.0, 60.0)).astype(float)


def _hat(j, select=None):
    unit = np.eye(len(KNOTS))[j]

    def column(d):
        w = np.interp(np.abs(d["pe"]), KNOTS, unit)
        if select is not None:
            w = w * (d["large_t"] == select)
        return w
    return column


IO_COLUMNS = {"miss": _miss, "other_edge": _other_edge, "abs_error": lambda d: np.abs(d["pe"]) / 30}
HATS = [_hat(j) for j in range(len(KNOTS))]
HAT_NAMES = [f"e{int(k)}" for k in KNOTS]
BAYES_START = [-0.64, 0.81, np.log(HAZARD / (1 - HAZARD)), 0, 1, 1]   # error SDs of about 20 and 38 degrees
FLEX_START = [BAYES_START[0] + BAYES_START[1] * (k / 30) ** 2 for k in np.minimum(KNOTS, 90)]

MODELS = [
    Stick(),
    LastError(),
    Readout("ideal_observer", "io", stick=False),
    Readout("ideal_observer_stick", "io", stick=True, parent="stick"),
    IdealBonus("ideal_observer_miss_step", ["miss"], "ideal_observer_stick"),
    IdealBonus("ideal_observer_other_edge", ["other_edge"], "ideal_observer_stick"),
    IdealBonus("ideal_observer_own_error", ["abs_error"], "ideal_observer_stick"),
    IdealBonus("ideal_observer_own_error_miss_step", ["abs_error", "miss"], "ideal_observer_own_error"),
    Readout("own_errors_calibrated", "calibrated", stick=True, parent="stick"),
    Belief("bayes", _f([_one, _sq], ["e_const", "e_sq"]), "stick", starts=[BAYES_START]),
    Belief("bayes_miss_step", _f([_one, _sq, _miss], ["e_const", "e_sq", "e_miss"]), "bayes"),
    Belief("bayes_miss_mult", _f([_one, _sq], ["e_const", "e_sq"]), "bayes", kind="mult"),
    Belief("bayes_miss_response", _f([_one, _sq], ["e_const", "e_sq"]), "bayes", kind="resp"),
    Belief("free_shape", _f(HATS, HAT_NAMES), "stick", starts=[FLEX_START + BAYES_START[2:]],
           seed_from="bayes", n_random=8),
    Belief("free_shape_miss_step", _f(HATS + [_miss], HAT_NAMES + ["e_miss"]), "free_shape",
           seed_from="bayes_miss_step", n_random=8),
    Belief("free_shape_other_edge", _f(HATS + [_other_edge], HAT_NAMES + ["e_other_edge"]), "free_shape", n_random=8),
    Belief("free_shape_by_width",
           _f([_hat(j, 0) for j in range(len(KNOTS))] + [_hat(j, 1) for j in range(len(KNOTS))],
              [f"small_{n}" for n in HAT_NAMES] + [f"large_{n}" for n in HAT_NAMES]), "free_shape", n_random=8),
    QLearner("q_chosen", fictive=False),
    QLearner("q_fictive", fictive=True),
]
BY_NAME = {m.name: m for m in MODELS}


def embed(model, parent, theta):
    if "e0" in model.names and "e_sq" in parent.names:
        # A quadratic evidence curve, sampled at the free shape's knots.
        x = model.embed(parent, theta)
        const, sq = theta[parent.names.index("e_const")], theta[parent.names.index("e_sq")]
        x[:len(KNOTS)] = const + sq * (KNOTS / 30) ** 2
        return x
    if model.name == "free_shape_by_width":
        x = np.array(model.null, float)
        n = len(KNOTS)
        x[:n], x[n:2 * n] = theta[:n], theta[:n]
        x[2 * n:] = theta[n:]
        return x
    return model.embed(parent, theta)


# ---------------------------------------------------------------------------
# Fitting and cross-validation
# ---------------------------------------------------------------------------

def nll(z, y):
    """Negative log likelihood of choices y (0/1) at log odds z, summed over the last two axes."""
    p = LAPSE + (1 - 2 * LAPSE) * expit(z)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p)).sum(axis=(-2, -1))


def take(d, blocks):
    return {k: v[blocks] for k, v in d.items()}


def fit(model, d_train, extra_train, starts, penalty):
    """Penalised maximum likelihood from each start; the best is kept. Returns (parameters, training NLL)."""
    P = len(model.names)
    lo, hi = np.array(model.bounds, float).T
    step = 1e-5 * np.eye(P)
    null = np.array(model.null, float)
    weight = penalty * np.array([n not in UNPENALISED for n in model.names], float)

    def fun(x):
        th = np.vstack([x, x + step, x - step])
        loss = nll(model.logits(th, d_train, extra_train), d_train["y"][None])
        loss = loss + 0.5 * (weight * (th - null) ** 2).sum(axis=1)
        return loss[0], (loss[1:P + 1] - loss[P + 1:]) / 2e-5

    best = None
    for x0 in starts:
        res = minimize(fun, np.clip(x0, lo, hi), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                       options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-6})
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    return x, float(nll(model.logits(x[None], d_train, extra_train), d_train["y"][None])[0])


def run_subject(args):
    """All models, all folds, for one participant. Returns {model: per-fold dicts}."""
    d, model_names, penalty = args
    d = dict(d, io_lik=beam_likelihood(d["obs_t"]))
    n_blocks, T = d["y"].shape
    rng = np.random.default_rng(0)
    out = {name: [] for name in model_names}
    simple = {"chance": [], "base_rate": [], "io_argmax_regime": [], "io_argmax_reward": []}
    for f in range(N_FOLDS):
        test = np.arange(f, n_blocks, N_FOLDS)
        train = np.setdiff1d(np.arange(n_blocks), test)
        d_tr, d_te = take(d, train), take(d, test)
        n_te = d_te["y"].size
        # Rules with at most one number.
        simple["chance"].append(np.log(2))
        p = np.clip(d_tr["y"].mean(), LAPSE, 1 - LAPSE)
        simple["base_rate"].append(-(d_te["y"] * np.log(p) + (1 - d_te["y"]) * np.log(1 - p)).mean())
        for key, choice in (("io_argmax_regime", "io_regime"), ("io_argmax_reward", "io_reward")):
            eps = np.clip((d_tr[choice] != d_tr["y"]).mean(), LAPSE, 1 - LAPSE)
            wrong = (d_te[choice] != d_te["y"]).mean()
            simple[key].append(-(wrong * np.log(eps) + (1 - wrong) * np.log(1 - eps)))
        fitted = {}
        for name in model_names:
            m = BY_NAME[name]
            extra = m.prepare(d, train)
            ex_tr = None if extra is None else extra[train]
            ex_te = None if extra is None else extra[test]
            starts = []
            if m.parent in fitted:
                starts.append(embed(m, BY_NAME[m.parent], fitted[m.parent]))
            if getattr(m, "seed_from", None) in fitted:
                starts.append(embed(m, BY_NAME[m.seed_from], fitted[m.seed_from]))
            starts += [np.array(s, float) for s in m.starts]
            if isinstance(m, (Belief, QLearner)) and starts:
                lo, hi = np.array(m.bounds, float).T
                for _ in range(2):   # jittered copies of the first default start
                    base = np.array(m.starts[0] if m.starts else starts[0], float)
                    starts.append(np.clip(base + rng.normal(0, 0.5, base.size), lo, hi))
                for _ in range(getattr(m, "n_random", 0)):
                    starts.append(np.clip(np.array(m.null, float) + rng.normal(0, 1.5, len(m.null)), lo, hi))
            theta, train_nll = fit(m, d_tr, ex_tr, starts, penalty)
            fitted[name] = theta
            z = m.logits(theta[None], d_te, ex_te)
            p_te = LAPSE + (1 - 2 * LAPSE) * expit(z[0])
            out[name].append({"params": theta.tolist(),
                              "train": float(train_nll / d_tr["y"].size),
                              "heldout": float(nll(z, d_te["y"][None])[0] / n_te),
                              "p_test": p_te})
    return out, simple


def build_subject(data, s, io_p, io_best):
    """One participant's arrays, [block, 99]: everything describes trials 0..98 except y, the width of trials 1..99."""
    large, pe, miss = data["large"][s], data["pe"][s], data["miss"][s]
    p = np.clip(io_p[s][:, :-1], 1e-6, 1 - 1e-6)
    return {
        "y": large[:, 1:], "pe": pe[:, :-1], "hsd": data["hsd"][s][:, :-1], "obs_t": data["obs"][s][:, :-1],
        "large_t": large[:, :-1], "miss_t": miss[:, :-1], "stay": 2 * large[:, :-1] - 1,
        "io_logit": np.log(p) - np.log1p(-p),
        "io_regime": (io_p[s][:, :-1] > 0.5).astype(float), "io_reward": io_best[s][:, :-1],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=None, help="quick partial run that only prints")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--penalty", type=float, default=PENALTY)
    ap.add_argument("--models", nargs="*", default=None, help="only these (their parents are added)")
    args = ap.parse_args()
    t0 = time.time()
    data = load_data()
    S, B, T = data["obs"].shape
    io_p, io_best = ideal_observer(data["obs"].reshape(S * B, T))
    io_p, io_best = io_p.reshape(S, B, T), io_best.reshape(S, B, T)
    n = args.subjects or S
    subjects = [build_subject(data, s, io_p, io_best) for s in range(n)]
    names = [m.name for m in MODELS]
    if args.models:
        keep = set(args.models)
        while True:
            more = {BY_NAME[k].parent for k in keep if BY_NAME[k].parent} - keep
            if not more:
                break
            keep |= more
        names = [k for k in names if k in keep]
    with Pool(args.threads) as pool:
        results = pool.map(run_subject, [(d, names, args.penalty) for d in subjects], chunksize=1)

    switch_rate = np.array([(data["large"][s][:, 1:] != data["large"][s][:, :-1]).mean() for s in range(n)])
    regular = switch_rate > 0.05
    rows = {}
    for key in ("chance", "base_rate", "io_argmax_regime", "io_argmax_reward"):
        rows[key] = np.array([np.mean(r[1][key]) for r in results])
    for name in names:
        rows[name] = np.array([np.mean([f["heldout"] for f in r[0][name]]) for r in results])

    def line(name, parent=None):
        x = rows[name]
        text = f"{name:26s} {x.mean():.4f} ± {x.std(ddof=1) / np.sqrt(n):.4f}   regular {x[regular].mean():.4f}   rare {x[~regular].mean():.4f}"
        if parent:
            dd = rows[parent] - x
            text += (f"   vs {parent}: {dd.mean():+.4f} ± {dd.std(ddof=1) / np.sqrt(n):.4f}"
                     f" ({(dd > 0).sum()}/{n} better; regular {dd[regular].mean():+.4f}, {(dd[regular] > 0).sum()}/{regular.sum()})")
        print(text)

    print(f"\n{n} participants ({regular.sum()} regular switchers), {time.time() - t0:.0f} s\n")
    for key in ("chance", "base_rate", "io_argmax_regime", "io_argmax_reward"):
        line(key)
    for name in names:
        line(name, BY_NAME[name].parent)

    if args.subjects or args.models:
        return
    tag = "" if args.penalty == PENALTY else "_unpenalised" if args.penalty == 0 else f"_penalty{args.penalty:g}"
    summary = {"penalty": args.penalty, "n_participants": n, "ids": data["ids"], "regular_switcher": regular.tolist(),
               "switch_rate": switch_rate.tolist(), "unit": "nats per width choice", "models": {}}
    for name, x in rows.items():
        entry = {"heldout_log_loss_mean": float(x.mean()), "heldout_log_loss_sem": float(x.std(ddof=1) / np.sqrt(n)),
                 "per_participant": x.tolist()}
        if name in BY_NAME:
            m = BY_NAME[name]
            entry["param_names"] = m.names
            entry["parent"] = m.parent
            entry["params"] = [[f["params"] for f in r[0][name]] for r in results]
            entry["train_log_loss"] = [[f["train"] for f in r[0][name]] for r in results]
        summary["models"][name] = entry
    (HERE / f"results{tag}.json").write_text(json.dumps(summary))
    # Held-out probabilities, for diagnostics: [model][subject, block, trial 1..99].
    preds = {}
    for name in names:
        arr = np.empty((n, B, T - 1))
        for s, r in enumerate(results):
            for f in range(N_FOLDS):
                arr[s, np.arange(f, B, N_FOLDS)] = r[0][name][f]["p_test"]
        preds[name] = arr
    np.savez_compressed(HERE / f"heldout_predictions{tag}.npz", **preds)
    print(f"wrote results{tag}.json and heldout_predictions{tag}.npz")


if __name__ == "__main__":
    main()
