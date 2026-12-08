"""Exact per-trial quantities from the engine's grid learner.

The engine only returns the learner's ideal paddle location. Ideas about
reward and surprise need the belief itself, so this module recomputes it with
the plain Python definition, bayes/core/reference.py (exact, slow), and derives:

    pred_mean        where the learner expected trial t's beam, before it landed
    pred_sd          how uncertain that expectation was (belief spread and noise together)
    surprise         minus the log of the density the learner gave the beam (per degree)
    expected_points  points the learner expected from the participant's actual paddle on trial t
    received         points actually received (+10 narrow catch, +5 wide catch, -10 miss)
    rpe              received - expected_points
    ideal            the learner's ideal paddle location for trial t + 1

Two ways to use it:
- quantities(...)  for any learner the reference can express, one participant at a time;
- cached()         the arrays for the fixed constant_noise learner of every
                   participant and fold, [subject, fold, block, trial], built once
                   by `python3 -m lab.exact` and stored in cache/.

A block's first trial has a flat belief: pred_mean is the participant's paddle
location there (a placeholder, any location is equally expected), pred_sd is
the SD of a uniform spread over the circle (103.9), and surprise and
expected_points are exact for a flat belief.

Exact, engine-only shortcut: an idea that only needs evidence multipliers or
confidence powers that differ between at most 8 kinds of trial, where the kind
is known without the learner (outcome, width, a binned overshoot ...), does not
need this module or gauss.py: engine.ideal_locations(obs, cond, engine.constant_noise(
noise_sd, mults=..., powers=...)) is exact and fast. A learner-dependent
quantity can also be made into kinds by binning the cached values here, which
ties the kinds to the constant_noise learner and not to the modified one.
"""

import numpy as np
from scipy.special import ndtr

from . import protocol
from .protocol import CACHE, circ_diff, engine

from core import reference  # noqa: E402  (bayes/ is on sys.path via protocol)
from core.reference import base  # noqa: E402

DRIFT_SD = 15.0
UNIFORM_SD = 360.0 / np.sqrt(12.0)


def catch_probability(rel, width, sd):
    """Chance a paddle of this width catches the beam, its centre being `rel` degrees from the mean.

    Same wrap-around cases as baseline_paper's expected-reward table.
    """
    low, high = rel - width / 2, rel + width / 2
    cdf = lambda x: ndtr(x / sd)
    center = cdf(high) - cdf(low)
    left = (cdf(high) - cdf(-180)) + (cdf(180) - cdf(low + 360))
    right = (cdf(high - 360) - cdf(-180)) + (cdf(180) - cdf(low))
    return np.where((low >= -180) & (high <= 180), center, np.where((low < -180) & (high <= 180), left, right))


def expected_points(p_catch, width):
    """Expected points of a paddle with this catch chance: 10 (narrow) or 5 (wide) if caught, -10 if not."""
    return np.where(width > 90, 5.0, 10.0) * p_catch + protocol.MISS_POINTS * (1 - p_catch)


def beliefs_before(obs, noise_sd, cond=None, mults=(1.0,), powers=None, drift_sd=DRIFT_SD):
    """The single-level learner's belief over the mean before each trial's beam, and after the last.

    Returns [trial + 1, 360]: row t is the belief before trial t (row 0 is flat),
    row T is the belief for the trial after the block's last.
    """
    cond = np.zeros(len(obs), int) if cond is None else np.asarray(cond, int)
    after = reference.predictive_beliefs(obs, cond, np.asarray(mults, float), (noise_sd,), (drift_sd,),
                                         None if powers is None else np.asarray(powers, float))[:, :, 0, 0]
    flat = np.full((1, base.MEAN_GRID.size), 1 / base.MEAN_GRID.size)
    return np.concatenate([flat, after])


def quantities(obs, paddle, width, noise_sd, cond=None, mults=(1.0,), powers=None, with_ideal=True):
    """Per-trial quantities for some blocks of one participant. Inputs [block, trial]; so are the outputs.

    cond, mults, powers: as in reference.predictive_beliefs (default: no
    multipliers, the constant_noise learner). with_ideal=False skips the ideal
    location, the slow part.
    """
    obs, paddle, width = (np.atleast_2d(np.asarray(a, float)) for a in (obs, paddle, width))
    n_blocks, n_trials = obs.shape
    grid = base.MEAN_GRID
    out = {k: np.empty(obs.shape) for k in ("pred_mean", "pred_sd", "surprise", "expected_points", "ideal")}
    table = reference._expected_reward_table((noise_sd,)) if with_ideal else None
    for b in range(n_blocks):
        belief = beliefs_before(obs[b], noise_sd, None if cond is None else np.atleast_2d(cond)[b], mults, powers)
        prior, after = belief[:-1], belief[1:]
        # The learner's density for the beam: belief times noise, summed over means.
        z = circ_diff(obs[b][:, None], grid[None, :]) / noise_sd
        density = (prior * np.exp(-0.5 * z ** 2)).sum(axis=1) / (noise_sd * np.sqrt(2 * np.pi))
        out["surprise"][b] = -np.log(density)
        angle = np.deg2rad(grid)
        with np.errstate(all="ignore"):  # macOS Accelerate's spurious matmul warnings
            mean = np.rad2deg(np.arctan2(prior @ np.sin(angle), prior @ np.cos(angle))) % 360
        spread = (prior * circ_diff(grid[None, :], mean[:, None]) ** 2).sum(axis=1)
        out["pred_mean"][b], out["pred_sd"][b] = mean, np.sqrt(spread + noise_sd ** 2)
        out["pred_mean"][b, 0] = paddle[b, 0]  # flat belief: placeholder
        out["pred_sd"][b, 0] = UNIFORM_SD      # a flat belief predicts a flat spread of beams
        p_catch = (prior * catch_probability(circ_diff(paddle[b][:, None], grid[None, :]),
                                             width[b][:, None], noise_sd)).sum(axis=1)
        out["expected_points"][b] = expected_points(p_catch, width[b])
        if with_ideal:
            with np.errstate(all="ignore"):  # macOS Accelerate's spurious matmul warnings
                out["ideal"][b] = base.LOC_GRID[(after @ table).argmax(axis=1) // 2]
    hit = np.abs(circ_diff(obs, paddle)) < width / 2
    out["received"] = np.where(hit, np.where(width > 90, 5.0, 10.0), protocol.MISS_POINTS)
    out["rpe"] = out["received"] - out["expected_points"]
    if not with_ideal:
        del out["ideal"]
    reference._reward_tables.clear()  # 21 MB per noise SD; do not let them pile up
    return out


def engine_ideal(obs, noise_sd, cond=None, mults=(), powers=()):
    """The engine's ideal locations for some blocks of one participant, [block, trial]. Exact and fast."""
    obs = np.atleast_2d(obs)
    cond = np.zeros(obs.shape, np.uint8) if cond is None else np.atleast_2d(cond).astype(np.uint8)
    setting = engine.constant_noise(noise_sd, mults=mults, powers=powers)
    return np.array([engine.ideal_locations(o, c, setting) for o, c in zip(obs, cond)])


# ---------------------------------------------------------------------------
# The cached arrays for the fixed constant_noise learner
# ---------------------------------------------------------------------------

CACHE_FILE = CACHE / "exact_constant_noise.npz"


def _one_subject(s):
    d = protocol.data()
    noise = protocol.fold_values("constant_noise", "noise_sd")[s]
    out, worst = {}, 0.0
    for f in range(protocol.N_FOLDS):
        q = quantities(d.obs[s], d.paddle[s], d.width[s], noise[f])
        worst = max(worst, float(np.abs(circ_diff(q["ideal"], engine_ideal(d.obs[s], noise[f]))).max()))
        for k, v in q.items():
            out.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in out.items()}, worst


def build(threads=4):
    """Compute and store the cache; also checks the reference's ideal locations against the engine's."""
    from joblib import Parallel, delayed
    d = protocol.data()
    done = Parallel(n_jobs=threads)(delayed(_one_subject)(s) for s in range(len(d.ids)))
    arrays = {k: np.array([r[0][k] for r in done]) for k in done[0][0]}
    worst = max(r[1] for r in done)
    np.savez_compressed(CACHE_FILE, noise_sd=protocol.fold_values("constant_noise", "noise_sd"),
                        ideal_vs_engine_max_diff=worst, **arrays)
    return worst


_cache = None


def cached():
    """Dict of [subject, fold, block, trial] arrays for the fixed constant_noise learner (see the top)."""
    global _cache
    if _cache is None:
        z = np.load(CACHE_FILE)
        _cache = {k: z[k] for k in z.files}
    return _cache


if __name__ == "__main__":
    import time
    start = time.time()
    worst = build()
    print(f"built {CACHE_FILE.name} in {time.time() - start:.0f} s; ideal locations derived from the "
          f"reference's beliefs differ from the engine's by at most {worst:.2e} degrees")
