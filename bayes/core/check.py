"""Correctness checks for the compiled core. Run after any change to the C++.

Run: python3 check.py            (about a minute; --threads N to use fewer cores)

1. Learner: ideal paddle locations from C++ equal reference.py's, for the main
   model and for constant-noise learners, with two and with four conditions.
2. Likelihood: C++ response log densities equal baseline_paper's Python ones.
3. Main model, multipliers at 1: the cross-validated held-out log loss equals
   models/baseline_paper/results.json for every participant.
4. Constant-noise model: with the authors' own fitted parameters, the held-out
   location log likelihoods equal the ones in the authors' result files.
5. Cross-validation bookkeeping: the training and held-out log likelihoods the
   core returns equal ones recomputed in Python.
6. Search: the quick search (search.coordinate_search) finds the same settings
   as the full grid on a two-parameter model (a noise SD for caught beams and
   one for missed beams).
7. Confidence powers: ideal paddle locations from C++ equal reference.py's when
   the belief is sharpened or flattened after each trial, for constant-noise
   learners and the main model, with and without evidence multipliers.
8. Response groups, likelihood: C++ log densities equal reference.py's when the
   move probability has its own parameters in each of 2, 3 or 4 groups of trials.
9. Response groups, fit: with separate move-probability parameters after a
   missed and after a caught beam, the core's fit reproduces its own training
   log likelihood in Python and is at least as good as a slow Python
   optimization from several starts.
10. Continuous search (continuous.py): on a one-parameter model it reaches the
   best of every lattice point; a model started from its parent's fit never
   fits its training blocks worse than the parent; and a parameter that cannot
   affect a fold's training blocks stays at its seed value.
11. Column model of moving, likelihood: C++ log densities equal reference.py's
   when the log odds of moving are a weighted sum of 4 or of 8 columns.
12. Column model, fit: on a few participant-folds, with 4 and with 8 columns,
   the core's fit reproduces its own training log likelihood in Python and is
   at least as good as a slow Python optimization from several starts.
13. Column model, starting weights: the 8-column model started from the
   4-column model's fitted weights never fits its training blocks worse than
   it; it reaches the same fit as from zero weights; and weights whose columns
   are zero on all of a fold's training responses stay exactly at their starts.
14. Landing model, likelihood: C++ log densities equal reference.py's for all
   four scatter families with 0, 2 and 4 aim terms; with one width and no aim
   terms they equal the column model's.
15. Landing model, fit: on a few participant-folds, with the aim terms alone
   and with the two-width, by-distance scatter as well, the core's fit
   reproduces its own training log likelihood in Python and is at least as
   good as a slow Python optimization from several starts.
16. Landing model, parent and starts: started from the 4-column model's fit,
   every scatter family fits every fold's training blocks at least as well
   as that model; with one width and no aim terms it fits exactly as well; and an
   aim weight whose term is zero on all of a fold's training responses stays
   exactly at its start.
17. Rule models (rule.py): the fast log density equals reference.py's for
   every execution term, with and without a flat component; its gradient
   equals finite differences; the density integrates to 1 over the circle;
   and a fit reproduces its own training log likelihood in reference.py.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core import continuous, engine, reference, rule, search  # noqa: E402
from core.reference import base  # noqa: E402

PAIRS = [(1, 1), (1, 2), (2, 1), (0.5, 3), (0.125, 8), (8, 0.125), (4, 4), (0.25, 0.25)]
QUADS = [(1, 1, 1, 1), (2, 1, 0.5, 3), (0.125, 8, 4, 0.25), (1.4, 0.7, 6, 0.3)]
PARAMS = dict(sigma_resp=12.0, p_stay_lapse=0.05, move_sd_deg=14.0)
# Confidence powers to try: (condition codes, evidence multipliers, powers).
POWER_PAIRS = [(0.5, 1.5), (0.125, 8), (1.2, 2), (1, 0.8)]
POWER_QUADS = [(0.6, 1.3, 0.8, 1.1), (2, 0.25, 1, 4)]
BASELINE = HERE.parent / "models" / "baseline_paper" / "results.json"
AUTHORS_FITS = (HERE.parents[3] / "codex/infer-pred-download/source/results/model_fitting"
                / "constant_variance_comparisons/cross_validation/constant_variance_random_walk_dataset")


def slow_grouped_fit(blocks, n_groups, rng, n_starts=4):
    """Best training log likelihood of the grouped response model, by bounded Powell in Python.

    blocks: (obs, paddle, ideal, group) per training block. Starts: the plain
    model's usual start, then random points within the bounds.
    """
    low = np.array([np.log(1.0), 1e-4] * n_groups + [np.log(0.5)])
    high = np.array([np.log(60.0), 0.59] * n_groups + [np.log(40.0)])

    def unpack(x):
        params = np.array(x, float)
        params[0:2 * n_groups:2] = np.exp(params[0:2 * n_groups:2])
        params[-1] = np.exp(params[-1])
        return params

    def loss(x):
        params = unpack(x)
        return -sum(reference.location_log_likelihood(o, p, i, params, g).sum() for o, p, i, g in blocks)

    starts = [np.array([np.log(8.0), 0.05] * n_groups + [np.log(8.0)])]
    starts += [rng.uniform(low, high) for _ in range(n_starts - 1)]
    return -min(minimize(loss, x0, method="Powell", bounds=list(zip(low, high))).fun for x0 in starts)


def slow_column_fit(blocks, rng, n_starts=4):
    """Best training log likelihood of the column model, by bounded L-BFGS-B in Python.

    blocks: (obs, paddle, ideal, columns) per training block. Starts: zero
    weights with a move SD of 8, then random points.
    """
    n_columns = blocks[0][3].shape[1]
    low = np.array([-engine.WEIGHT_BOUND] * n_columns + [np.log(engine.MOVE_SD_BOUNDS[0])])
    high = np.array([engine.WEIGHT_BOUND] * n_columns + [np.log(engine.MOVE_SD_BOUNDS[1])])

    def loss(x):
        params = np.append(x[:-1], np.exp(x[-1]))
        return -sum(reference.location_log_likelihood_columns(o, p, i, c, params).sum() for o, p, i, c in blocks)

    starts = [np.append(np.zeros(n_columns), np.log(8.0))]
    starts += [np.append(rng.uniform(-4, 4, n_columns), np.log(rng.uniform(3, 30))) for _ in range(n_starts - 1)]
    return -min(minimize(loss, x0, method="L-BFGS-B", bounds=list(zip(low, high))).fun for x0 in starts)


def slow_landing_fit(blocks, bounds, scatter, starts):
    """Best training log likelihood of the landing model, by bounded L-BFGS-B in Python.

    blocks: (paddle, ideal, columns, anchors, aim_columns) per training block.
    bounds: [term, 2]. starts: readable parameters, as the reference takes them.
    The search works in the core's coordinates: weights, aim weights, log
    concentration, log odds of the wide share, log of the ratio of the two
    concentrations, distance power.
    """
    n_columns, n_aim = blocks[0][2].shape[1], len(bounds)
    names = engine.SCATTERS[scatter]
    box = [(-engine.WEIGHT_BOUND, engine.WEIGHT_BOUND)] * n_columns + [tuple(b) for b in bounds]
    box.append(tuple(np.log(reference.KAPPA_LIMITS)))
    if "wide_share" in names:
        box += [(-8.0, 3.0), engine.WIDE_LOG_RATIO_BOUNDS]
    if "distance_power" in names:
        box.append(engine.DISTANCE_POWER_BOUNDS)

    def readable(x):
        out, rest = list(x[:n_columns + n_aim]), list(x[n_columns + n_aim:])
        log_kappa = rest.pop(0)
        out.append(reference.sd_from_kappa(np.exp(log_kappa)))
        if "wide_share" in names:
            out += [1 / (1 + np.exp(-rest.pop(0))), reference.sd_from_kappa(np.exp(log_kappa - rest.pop(0)))]
        return out + rest

    def coordinates(params):
        out, rest = list(params[:n_columns + n_aim]), list(params[n_columns + n_aim:])
        log_kappa = np.log(reference.kappa_from_sd(rest.pop(0)))
        out.append(log_kappa)
        if "wide_share" in names:
            share = rest.pop(0)
            out += [np.log(share / (1 - share)), log_kappa - np.log(reference.kappa_from_sd(rest.pop(0)))]
        return np.clip(out + rest, [b[0] for b in box], [b[1] for b in box])

    def loss(x):
        params = readable(x)
        return -sum(reference.location_log_likelihood_landing(p, i, c, a, ac, params, scatter).sum()
                    for p, i, c, a, ac in blocks)

    return -min(minimize(loss, coordinates(start), method="L-BFGS-B", bounds=box).fun for start in starts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=engine.N_THREADS)
    threads = parser.parse_args().threads
    data = engine.load_data()
    obs, paddle, hit = data.obs, data.paddle, data.hit
    by_width = (data.hit + 2 * (data.width > 90)).astype(np.uint8)
    n_blocks, n_trials = obs.shape[1:]
    ok = True

    # 1 and 2: a spread of blocks from several participants.
    rng = np.random.default_rng(0)
    picks = [(int(s), int(b)) for s, b in zip(rng.integers(0, len(data.ids), 6), rng.integers(0, 15, 6))]
    # (levels for the reference, levels for C++): main model, then single-level learners.
    models = [(((10, 30), (10, 30)), ((10, 30), (10, 30)))]
    models += [(((sd,), (15,)), ((sd, sd), (15, 15))) for sd in (2.0, 6.5, 20.0, 60.0)]
    n_compared, n_diff, max_diff, max_ll_err = 0, 0, 0.0, 0.0
    for (ref_sd, ref_vol), (sd, vol) in models:
        for cond, mult_sets in ((hit, PAIRS), (by_width, QUADS)):
            for mults in mult_sets:
                for s, b in picks:
                    want, _ = reference.ideal_paddle(obs[s, b], cond[s, b], mults, ref_sd, ref_vol)
                    got = engine.ideal_locations(obs[s, b], cond[s, b], engine.point(sd, vol, mults))
                    diff = np.abs(engine.circ_diff(got, want))
                    n_compared += diff.size
                    n_diff += int((diff > 1e-9).sum())
                    max_diff = max(max_diff, float(diff.max()))
                    ll_want = base.location_log_likelihood(obs[s, b], paddle[s, b], want, **PARAMS)
                    ll_got = engine.block_log_likelihood(obs[s, b], paddle[s, b], want, list(PARAMS.values()))
                    max_ll_err = max(max_ll_err, float(np.abs(ll_got - ll_want).max()))
    print(f"1. learner: {n_diff} of {n_compared} ideal locations differ from the reference; "
          f"largest difference {max_diff:.2f} deg")
    ok &= max_diff <= 0.1 + 1e-9 and n_diff <= 0.001 * n_compared
    print(f"2. likelihood: largest error in a per-response log density {max_ll_err:.1e}")
    ok &= max_ll_err < 1e-8

    # 3: the main model with multipliers at 1 must reproduce the baseline's cross-validation.
    everyone = np.arange(len(data.ids))
    _, heldout, _ = engine.evaluate(data, hit, everyone, [engine.main_model()] * len(everyone), threads)
    loss = -heldout.sum(axis=1) / data.n_responses
    baseline = json.loads(BASELINE.read_text())
    want = np.array([s["heldout_log_loss"] for s in baseline["subjects"]])
    assert [s["subject"] for s in baseline["subjects"]] == data.ids
    print(f"3. main model at multipliers 1: mean held-out log loss {loss.mean():.5f} "
          f"(baseline {want.mean():.5f}); largest per-participant gap {np.abs(loss - want).max():.1e}")
    ok &= np.abs(loss - want).max() < 1e-3

    # 4: the authors' constant-noise fits, rescored with our code.
    if AUTHORS_FITS.exists():
        worst, n_folds = 0.0, 0
        for s, sid in enumerate(data.ids):
            record = json.loads(next((AUTHORS_FITS / sid).glob("*.json")).read_text())
            cand = next(c for c in record["candidate_results"] if "constant_variance" in c["fit_target_id"])
            for fold in cand["fold_results"]:
                est = fold["train_fit_result"]["free_parameter_estimates"]
                setting = engine.constant_noise(est["sigma_const"])
                resp = [est["sigma_resp"], est["p_stay_lapse"], est["move_sd_deg"]]
                total = sum(engine.block_log_likelihood(
                                obs[s, b], paddle[s, b],
                                engine.ideal_locations(obs[s, b], hit[s, b], setting), resp).sum()
                            for b in fold["test_block_indices"])
                worst = max(worst, abs(total - fold["heldout_angle_only_log_likelihood"]))
                n_folds += 1
        print(f"4. constant-noise model vs the authors' files: largest held-out log-likelihood "
              f"error over {n_folds} participant-folds {worst:.1e}")
        ok &= worst < 1e-6
    else:
        print("4. skipped: the authors' result files are not on this machine")

    # 5: the cross-validation bookkeeping, recomputed in Python for one participant.
    s = 3
    cases = [(hit, (2.0, 0.5), ((8.0,), (15.0,)), ((8.0, 8.0), (15.0, 15.0))),
             (by_width, (4.0, 1.0, 0.5, 2.0), ((25.0,), (15.0,)), ((25.0, 25.0), (15.0, 15.0))),
             (hit, (0.5, 2.0), ((10, 30), (10, 30)), ((10, 30), (10, 30)))]
    worst = 0.0
    for cond, mults, (ref_sd, ref_vol), (sd, vol) in cases:
        train, heldout, params = engine.evaluate(data, cond, [s], [engine.point(sd, vol, mults)], threads)
        ll = np.array([base.location_log_likelihood(
                           obs[s, b], paddle[s, b],
                           reference.ideal_paddle(obs[s, b], cond[s, b], mults, ref_sd, ref_vol)[0],
                           *params[0, 1]).sum()
                       for b in range(n_blocks)])
        test = np.arange(n_blocks) % engine.N_FOLDS == 1
        worst = max(worst, abs(ll[test].sum() - heldout[0, 1]), abs(ll[~test].sum() - train[0, 1]))
    print(f"5. cross-validation bookkeeping: largest log-likelihood error {worst:.1e}")
    ok &= worst < 1e-6

    # 6: the quick search against the full grid.
    small = engine.Data(data.ids[:10], obs[:10].copy(), paddle[:10].copy(), data.width[:10].copy(), hit[:10].copy())
    axes = {"sd_hit": engine.NOISE_SDS, "sd_miss": engine.NOISE_SDS}
    make = lambda sd_hit, sd_miss: engine.constant_noise(sd_hit, ((sd_hit / sd_miss) ** 2, 1.0))
    full = search.grid_search(small, small.hit, axes, make, threads)
    quick = search.coordinate_search(small, small.hit, axes, make,
                                     [{"sd_hit": sd, "sd_miss": sd} for sd in engine.NOISE_SDS], threads)
    same = int((full.choice == quick.choice).all(axis=2).sum())
    gap = (quick.losses(small) - full.losses(small)).mean()
    print(f"6. search: the quick search picks the grid's best setting in {same} of {full.choice[..., 0].size} "
          f"participant-folds, using {quick.n_evaluated} tasks instead of {full.n_evaluated}; "
          f"held-out log loss differs by {gap:+.5f}")
    ok &= same >= 0.95 * full.choice[..., 0].size and abs(gap) < 2e-4

    # 7: confidence powers, on a few of the same blocks.
    power_models = [models[0], models[2], models[3]]  # main model, constant noise 6.5 and 20
    n_compared, n_diff, max_diff = 0, 0, 0.0
    for (ref_sd, ref_vol), (sd, vol) in power_models:
        for cond, power_sets, mult_sets in ((hit, POWER_PAIRS, [(1, 1), (2, 0.5)]),
                                            (by_width, POWER_QUADS, [(1, 1, 1, 1), (2, 1, 0.5, 3)])):
            for powers in power_sets:
                for mults in mult_sets:
                    for s, b in picks[:4]:
                        want, _ = reference.ideal_paddle(obs[s, b], cond[s, b], mults, ref_sd, ref_vol, powers)
                        got = engine.ideal_locations(obs[s, b], cond[s, b], engine.point(sd, vol, mults, powers))
                        diff = np.abs(engine.circ_diff(got, want))
                        n_compared += diff.size
                        n_diff += int((diff > 1e-9).sum())
                        max_diff = max(max_diff, float(diff.max()))
    print(f"7. confidence powers: {n_diff} of {n_compared} ideal locations differ from the reference; "
          f"largest difference {max_diff:.2f} deg")
    ok &= max_diff <= 0.1 + 1e-9 and n_diff <= 0.001 * n_compared

    # 8: the grouped response likelihood, with random parameters within the fit's bounds.
    setting = engine.constant_noise(engine.NOISE_SDS[9])
    group_codes = {2: hit, 3: np.minimum(by_width, 2).astype(np.uint8), 4: by_width}
    worst = 0.0
    for n_groups, codes in group_codes.items():
        for s, b in picks:
            ideal = engine.ideal_locations(obs[s, b], hit[s, b], setting)
            for _ in range(5):
                per_group = np.column_stack([np.exp(rng.uniform(0, np.log(60), n_groups)),
                                             rng.uniform(1e-4, 0.59, n_groups)]).ravel()
                params = [*per_group, rng.uniform(5, 40)]
                want = reference.location_log_likelihood(obs[s, b], paddle[s, b], ideal, params, codes[s, b])
                got = engine.block_log_likelihood(obs[s, b], paddle[s, b], ideal, params, codes[s, b])
                worst = max(worst, float(np.abs(got - want).max()))
    print(f"8. response groups, likelihood: largest error in a per-response log density {worst:.1e}")
    ok &= worst < 1e-8

    # 9: the grouped fit (after a missed beam, after a caught one) on a few participant-folds.
    grouped = dataclasses.replace(data, groups=hit, group_names=("after_miss", "after_hit"))
    worst_own, least_margin = 0.0, np.inf
    for s, fold in ((0, 0), (7, 2), (21, 4)):
        train, _, params = engine.evaluate(grouped, hit, [s], [setting], threads)
        blocks = [(obs[s, b], paddle[s, b], engine.ideal_locations(obs[s, b], hit[s, b], setting), hit[s, b])
                  for b in range(n_blocks) if b % engine.N_FOLDS != fold]
        own = sum(reference.location_log_likelihood(o, p, i, params[0, fold], g).sum() for o, p, i, g in blocks)
        worst_own = max(worst_own, abs(own - train[0, fold]))
        least_margin = min(least_margin, train[0, fold] - slow_grouped_fit(blocks, 2, rng))
    print(f"9. response groups, fit: the core's training log likelihood recomputed in Python is off by at most "
          f"{worst_own:.1e}; against a slow Python fit from several starts its smallest lead is {least_margin:+.4f} nats")
    ok &= worst_own < 1e-6 and least_margin > -1e-3

    # 10: the continuous search.
    few = engine.Data(data.ids[:4], obs[:4].copy(), paddle[:4].copy(), data.width[:4].copy(), hit[:4].copy())
    # (a) One parameter: against scoring every point of the noise SD lattice.
    make = lambda noise_sd: engine.constant_noise(noise_sd)
    lattice = [engine.NOISE_SD.value(k) for k in range(engine.NOISE_SD.K + 1)]
    everywhere = search.grid_search(few, few.hit, {"noise_sd": lattice}, make, threads)
    plain = continuous.search(few, few.hit, {"noise_sd": engine.NOISE_SD}, make,
                              [{"noise_sd": sd} for sd in engine.NOISE_SDS], threads)
    short = (everywhere.train_ll - plain.train_ll).max()
    # (b) Two parameters, started from (a): never below it on training blocks.
    make2 = lambda noise_sd, miss_mult: engine.constant_noise(noise_sd, (miss_mult, 1.0))
    seeds = [[[{"noise_sd": plain.values("noise_sd")[s, f], "miss_mult": 1.0}] for f in range(engine.N_FOLDS)]
             for s in range(len(few.ids))]
    child = continuous.search(few, few.hit, {"noise_sd": engine.NOISE_SD, "miss_mult": engine.MULT}, make2,
                              seeds, threads)
    nested = (child.train_ll - plain.train_ll).min()
    # (c) Participant 4 has no wide-paddle trials in fold 0's training blocks, so a multiplier
    # for wide-paddle trials cannot affect that fold's fit and must stay at its seed value.
    one = engine.Data(data.ids[4:5], obs[4:5].copy(), paddle[4:5].copy(), data.width[4:5].copy(), hit[4:5].copy())
    wide = (one.width > 90).astype(np.uint8)
    assert wide[0, np.arange(n_blocks) % engine.N_FOLDS != 0].sum() == 0
    make3 = lambda noise_sd, wide_mult: engine.constant_noise(noise_sd, (1.0, wide_mult))
    by_paddle = continuous.search(one, wide, {"noise_sd": engine.NOISE_SD, "wide_mult": engine.MULT}, make3,
                                  [[[{"noise_sd": 16.76, "wide_mult": 0.5}]] * engine.N_FOLDS], threads)
    stays = bool(by_paddle.values("wide_mult")[0, 0] == 0.5 and by_paddle.held[0, 0, 1])
    elsewhere = int((by_paddle.values("wide_mult")[0, 1:] != 0.5).sum())
    print(f"10. continuous search: at most {max(short, 0):.2f} nats of training likelihood below the best of all "
          f"{len(lattice)} lattice points, using {plain.n_evaluated} tasks instead of {everywhere.n_evaluated}; "
          f"a model started from its parent never fits worse (smallest gain {nested:.2f}); a multiplier with "
          f"no trials to act on {'stays at its seed' if stays else 'MOVED'} (it moved in {elsewhere} of the 4 folds that have such trials)")
    ok &= short <= 0.3 and nested >= 0 and stays and elsewhere >= 3

    # 11 to 13: the column model of moving, with two sets of columns. Four columns: after a
    # caught beam a constant, the error in half paddle widths, and whether the previous
    # response was a move; after a missed beam a constant. Eight: the same four for each
    # paddle width.
    caught = hit.astype(float)
    four = np.stack([caught, caught * engine.relative_error(data), caught * engine.moved_last_time(data),
                     1 - caught], axis=-1)
    four_names = ("floor", "slope", "moved_last_time", "after_miss")
    is_wide = (data.width > 90)[..., None]
    eight = np.concatenate([four * ~is_wide, four * is_wide], axis=-1)
    eight_names = tuple(f"{name}_{width}" for width in ("narrow", "wide") for name in four_names)
    with_four = dataclasses.replace(data, columns=four, column_names=four_names)
    with_eight = dataclasses.replace(data, columns=eight, column_names=eight_names)

    # 11: the likelihood, with random weights of several sizes.
    worst = 0.0
    for columns in (four, eight):
        for s, b in picks:
            ideal = engine.ideal_locations(obs[s, b], hit[s, b], setting)
            for size in (1.0, 4.0, engine.WEIGHT_BOUND):
                params = [*rng.uniform(-size, size, columns.shape[-1]), rng.uniform(5, 40)]
                want = reference.location_log_likelihood_columns(obs[s, b], paddle[s, b], ideal, columns[s, b], params)
                got = engine.block_log_likelihood(obs[s, b], paddle[s, b], ideal, params, columns=columns[s, b])
                worst = max(worst, float(np.abs(got - want).max()))
    print(f"11. column model, likelihood: largest error in a per-response log density {worst:.1e}")
    ok &= worst < 1e-8

    # 12: the fit, on a few participant-folds.
    worst_own, least_margin = 0.0, np.inf
    for with_columns in (with_four, with_eight):
        for s, fold in ((0, 0), (7, 2), (21, 4)):
            train, _, params = engine.evaluate(with_columns, hit, [s], [setting], threads)
            blocks = [(obs[s, b], paddle[s, b], engine.ideal_locations(obs[s, b], hit[s, b], setting),
                       with_columns.columns[s, b]) for b in range(n_blocks) if b % engine.N_FOLDS != fold]
            own = sum(reference.location_log_likelihood_columns(o, p, i, c, params[0, fold]).sum()
                      for o, p, i, c in blocks)
            worst_own = max(worst_own, abs(own - train[0, fold]))
            least_margin = min(least_margin, train[0, fold] - slow_column_fit(blocks, rng))
    print(f"12. column model, fit: the core's training log likelihood recomputed in Python is off by at most "
          f"{worst_own:.1e}; against a slow Python fit from several starts its smallest lead is {least_margin:+.4f} nats")
    ok &= worst_own < 1e-6 and least_margin > -1e-3

    # 13: starting weights, for everybody at one learner setting.
    settings = [setting] * len(everyone)
    train_four, _, fitted_four = engine.evaluate(with_four, hit, everyone, settings, threads)
    from_zero, _, _ = engine.evaluate(with_eight, hit, everyone, settings, threads)
    # The 4-column fit written as an 8-column one: its weights for both widths, then its move SD.
    starts = np.concatenate([fitted_four[..., :4], fitted_four[..., :4], fitted_four[..., 4:]], axis=-1)
    from_parent = dataclasses.replace(with_eight, column_starts=starts)
    train_eight, _, fitted_eight = engine.evaluate(from_parent, hit, everyone, settings, threads)
    nested = (train_eight - train_four).min()
    start_gap = np.abs(train_eight - from_zero).max()
    # Participant 4 has no wide-paddle trials in fold 0's training blocks (see 10c), so that
    # fold cannot determine the four wide-paddle weights.
    held = from_parent.held_weights(4, 0)
    stays = bool(held[4:].all() and not held[:4].any()
                 and (fitted_eight[4, 0, :8][held] == starts[4, 0, :8][held]).all())
    elsewhere = int((fitted_eight[4, 1:, 4:8] != starts[4, 1:, 4:8]).all(axis=1).sum())
    print(f"13. column model, starting weights: 8 columns started from the 4-column fit never fit worse "
          f"(smallest gain {nested:.1e} nats) and end within {start_gap:.1e} nats of the fit from zero weights; "
          f"weights with no trials to act on {'stay at their starts' if stays else 'MOVED'} (they moved in "
          f"{elsewhere} of the 4 folds that have such trials)")
    ok &= nested > -1e-6 and start_gap < 1e-3 and stays and elsewhere == 4

    # 14 to 16: the landing model on top of the four columns. The aim is pulled toward the
    # beam and toward the paddle's old location, each pull with a constant part and a part
    # that follows the size of the error.
    error = np.minimum(engine.relative_error(data), 2.0) - 0.7
    ones = np.ones(obs.shape)
    terms = [("mix_beam", obs, ones, (-1.0, 2.0)), ("mix_old", paddle, ones, (-1.0, 1.5)),
             ("mix_beam_error", obs, error, (-2.0, 2.0)), ("mix_old_error", paddle, error, (-2.0, 2.0))]
    aim_starts = [{"mix_beam": 0.4, "mix_old": 0.4}]

    def landing_model(terms, scatter, aim_starts=aim_starts, start_values=None):
        """The four columns with a landing model, started from (and floored at) the 4-column fit."""
        model = dataclasses.replace(with_four, landing=engine.Landing(terms, scatter, aim_starts if terms else ()))
        names = model.param_names
        given = np.zeros((*fitted_four.shape[:2], len(names)))
        given[..., :4] = fitted_four[..., :4]
        given[..., names.index("move_sd_deg")] = fitted_four[..., 4]
        for name, value in (start_values or {}).items():
            given[..., names.index(name)] = value
        model.landing_starts, model.landing_floors = engine.landing_starts(model, given)
        return model

    # 14: the likelihood, with random parameters.
    worst = 0.0
    full = engine.Landing(terms)
    for scatter, numbers in engine.SCATTERS.items():
        for n_aim in (0, 2, 4):
            for s, b in picks:
                ideal = engine.ideal_locations(obs[s, b], hit[s, b], setting)
                params = [*rng.uniform(-6, 6, 4), *(rng.uniform(lo, hi) for lo, hi in full.bounds[:n_aim]),
                          np.exp(rng.uniform(np.log(1.1), np.log(200)))]
                if "wide_share" in numbers:
                    params += [rng.choice([0.0, 0.003, 0.1, 0.9]), np.exp(rng.uniform(np.log(1.5), np.log(220)))]
                if "distance_power" in numbers:
                    params.append(rng.uniform(-0.5, 2.5))
                anchors, aim_columns = full.anchors[s, b, :, :n_aim], full.columns[s, b, :, :n_aim]
                want = reference.location_log_likelihood_landing(paddle[s, b], ideal, four[s, b], anchors, aim_columns,
                                                                 params, scatter)
                got = engine.block_log_likelihood_landing(paddle[s, b], ideal, four[s, b], anchors, aim_columns,
                                                          params, scatter)
                worst = max(worst, float(np.abs(got - want).max()))
    as_columns = 0.0
    for s, b in picks:
        ideal = engine.ideal_locations(obs[s, b], hit[s, b], setting)
        params = [*rng.uniform(-6, 6, 4), rng.uniform(5, 40)]
        got = engine.block_log_likelihood_landing(paddle[s, b], ideal, four[s, b], None, None, params)
        want = engine.block_log_likelihood(obs[s, b], paddle[s, b], ideal, params, columns=four[s, b])
        as_columns = max(as_columns, float(np.abs(got - want).max()))
    print(f"14. landing model, likelihood: largest error in a per-response log density {worst:.1e}; "
          f"with one width and no aim terms it differs from the column model by at most {as_columns:.1e}")
    ok &= worst < 1e-8 and as_columns < 1e-10

    # 15: the fit, on a few participant-folds.
    worst_own, least_margin = 0.0, np.inf
    for scatter in ("one_width", "two_widths_by_distance"):
        model = landing_model(terms, scatter)
        for s, fold in ((0, 0), (7, 2), (21, 4)):
            train, _, params = engine.evaluate(model, hit, [s], [setting], threads)
            blocks = [(paddle[s, b], engine.ideal_locations(obs[s, b], hit[s, b], setting), four[s, b],
                       model.landing.anchors[s, b], model.landing.columns[s, b])
                      for b in range(n_blocks) if b % engine.N_FOLDS != fold]
            own = sum(reference.location_log_likelihood_landing(p, i, c, a, ac, params[0, fold], scatter).sum()
                      for p, i, c, a, ac in blocks)
            worst_own = max(worst_own, abs(own - train[0, fold]))
            slow = slow_landing_fit(blocks, model.landing.bounds, scatter, model.landing_starts[s, fold][:3])
            least_margin = min(least_margin, train[0, fold] - slow)
    print(f"15. landing model, fit: the core's training log likelihood recomputed in Python is off by at most "
          f"{worst_own:.1e}; against a slow Python fit from several starts its smallest lead is {least_margin:+.4f} nats")
    ok &= worst_own < 1e-6 and least_margin > -1e-3

    # 16: the parent's fit as the floor, for everybody at one learner setting.
    nested = np.inf
    for scatter in engine.SCATTERS:
        train_landing, _, _ = engine.evaluate(landing_model(terms, scatter), hit, everyone, settings, threads)
        nested = min(nested, float((train_landing - train_four).min()))
    train_plain, _, _ = engine.evaluate(landing_model([], "one_width"), hit, everyone, settings, threads)
    same = float(np.abs(train_plain - train_four).max())
    # A pull toward the beam that acts only on wide-paddle trials: participant 4's fold 0
    # has none in its training blocks (see 13), so that fold cannot determine its weight.
    wide_only = [terms[1], ("mix_beam_wide", obs, (data.width > 90).astype(float), (-1.0, 2.0))]
    model = landing_model(wide_only, "one_width", aim_starts=(), start_values={"mix_beam_wide": 0.3})
    _, _, fitted = engine.evaluate(model, hit, everyone, settings, threads)
    held = model.held_weights(4, 0)
    stays = bool(held[5] and not held[:5].any() and fitted[4, 0, 5] == 0.3)
    elsewhere = int((fitted[4, 1:, 5] != 0.3).sum())
    print(f"16. landing model, parent and starts: started from the 4-column fit no scatter family fits worse "
          f"(smallest gain {nested:.1e} nats); with one width and no aim terms it has that fit's training log likelihood "
          f"to within {same:.1e}; "
          f"an aim weight with no trials to act on {'stays at its start' if stays else 'MOVED'} (it moved in "
          f"{elsewhere} of the 4 folds that have such trials)")
    ok &= nested > -1e-6 and same < 1e-6 and stays and elsewhere == 4

    # 17: rule models. Gate: response_by_position's four columns and the run of stays.
    # Aim: the error inside the paddle, the error beyond its edge, and the inside part
    # times the recent update fraction.
    trials = rule.Trials(data)
    inside, outside = trials.split_at(trials.half)
    gate = np.stack([trials.caught, trials.caught * trials.relative, trials.caught * trials.moved_last,
                     1 - trials.caught, np.log1p(trials.stay_run)], axis=-1)
    aim = np.stack([inside, outside, (trials.recent_fraction(3) - rule.NEUTRAL_FRACTION) * inside], axis=-1)
    worst_density = worst_gradient = worst_integral = worst_fit = 0.0
    for execution in rule.EXECUTIONS:
        for lapse in (False, True):
            model = rule.Rule(gate, ("floor", "slope", "moved_last_time", "after_miss", "stay_run"), aim,
                              ("share_inside", "share_outside", "recent_gain"),
                              ({"share_inside": 0.5, "share_outside": 0.9},), execution=execution, lapse=lapse)
            values = [-1.0, 3.0, 1.0, 4.0, -0.5, 0.5, 0.85, 0.2] + ([6.0] if execution else []) \
                + [3.0, 9.0, 0.2, 0.6] + ([0.02] if lapse else [])
            theta = rule.inner(model, values) + rng.normal(0, 0.05, len(values))
            for s, block in ((0, 3), (7, 11), (22, 5)):
                rows = model.rows(s, np.array([block]), trials)
                fast, gradient = rule.log_density(model, theta, rows, want_grad=True)
                slow = reference.rule_log_density(*rows, rule.report(model, theta), execution, lapse)
                worst_density = max(worst_density, float(np.abs(fast - slow).max()))
                for i in range(len(theta)):
                    step = np.zeros(len(theta))
                    step[i] = 1e-6
                    numeric = (rule.log_density(model, theta + step, rows) - rule.log_density(model, theta - step, rows)) / 2e-6
                    scale = 1 + np.abs(gradient[:, i]).max()
                    worst_gradient = max(worst_gradient, float(np.abs(numeric - gradient[:, i]).max() / scale))
                # The density of one response over the whole circle, on a 0.01 degree grid.
                grid = np.arange(-180.0, 180.0, 0.01)
                one = tuple(np.repeat(x[40:41], len(grid), axis=0) for x in rows[1:])
                worst_integral = max(worst_integral,
                                     abs(float(np.exp(rule.log_density(model, theta, (grid, *one))).sum() * 0.01) - 1))
            if execution == "minimum" and not lapse:
                for s, fold in ((0, 0), (17, 3)):
                    rows = model.rows(s, np.arange(n_blocks)[np.arange(n_blocks) % engine.N_FOLDS != fold], trials)
                    fitted, train = rule.fit(model, rows)
                    own = reference.rule_log_density(*rows, rule.report(model, fitted), execution, lapse).sum()
                    worst_fit = max(worst_fit, abs(float(own) - train))
    print(f"17. rule models: fast log densities differ from the reference by at most {worst_density:.1e}; "
          f"gradients from finite differences by {worst_gradient:.1e} (relative); the density's integral over the "
          f"circle from 1 by {worst_integral:.1e}; a fit's training log likelihood recomputed in the reference "
          f"is off by {worst_fit:.1e}")
    ok &= worst_density < 1e-8 and worst_gradient < 1e-5 and worst_integral < 1e-6 and worst_fit < 1e-6

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
