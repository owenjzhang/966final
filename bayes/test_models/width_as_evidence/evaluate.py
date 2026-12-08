"""Five-fold comparison of persistent width evidence and matched controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
BAYES = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH", "JOBLIB_TEMP_FOLDER"):
    os.environ[key] = str(WORK)
tempfile.tempdir = str(WORK)
sys.path.insert(0, str(BAYES))
import numpy as np
from core import engine, rule
from models.tolerance_zone import evaluate as tolerance
engine.BUILD_DIR = WORK

FIXED = (2, 3, 5, 8, 12, 17, 25, 40, 60)
LOW = (3, 8, 17, 30)
ODDS = (1, 2, 4)
ARMS = ("ordinary", "no_cue", "width_cue")
LAYERS = ("original", "A2")
BLOCKS = np.arange(15)
FOLDS = [(BLOCKS[BLOCKS % 5 != f], BLOCKS[BLOCKS % 5 == f]) for f in range(5)]


@lru_cache(None)
def native():
    dest = WORK / "cue.dylib"
    sources = [HERE / "learner.cpp"] + [BAYES / "core" / f for f in engine.SOURCES]
    if not dest.exists() or any(s.stat().st_mtime > dest.stat().st_mtime for s in sources):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES / "core"),
                        str(sources[0]), "-o", str(dest)], check=True)
    lib = ctypes.CDLL(str(dest))
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i, d = ctypes.c_int, ctypes.c_double
    lib.cue_locations.argtypes = [arr, arr, i, i, d, d, i, arr, arr]
    lib.cue_locations.restype = i
    lib.paper_folds.argtypes = [arr, arr, arr, i, i, i, arr, arr, arr]
    lib.paper_folds.restype = None
    return lib


def locations(obs, width, sd, odds, transient=False):
    """odds = 0 selects the exact core single-state noise model."""
    if odds == 0:
        return np.stack([engine.ideal_locations(o, np.zeros(len(o), np.uint8), engine.constant_noise(sd))
                         for o in obs]), None
    out, prob = np.empty(obs.shape), np.empty(obs.shape)
    rc = native().cue_locations(np.ascontiguousarray(obs), np.ascontiguousarray(width),
                                *obs.shape, sd, odds, transient, out, prob)
    if rc or not np.all(np.isfinite(out)) or not np.all((prob >= 0) & (prob <= 1)):
        raise ArithmeticError(f"Invalid update at {rc}")
    return out, prob


def make_rule(data, trials, ideal):
    diff = engine.circ_diff(ideal[None, :, :-1], data.paddle[..., :-1])
    inside = np.sign(diff) * np.minimum(np.abs(diff), trials.half)
    outside = diff - inside
    return rule.Rule(*tolerance.gate(trials), *tolerance.aim(trials, inside, outside),
                     tolerance.AIM_STARTS, execution="minimum")


def paper_fit(data, ideal):
    train, held, params = np.empty(5), np.empty(5), np.empty((5, 3))
    native().paper_folds(data.obs[0], data.paddle[0], ideal, *ideal.shape, 5, train, held, params)
    return train, held, params


def density(layer, data, trials, ideal, model, indices, params):
    if layer == "A2":
        return rule.log_density(model, rule.inner(model, params), model.rows(0, indices, trials)).reshape(len(indices), -1)
    return np.stack([engine.block_log_likelihood(data.obs[0,b], data.paddle[0,b], ideal[b], params) for b in indices])


def a2_score(model, ll, theta):
    n = len(model.aim_names) + len(model.gate_names)
    return float(ll - 0.5 * model.penalty * np.square(theta[:n]).sum())


def record(sd, odds, ll, score, names, params):
    return dict(noise_sd_low=sd, noise_sd_high=2*sd if odds else sd, cue_odds=odds if odds else 1,
                states=2 if odds else 1, train_log_likelihood=float(ll),
                train_selection_score=float(score), params=dict(zip(names, map(float, params))))


def fit_person(s):
    all_data = engine.load_data()
    data = engine.Data([all_data.ids[s]], *(a[s:s+1] for a in (all_data.obs, all_data.paddle, all_data.width, all_data.hit)))
    trials = rule.Trials(data)
    archive = json.loads((BAYES / "test_models/causal_drift/results.json").read_text())["subjects"][s]
    assert archive["subject"] == data.ids[0]
    best = {layer: {arm: [None]*5 for arm in ARMS} for layer in LAYERS}
    ideals, models = {}, {}
    settings = [(sd, 0) for sd in FIXED] + [(sd, odds) for odds in ODDS for sd in LOW]
    core_train, core_test, core_params = engine.evaluate(data, data.hit, [0]*len(FIXED),
                                   [engine.constant_noise(sd) for sd in FIXED], n_threads=1)
    grid_error = 0.
    for index, (sd, odds) in enumerate(settings):
        ideal = locations(data.obs[0], data.width[0], sd, odds)[0]
        model = make_rule(data, trials, ideal)
        ideals[sd, odds], models[sd, odds] = ideal, model
        paper_train, paper_test, paper_params = paper_fit(data, ideal)
        if not odds:
            for a, b in ((core_train[index], paper_train), (core_test[index], paper_test), (core_params[index], paper_params)):
                grid_error = max(grid_error, np.max(np.abs(a-b)))
            assert grid_error < 1e-7, grid_error
        for f, (train, test) in enumerate(FOLDS):
            ll = paper_train[f]
            candidates = {"original": record(sd, odds, ll, ll, engine.PARAM_NAMES, paper_params[f])}
            if odds:
                theta, ll = rule.fit(model, model.rows(0, train, trials))
                candidates["A2"] = record(sd, odds, ll, a2_score(model, ll, theta), model.names, rule.report(model, theta))
            elif sd == archive["ordinary"][f]["noise_sd"]:
                cached = archive["ordinary"][f]
                assert cached["test_blocks"] == test.tolist()
                params = [cached["params"][n] for n in model.names]
                ll = density("A2", data, trials, ideal, model, train, params).sum()
                score = a2_score(model, ll, rule.inner(model, params))
                np.testing.assert_allclose([ll,score], [cached["train_log_likelihood"], cached["penalized_train_log_likelihood"]], rtol=0, atol=1e-7)
                candidates["A2"] = record(sd, odds, ll, score, model.names, params)
            eligible = ARMS if not odds else ARMS[1:] if odds == 1 else ARMS[2:]
            for layer, cand in candidates.items():
                for arm in eligible:
                    previous = best[layer][arm][f]
                    if previous is None or cand["train_selection_score"] > previous["train_selection_score"]:
                        best[layer][arm][f] = cand
    assert all(best[l]["ordinary"][f]["train_selection_score"] <= best[l]["no_cue"][f]["train_selection_score"] <=
               best[l]["width_cue"][f]["train_selection_score"] for l in LAYERS for f in range(5))
    switch = np.zeros_like(trials.move[0], dtype=bool)
    switch[:,1:] = (data.width[0,:,1:-1] > 90) != (data.width[0,:,:-2] > 90)
    arrays = {}
    out = {"subject":data.ids[0], "switch_trials": int(switch.sum()), "grid_error": float(grid_error)}
    for layer in LAYERS:
        out[layer] = {}
        for arm in (*ARMS, "transient"):
            key = f"{layer}_{arm}"
            arr = np.full((15,99), np.nan)
            folds = []
            for f, (_, test) in enumerate(FOLDS):
                winner = best[layer]["width_cue" if arm == "transient" else arm][f]
                sd = winner["noise_sd_low"]
                odds = winner["cue_odds"] if winner["states"] == 2 else 0
                ideal, model = ideals[sd, odds], models[sd, odds]
                if arm == "transient" and odds > 1:
                    ideal = locations(data.obs[0], data.width[0], sd, odds, True)[0]
                    model = make_rule(data, trials, ideal)
                lp = density(layer, data, trials, ideal, model, test, list(winner["params"].values()))
                arr[test] = lp
                if layer == "A2" and arm == "ordinary":
                    assert abs(lp.mean() + archive["ordinary"][f]["heldout_log_loss"]) < 1e-10
                fold_switch = switch[test]
                folds.append(dict(**winner, test_blocks=test.tolist(), heldout_loss=float(-lp.mean()),
                                  switch_count=int(fold_switch.sum()), switch_loss=float(-lp[fold_switch].mean()) if fold_switch.any() else None))
            assert np.isfinite(arr).all()
            arrays[key] = arr
            out[layer][arm] = dict(folds=folds, heldout_loss=float(-arr.mean()),
                                   switch_loss=float(-arr[switch].mean()) if switch.any() else None)
    np.savez_compressed(WORK / f"heldout-{s}.npz", **arrays)
    return out


def paired(deltas):
    x = np.asarray(deltas)
    return dict(mean=float(x.mean()), sem=float(x.std(ddof=1)/np.sqrt(len(x))), people=len(x),
                better=int((x < -1e-10).sum()), worse=int((x > 1e-10).sum()), tied=int((abs(x)<=1e-10).sum()))


def summarize(rows):
    summary = {}
    for layer in LAYERS:
        by_arm = {arm:np.array([r[layer][arm]["heldout_loss"] for r in rows]) for arm in (*ARMS, "transient")}
        deltas = [r[layer]["width_cue"]["switch_loss"] - r[layer]["transient"]["switch_loss"] for r in rows if r["switch_trials"]]
        enhanced = by_arm["width_cue"]
        selection = {arm:{code:sum((f["states"] == 1 if code == "fixed" else f["states"] == 2 and f["cue_odds"] == int(code))
                                    for r in rows for f in r[layer][arm]["folds"]) for code in ("fixed","1","2","4")} for arm in ARMS}
        summary[layer] = dict(mean_loss={name:float(x.mean()) for name,x in by_arm.items()}, fold_counts=selection,
            width_cue_minus_no_cue=paired(enhanced-by_arm["no_cue"]), width_cue_minus_ordinary=paired(enhanced-by_arm["ordinary"]),
            no_cue_minus_ordinary=paired(by_arm["no_cue"]-by_arm["ordinary"]),
            full_minus_transient=paired(enhanced-by_arm["transient"]), full_minus_transient_switch=paired(deltas))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1,2,3,4), default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    native()
    data = engine.load_data()
    assert data.obs.shape == (30,15,100) and np.allclose(np.unique(data.width), [60., 120.])
    from verify import check_filter
    checks = check_filter(data)
    print("Filter checks", checks, flush=True)
    if args.check_only:
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(fit_person, range(len(data.ids))):
            rows.append(row)
            print("Finished participant", len(rows), flush=True)
    archive = json.loads((BAYES / "models/tolerance_zone/variants.json").read_text())
    assert archive["subjects"] == data.ids
    archived_loss = archive["variants"]["A2_hidden_belief_with_edge"]["losses"]
    checks["max_A2_ordinary_loss_difference_from_archive"] = float(max(abs(np.array(archived_loss) -
                                                [r["A2"]["ordinary"]["heldout_loss"] for r in rows])))
    assert checks["max_A2_ordinary_loss_difference_from_archive"] < 1e-10
    checks["max_original_grid_discrepancy_train_test_or_parameters"] = max(r["grid_error"] for r in rows)
    summary = summarize(rows)
    output = dict(n_participants=len(rows), n_locations=44550, n_switch=sum(r["switch_trials"] for r in rows),
                  ordinary_noise=FIXED, two_state_low_noise=LOW, two_state_high_to_low_odds_on_wide=ODDS,
                  checks=checks, summary=summary, subjects=rows, run_seconds=time.monotonic()-start)
    (HERE / "results.json").write_text(json.dumps(output, indent=1, allow_nan=False)+"\n")
    arrays = {f"{l}_{a}":[] for l in LAYERS for a in (*ARMS,"transient")}
    for s in range(len(rows)):
        with np.load(WORK / f"heldout-{s}.npz") as raw:
            for key in arrays:
                arrays[key].append(raw[key])
    np.savez_compressed(HERE / "heldout.npz", subjects=data.ids, **arrays)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
