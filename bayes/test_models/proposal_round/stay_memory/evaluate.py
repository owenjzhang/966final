"""Participant-block cross-validation of action-contingent retention."""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = Path(os.environ.get("STAY_MEMORY_BUILD", BAYES.parents[2]/"codex"/"stay_memory_build"))
WORK.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
for key in ("TMPDIR", "CLANG_MODULE_CACHE_PATH", "XDG_CACHE_HOME"):
    os.environ[key] = str(WORK)
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(BAYES))

import numpy as np
from core import engine, reference
engine.BUILD_DIR = WORK

GRID = (6, 9, 13, 18, 25, 35, 48)
WEIGHTS = (1, .65, .35, .1, 0)
ARMS = ("stay", "general", "catch")
FOLDS = np.arange(15) % 5


def library():
    target = WORK/"retention.dylib"
    subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES/"core"),
                    str(HERE/"learner.cpp"), "-o", str(target)], check=True)
    lib = ctypes.CDLL(str(target))
    vec = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    byte = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    integer, real = ctypes.c_int, ctypes.c_double
    lib.retention.argtypes = [vec, byte, integer, integer, real, real, vec]
    lib.retention.restype = integer
    lib.train_folds.argtypes = [vec]*3 + [integer]*2 + [vec]*2
    lib.train_folds.restype = None
    return lib


def ideals(lib, obs, condition, sd, weight):
    x = np.ascontiguousarray(obs, dtype=float)
    c = np.ascontiguousarray(condition, dtype=np.uint8)
    assert x.shape == c.shape
    result = np.empty_like(x)
    rc = lib.retention(x, c, x.size//x.shape[-1], x.shape[-1], sd, weight, result)
    if rc:
        raise ValueError(f"Nonfinite filter on row {rc-1}")
    return result


def synthetic(lib):
    beam = np.array([357.2, 31.5, 25.3, 80.2, 6.1, 290.4])
    flag = np.array([0, 1, 1, 0, 1, 0], dtype=np.uint8)
    sd = 18
    grid = np.arange(360)
    delta = engine.circ_diff(grid[:, None], grid[None, :])
    transition = np.exp(-.5*(delta/15)**2)
    transition /= transition.sum(axis=0)
    reward = reference._expected_reward_table((sd,))
    error = 0
    for r in WEIGHTS:
        out = ideals(lib, beam, flag, sd, r)
        prior = np.full(360, 1/360)
        for i, x in enumerate(beam):
            ll = -.5*(engine.circ_diff(x, grid)/sd)**2
            with np.errstate(all="ignore"):
                full = prior*np.exp(ll)
                predictive = transition @ (full/full.sum())
                utility = predictive @ reward
                assert np.isfinite(utility).all()
                ref = .1*(int(utility.argmax())//2)
                partial = prior*np.exp((r if flag[i] else 1)*ll)
                prior = transition @ (partial/partial.sum())
            error = max(error, abs(engine.circ_diff(out[i], ref)))
    assert error < 1e-8
    toggle = flag.copy()
    toggle[1] = 0
    a, b = (ideals(lib, beam, mask, sd, .1) for mask in (flag, toggle))
    assert np.array_equal(a[:2], b[:2]) and abs(engine.circ_diff(a[2], b[2])) > 1
    return {"dense_reference_max_deg": float(error), "weight_checks": len(WEIGHTS),
            "synthetic_beam_deg": beam.tolist(), "stay_flags": flag.tolist(), "toggle_index": 1,
            "next_aim_with_stay_deg": a.tolist(), "next_aim_with_move_deg": b.tolist()}


def mechanism_masks(paddle, hit):
    stay = np.zeros_like(hit)
    stay[:, :-1] = np.abs(engine.circ_diff(paddle[:, 1:], paddle[:, :-1])) <= 1e-9
    return {"stay": stay, "catch": hit, "general": np.ones_like(hit)}


def record(sd, weight, params, train):
    return dict(sd=float(sd), weight=float(weight), params=dict(zip(engine.PARAM_NAMES, map(float, params))),
                train_log_likelihood=float(train))


def fit_subject(lib, obs, paddle, hit, archive):
    masks = mechanism_masks(paddle, hit)
    anchors = [fold["noise_sd"] for fold in archive["folds"]]
    stored = []
    for f, base in enumerate(archive["folds"]):
        assert base["test_blocks"] == np.flatnonzero(FOLDS == f).tolist()
        stored.append(record(base["noise_sd"], 1, [base["params"][k] for k in engine.PARAM_NAMES],
                             base["train_log_likelihood"]))
    winners = {arm: list(stored) for arm in ("null", *ARMS)}
    for sd in dict.fromkeys([*GRID, *anchors]):
        admissible = list(range(5)) if sd in GRID else [i for i, anchor in enumerate(anchors) if sd == anchor]
        for r in WEIGHTS:
            for arm in (("general",) if r == 1 else ARMS):
                output = ideals(lib, obs, masks[arm], sd, r)
                training, theta = np.empty(5), np.empty((5,3))
                lib.train_folds(obs, paddle, output, *obs.shape, training, theta)
                for group in (ARMS if r == 1 else (arm,)):
                    for f in admissible:
                        if training[f] > winners[group][f]["train_log_likelihood"] + 1e-5:
                            winners[group][f] = record(sd, r, theta[f], training[f])
    logs = {}
    out = {"subject": archive["subject"]}
    max_null_diff = 0
    max_core_diff = 0
    for arm, folds in winners.items():
        densities = np.empty((15, 99))
        reports = []
        for f, fit in enumerate(folds):
            test = np.flatnonzero(FOLDS == f)
            mask = masks["general" if arm == "null" else arm]
            pred = ideals(lib, obs[test], mask[test], fit["sd"], fit["weight"])
            theta = [fit["params"][k] for k in engine.PARAM_NAMES]
            for j, b in enumerate(test):
                densities[b] = engine.block_log_likelihood(obs[b], paddle[b], pred[j], theta)
                if arm == "null":
                    standard = engine.ideal_locations(obs[b], np.zeros(obs.shape[-1], dtype=np.uint8),
                                                      engine.constant_noise(fit["sd"]))
                    max_core_diff = max(max_core_diff, np.abs(engine.circ_diff(standard,pred[j])).max())
            fold_loss = -float(densities[test].mean())
            reports.append(dict(**fit, fold=f, test_blocks=test.tolist(), heldout_loss=fold_loss))
            if arm == "null":
                max_null_diff = max(max_null_diff, abs(fold_loss-archive["folds"][f]["heldout_log_loss"]))
        assert np.isfinite(densities).all()
        logs[arm] = densities
        out[arm] = {"heldout_loss": -float(densities.mean()), "folds": reports}
    return out, logs, max_null_diff, max_core_diff


def matched(logs, data):
    # On response t+1, use prior response t and the beam, width and reward that preceded it.
    prior_stay = np.abs(engine.circ_diff(data.paddle[:,:,1:-1], data.paddle[:,:,:-2])) <= 1e-9
    width = data.width[:, :, :-2]
    rel = np.abs(engine.circ_diff(data.obs[:,:,:-2], data.paddle[:,:,:-2]))/(width/2)
    bins = np.minimum(np.floor(rel*4),8).astype(int)
    strata = bins+9*data.hit[:,:,:-2].astype(int)+18*(width>90)
    gains = (logs["stay"]-logs["general"])[:,:,1:]
    people = []
    for s, name in enumerate(data.ids):
        weighted = np.zeros(2)
        weight = 0
        covered = [0,0]
        for group in np.unique(strata[s]):
            mask = strata[s] == group
            cells = [mask & prior_stay[s], mask & ~prior_stay[s]]
            a,b = (int(k.sum()) for k in cells)
            if min(a,b) >= 2:
                h = 2*a*b/(a+b)
                weight += h
                weighted += h*np.array([gains[s][k].mean() for k in cells])
                covered[0] += a
                covered[1] += b
        people.append(dict(subject=name, matched_stays=covered[0], matched_moves=covered[1],
                           after_stay_gain=float(weighted[0]/weight) if weight else None,
                           after_move_gain=float(weighted[1]/weight) if weight else None,
                           difference=float((weighted[0]-weighted[1])/weight) if weight else None))
    return people


def describe(x):
    x = np.asarray(x)
    return {"mean":float(x.mean()),"sem":float(x.std(ddof=1)/np.sqrt(len(x))),"n":len(x)}


def paired(x):
    return dict(**describe(x), improved=int((x < -1e-9).sum()), tied=int((np.abs(x) <= 1e-9).sum()),
                worse=int((x > 1e-9).sum()))


def main():
    data = engine.load_data()
    prior = json.loads((BAYES/"models/constant_noise/results.json").read_text())
    assert data.obs.shape == (30,15,100) and data.ids == [x["subject"] for x in prior["subjects"]]
    lib = library()
    checks = synthetic(lib)
    subjects, person_logs = [], []
    null_diff, core_diff = 0, 0
    for i, row in enumerate(prior["subjects"]):
        out, logs, null, core = fit_subject(lib, data.obs[i], data.paddle[i], data.hit[i], row)
        subjects.append(out)
        person_logs.append(logs)
        null_diff, core_diff = max(null_diff,null), max(core_diff,core)
        print(f"Completed {i+1}/30", flush=True)
    logs = {arm: np.stack([p[arm] for p in person_logs]) for arm in person_logs[0]}
    np.savez_compressed(HERE/"heldout.npz", subjects=data.ids, **logs)
    losses = {arm: -v.mean(axis=(1,2)) for arm,v in logs.items()}
    checks.update(max_null_fold_diff=float(null_diff), max_null_core_aim_deg=float(core_diff))
    assert null_diff < 1e-9 and core_diff < 1e-9
    assert abs(losses["null"].mean()-3.48538373699)<1e-9
    match = matched(logs, data)
    summary = {"means": {k:describe(v) for k,v in losses.items()},
               "stay_minus":{k:paired(losses["stay"]-losses[k]) for k in ("null","general","catch")},
               "matched_gain_after_stay_minus_after_move":describe([p["difference"] for p in match
                                                                        if p["difference"] is not None]),
               "selected_retention":{a:{str(r):sum(f["weight"]==r for p in subjects for f in p[a]["folds"])
                                         for r in WEIGHTS} for a in ARMS}}
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary, checks=checks,
        sd_grid=GRID, weights=WEIGHTS, matched=match, subjects=subjects), indent=1, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
