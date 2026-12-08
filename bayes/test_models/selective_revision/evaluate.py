"""Fit selective consolidation with participant-level blocked cross-validation."""
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
BAYES = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.update({k: str(WORK) for k in (
    "TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH", "JOBLIB_TEMP_FOLDER", "MPLCONFIGDIR")})
os.environ.update({k: "1" for k in (
    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np
sys.path.insert(0, str(BAYES))
from core import engine, rule
from models.tolerance_zone import evaluate as tz
engine.BUILD_DIR = WORK
NOISE = (2, 3, 5, 8, 12, 17, 25, 40, 60)
COST = (0, .25, 1, 4)
LAYERS = ("paper", "A2")
ARMS = ("control", "durable", "current_only")
FOLDS = np.arange(15) % 5
LIB = WORK / "selective.dylib"


def build():
    deps = [HERE / "learner.cpp", *(BAYES / "core" / s for s in ("learner.hpp", "fft360.hpp", "response.hpp"))]
    if not LIB.exists() or LIB.stat().st_mtime < max(p.stat().st_mtime for p in deps):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES/"core"),
                        "-o", str(LIB), str(deps[0])], check=True)
    engine.library()


def native():
    lib = ctypes.CDLL(str(LIB))
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer, floating = ctypes.c_int, ctypes.c_double
    lib.selective.argtypes = [vec]*3 + [integer]*2 + [floating]*2 + [integer] + [vec]*4
    lib.selective.restype = integer
    lib.paper_fits.argtypes = [vec]*3 + [integer]*2 + [vec]*2
    lib.paper_fits.restype = None
    return lib


def history(lib, obs, paddle, width, sd, cost, transient=False):
    arrays = [np.ascontiguousarray(a, dtype=float) for a in (obs, paddle, width)]
    out = [np.empty_like(arrays[0]) for _ in range(4)]
    n = arrays[0].shape[-1]
    failed = lib.selective(*arrays, arrays[0].size//n, n, sd, cost, transient, *out)
    if failed:
        raise ValueError(f"Invalid filter update on row {failed-1}")
    return out


def a2(data, trials, ideal):
    shift = engine.circ_diff(ideal[None, :, :-1], data.paddle[:, :, :-1])
    inside = np.clip(shift, -trials.half, trials.half)
    return rule.Rule(*tz.gate(trials), *tz.aim(trials, inside, shift-inside),
                     tz.AIM_STARTS, execution="minimum")


def scores(layer, obs, paddle, ideal, model, trials, blocks, theta):
    if layer == "paper":
        return np.stack([engine.block_log_likelihood(obs[b], paddle[b], ideal[b], theta) for b in blocks])
    return rule.log_density(model, theta, model.rows(0, blocks, trials)).reshape(len(blocks), -1)


def subgroup_nll(logs, mask):
    return -float(logs[mask].mean()) if mask.any() else None


def fit_subject(job):
    sid, name, obs, paddle, width = job
    lib = native()
    d = engine.Data([name], obs[None], paddle[None], width[None],
                    (np.abs(engine.circ_diff(obs, paddle)) < width/2)[None].astype("uint8"))
    trials = rule.Trials(d)
    best = {(layer, arm, f): None for layer in LAYERS for arm in ARMS[:2] for f in range(5)}
    history_cache = {}
    for cost in COST:
        for sd in NOISE:
            ideal = history(lib, obs, paddle, width, sd, cost)[0]
            history_cache[sd, cost, False] = ideal
            rich = a2(d, trials, ideal)
            paper_ll, paper_theta = np.empty(5), np.empty((5,3))
            lib.paper_fits(obs, paddle, ideal, *obs.shape, paper_ll, paper_theta)
            for f in range(5):
                theta, ll = rule.fit(rich, rich.rows(0, np.flatnonzero(FOLDS != f), trials))
                n = len(rich.gate_names) + len(rich.aim_names)
                penalized = ll - .5 * rich.penalty * theta[:n] @ theta[:n]
                for layer, value, unpenalized, pars in (
                    ("paper", paper_ll[f], paper_ll[f], paper_theta[f]), ("A2", penalized, ll, theta)):
                    for arm in (ARMS[:2] if cost == 0 else ("durable",)):
                        old = best[layer, arm, f]
                        if old is None or value > old[0]:
                            best[layer, arm, f] = (float(value), float(unpenalized), sd, cost, pars)
    out = {"subject": name}
    lp = {}
    subgroup = np.zeros_like(trials.moved[0])
    subgroup[:, 1:] = trials.caught[0,:,:-1].astype(bool) & ~trials.moved[0,:,:-1]
    for layer in LAYERS:
        out[layer] = {}
        for arm in ARMS:
            fold_records = []
            logs = np.empty_like(trials.move[0])
            for f in range(5):
                value, ll, sd, cost, theta = best[layer, "durable" if arm=="current_only" else arm, f]
                key = (sd, cost, arm=="current_only" and cost>0)
                if key not in history_cache:
                    history_cache[key] = history(lib, obs, paddle, width, *key)[0]
                ideal = history_cache[key]
                rich = a2(d, trials, ideal)
                test = np.flatnonzero(FOLDS == f)
                logs[test] = scores(layer, obs, paddle, ideal, rich, trials, test, theta)
                reported = (dict(zip(engine.PARAM_NAMES, theta)) if layer=="paper"
                            else dict(zip(rich.names, rule.report(rich, theta))))
                rec = dict(fold=f, test_blocks=test.tolist(), sd=sd, cost=cost,
                           params=reported, heldout_nll=-float(logs[test].mean()),
                           after_caught_stay_count=int(subgroup[test].sum()),
                           after_caught_stay_nll=subgroup_nll(logs[test], subgroup[test]))
                if arm != "current_only":
                    rec.update(train_log_likelihood=ll, train_selection_score=value)
                fold_records.append(rec)
            assert np.isfinite(logs).all()
            lp[layer+"_"+arm] = logs
            out[layer][arm] = dict(heldout_nll=-float(logs.mean()),
                                   after_caught_stay_nll=subgroup_nll(logs,subgroup), folds=fold_records)
    out["after_caught_stay_count"] = int(subgroup.sum())
    np.savez_compressed(WORK/f"{sid:02d}.npz", **lp, after_caught_stay=subgroup)
    (WORK/f"{sid:02d}.json").write_text(json.dumps(out, allow_nan=False))
    return sid


def describe(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return dict(n=len(v), mean=float(np.mean(v)) if len(v) else None,
                sem=float(np.std(v, ddof=1)/np.sqrt(len(v))) if len(v)>1 else None)


def paired(v):
    return dict(**describe(v), better=int((v < -1e-10).sum()), tied=int((abs(v)<=1e-10).sum()),
                worse=int((v>1e-10).sum()))


def aggregate(ids):
    subjects = [json.loads((WORK/f"{s:02d}.json").read_text()) for s in range(len(ids))]
    archives = [np.load(WORK/f"{s:02d}.npz") for s in range(len(ids))]
    logs = {key: np.stack([a[key] for a in archives]) for key in archives[0].files}
    for a in archives:
        a.close()
    np.savez_compressed(HERE/"heldout.npz", subjects=ids, **logs)
    summary = {}
    for layer in LAYERS:
        entry = {}
        for field in ("heldout_nll", "after_caught_stay_nll"):
            means = {arm: np.array([p[layer][arm][field] for p in subjects],dtype=float) for arm in ARMS}
            entry[field] = {**{arm: describe(v) for arm, v in means.items()},
                            **{"durable_minus_"+arm: paired(means["durable"] - means[arm])
                               for arm in ("control", "current_only")}}
        entry["selected_cost_counts"] = {str(c): sum(row["cost"]==c for p in subjects for row in p[layer]["durable"]["folds"]) for c in COST}
        summary[layer] = entry
    old = json.loads((BAYES/"models/tolerance_zone/variants.json").read_text())
    assert old["subjects"] == ids
    a2_saved = np.array(old["variants"]["A2_hidden_belief_with_edge"]["losses"])
    summary["A2_control_minus_archived"] = paired(np.array([p["A2"]["control"]["heldout_nll"] for p in subjects])-a2_saved)
    summary["after_caught_stay_count"] = int(logs["after_caught_stay"].sum())
    summary["n_responses"] = int(logs["after_caught_stay"].size)
    return dict(noise_sd_grid=NOISE, cost_grid=COST, summary=summary, subjects=subjects)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    build()
    data = engine.load_data()
    assert data.obs.shape == (30,15,100)
    start = time.monotonic()
    jobs = [(i, s, data.obs[i], data.paddle[i], data.width[i]) for i,s in enumerate(data.ids)
            if not (args.resume and (WORK/f"{i:02d}.json").exists() and (WORK/f"{i:02d}.npz").exists())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i in pool.map(fit_subject, jobs):
            print(f"Completed participant {i+1}/30", flush=True)
    result = aggregate(data.ids)
    result["final_invocation_seconds"] = time.monotonic()-start
    result["participants_fitted_in_final_invocation"] = len(jobs)
    (HERE/"results.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
