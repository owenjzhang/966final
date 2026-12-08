"""Fit the post-hoc tolerance compression models."""
import ctypes
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
BAYES = HERE.parents[3]
sys.dont_write_bytecode = True
os.environ.update(dict.fromkeys(("TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH",
                                "MPLCONFIGDIR"), str(WORK)))
os.environ.update(dict.fromkeys(("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                                "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE"), "1"))
import numpy as np
sys.path.insert(0, str(BAYES))
from core import engine
engine.BUILD_DIR = WORK
FOLD = np.arange(15) % 5
GRID = tuple(float(sd) for sd in engine.NOISE_SDS)
ALPHAS = (1., .75, .5, .25, 0.)
ARMS = ("archived", "durable", "transient")
LIB = WORK / "encoding.dylib"


def build():
    deps = [HERE.parent / "encoding.cpp", *(BAYES / "core" / f for f in engine.SOURCES)]
    if not LIB.exists() or LIB.stat().st_mtime < max(p.stat().st_mtime for p in deps):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES / "core"),
                        "-o", str(LIB), str(deps[0])], check=True)
    engine.library()


@lru_cache(None)
def native():
    lib = ctypes.CDLL(str(LIB))
    v = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i, d = ctypes.c_int, ctypes.c_double
    lib.histories.argtypes = [v, v, i, i, d, i, v]
    lib.histories.restype = None
    lib.paper_fits.argtypes = [v, v, v, i, i, v, v]
    lib.paper_fits.restype = None
    return lib


def compress(obs, paddle, width, alpha):
    if alpha == 1:
        return obs
    e = engine.circ_diff(obs, paddle)
    return np.ascontiguousarray((obs-(1-alpha)*np.clip(e, -width/2, width/2)) % 360)


def history(obs, encoded, sd, transient):
    aim = np.empty_like(obs)
    native().histories(obs, encoded, *obs.shape, sd, transient, aim)
    assert np.isfinite(aim).all()
    return aim


def fit_person(i):
    data = engine.load_data()
    row = json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"][i]
    assert row["subject"] == data.ids[i]
    obs, paddle, width = (a[i] for a in (data.obs, data.paddle, data.width))
    saved = []
    for f, fold in enumerate(row["folds"]):
        assert fold["test_blocks"] == np.flatnonzero(FOLD == f).tolist()
        saved.append((fold["train_log_likelihood"], 1., fold["noise_sd"],
                      [fold["params"][k] for k in engine.PARAM_NAMES]))

    @lru_cache(None)
    def encoded(a):
        return compress(obs, paddle, width, a)

    @lru_cache(None)
    def get_fit(mode, a, sd):
        aims = history(obs, encoded(a), sd, mode == "transient")
        ll, params = np.empty(5), np.empty((5, 3))
        native().paper_fits(obs, paddle, aims, *obs.shape, ll, params)
        return ll, params

    def best_fold(f, mode):
        per_alpha = []
        for a in ALPHAS:
            best = saved[f] if a == 1 else None
            def consider(sd):
                nonlocal best
                ll, params = get_fit(mode if a != 1 else "archived", a, sd)
                if best is None or ll[f] > best[0]+1e-6:
                    best = (float(ll[f]), a, sd, params[f].tolist())
            for sd in (*GRID, saved[f][2]):
                consider(sd)
            per_alpha.append(best)
        refined = []
        for best in sorted(per_alpha, key=lambda r:-r[0])[:2]:
            a = best[1]
            for step in (.09, .04, .015, .006):
                sd = best[2]
                for sign in (-1,1):
                    consider(float(np.clip(sd*np.exp(sign*step), 2, 60)))
            refined.append(best)
        return max(refined, key=lambda r:r[0])

    shape = (15, 99)
    logs = {k: np.empty(shape) for k in (*ARMS, "transient_common", "previous_only")}
    ideals = {k: np.empty(shape) for k in ARMS[:2]}
    folds = []
    for f in range(5):
        records = {}
        test = np.flatnonzero(FOLD == f)
        for mode in logs:
            if mode == "archived":
                chosen = saved[f]
            elif mode in ("transient_common", "previous_only"):
                chosen = primary
            else:
                chosen = best_fold(f, mode)
            if mode == "durable":
                primary = chosen
            ll, a, sd, par = chosen
            aim = history(obs[test], encoded(a)[test], sd, mode.startswith("transient"))
            if mode == "previous_only":
                z = encoded(a)
                for j, b in enumerate(test):
                    for t in range(obs.shape[1]-1):
                        x = obs[b,:t+1].copy()
                        x[max(0,t-1):] = z[b,max(0,t-1):t+1]
                        aim[j,t] = engine.ideal_locations(x,np.zeros(t+1,np.uint8),engine.constant_noise(sd))[-1]
            if mode in ideals:
                ideals[mode][test] = aim[:, :-1]
            logs[mode][test] = np.stack([engine.block_log_likelihood(obs[b], paddle[b], aim[j], par)
                                         for j, b in enumerate(test)])
            loss = -float(logs[mode][test].mean())
            if mode == "archived":
                assert abs(loss-row["folds"][f]["heldout_log_loss"]) < 1e-8
            records[mode] = dict(alpha=a, noise_sd=sd, response_params=dict(zip(engine.PARAM_NAMES, par)),
                                 heldout_nll=loss)
            if mode in ARMS:
                records[mode]["train_log_likelihood"] = ll
        folds.append(dict(fold=f, test_blocks=test.tolist(), models=records))
    np.savez_compressed(WORK/f"{i:02}.npz", **logs, **{k+"_aim":v for k,v in ideals.items()})
    record = dict(subject=data.ids[i], folds=folds,
                  heldout_nll={k:-float(v.mean()) for k,v in logs.items()})
    (WORK/f"{i:02}.json").write_text(json.dumps(record, allow_nan=False))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    build()
    if args.person is not None:
        fit_person(args.person)
    else:
        for i in range(30):
            if not (args.resume and (WORK/f"{i:02}.json").exists()):
                subprocess.run([sys.executable, __file__, "--person", str(i)], check=True)
            print(f"Completed participant {i+1}/30", flush=True)
        from report import aggregate
        aggregate()


if __name__ == "__main__":
    main()
