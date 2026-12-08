"""Fit the prespecified recursive, action-only and smooth encoding rules."""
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
BAYES = HERE.parents[2]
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
GRID = (2, 5, 9, 14, 20, 30, 45, 60)
AMPLITUDE = (0, 3, 6, 12)
ARMS = ("archived", "encoding", "transient", "smooth")
LIB = WORK / "encoding.dylib"


def build():
    deps = [HERE / "encoding.cpp", *(BAYES / "core" / f for f in engine.SOURCES)]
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


def distort(obs, paddle, width, a, smooth=False):
    d = engine.circ_diff(obs, paddle)
    edge = abs(d) - width/2
    side = np.tanh(edge/5) if smooth else np.where(edge < 0, -1., 1.)
    shift = np.sign(d)*a*side*np.maximum(0., 1.-abs(edge)/15.)
    return np.ascontiguousarray(np.where(shift == 0, obs, (obs+shift) % 360))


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
        saved.append((fold["train_log_likelihood"], 0, fold["noise_sd"],
                      [fold["params"][k] for k in engine.PARAM_NAMES]))

    @lru_cache(None)
    def encoded(a, smooth):
        return distort(obs, paddle, width, a, smooth)

    @lru_cache(None)
    def get_fit(mode, a, sd):
        aims = history(obs, encoded(a, mode == "smooth"), sd, mode == "transient")
        ll, params = np.empty(5), np.empty((5, 3))
        native().paper_fits(obs, paddle, aims, *obs.shape, ll, params)
        return ll, params

    def best_fold(f, mode):
        best = saved[f]
        def consider(a, sd):
            nonlocal best
            ll, params = get_fit(mode if a else "archived", a, sd)
            if ll[f] > best[0]+1e-6:
                best = (float(ll[f]), a, sd, params[f].tolist())
        for a in AMPLITUDE:
            for sd in (*GRID, saved[f][2]):
                consider(a, sd)
        for step in (.10, .04, .015):
            _, a, sd, _ = best
            for sign in (-1,1):
                consider(a, float(np.clip(sd*np.exp(sign*step), 2, 60)))
        return best

    shape = (15, 99)
    logs = {k: np.empty(shape) for k in (*ARMS, "transient_common")}
    ideals = {k: np.empty(shape) for k in ARMS[:2]}
    folds = []
    for f in range(5):
        records = {}
        test = np.flatnonzero(FOLD == f)
        for mode in logs:
            if mode == "archived":
                chosen = saved[f]
            elif mode == "transient_common":
                chosen = primary
            else:
                chosen = best_fold(f, mode)
            if mode == "encoding":
                primary = chosen
            ll, a, sd, par = chosen
            aim = history(obs[test], encoded(a, mode == "smooth")[test], sd, mode.startswith("transient"))
            if mode in ideals:
                ideals[mode][test] = aim[:, :-1]
            logs[mode][test] = np.stack([engine.block_log_likelihood(obs[b], paddle[b], aim[j], par)
                                         for j, b in enumerate(test)])
            loss = -float(logs[mode][test].mean())
            if mode == "archived":
                assert abs(loss-row["folds"][f]["heldout_log_loss"]) < 1e-8
            records[mode] = dict(amplitude=a, noise_sd=sd, response_params=dict(zip(engine.PARAM_NAMES, par)),
                                 heldout_nll=loss)
            if mode != "transient_common":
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
