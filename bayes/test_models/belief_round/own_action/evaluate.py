"""Five-fold test of action-contaminated memory using the original circular observer."""
import os
import sys
from pathlib import Path
import ctypes
import json
import subprocess
import tempfile
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
AUTHOR = BAYES / "test_models/visible_target/author_gain"
# Load by explicit path so re-running from this directory cannot import this file as evaluate.
import importlib.util
spec = importlib.util.spec_from_file_location("author_gain", AUTHOR / "evaluate.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
e.WORK = WORK
e.engine.BUILD_DIR = WORK
for k in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[k] = str(WORK)
tempfile.tempdir = str(WORK)
import numpy as np
from scipy.stats import ttest_1samp

SD = (2,3,5,8,12,17,25,32,40,60,90)
R = (0,.25,.5,.75,1)
ARMS = ("orthodox_faithful", "action_only", "faithful_recenter", "joint", "literal_faithful", "literal_free")
UNIT, FREE = "unit_two_widths", "one_gain_two_widths"

@lru_cache(None)
def native():
    src = BAYES / "test_models/action_memory/learner.cpp"
    lib = WORK / "memory.dylib"
    if not lib.exists() or max(p.stat().st_mtime for p in (src, BAYES/"core/learner.hpp", BAYES/"core/fft360.hpp")) > lib.stat().st_mtime:
        subprocess.run([*e.engine.COMPILE, "-fno-access-control", "-I", str(BAYES/"core"),
                        str(src), "-o", str(lib)], check=True)
    f = ctypes.CDLL(str(lib)).action_memory
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f.argtypes = [arr, arr, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, arr]
    f.restype = ctypes.c_int
    return f

def aims(obs, paddle, sd, r):
    out = np.empty(obs.shape)
    failed = native()(np.ascontiguousarray(obs), np.ascontiguousarray(paddle), obs.size // obs.shape[-1],
                      obs.shape[-1], sd, 15., r, out)
    if failed:
        raise ValueError(f"Observer normalization failed on row {failed}")
    return out

@lru_cache(None)
def previous():
    return json.loads((AUTHOR / "observer_results.json").read_text())["subjects"]

def fit_pair(rows, init, old):
    # All seeds come exclusively from training fits or fixed starts. Retain exact nested solutions.
    u0, f0 = (np.array(old[key]["theta"]) if old else init for key in (UNIT, FREE))
    unit = e.optimize(rows, UNIT, [u0, e.make(1,1,5,30,.3)], [u0, init])
    free = e.optimize(rows, FREE, [f0, unit, e.make(.55,.55,5,30,.3)], [f0, unit, init])
    return ((e.score(rows, unit)[0], unit), (e.score(rows, free)[0], free))

def subject(s):
    data, archived = e.inputs()
    obs, paddle = data.obs[s], data.paddle[s]
    @lru_cache(None)
    def locations(sd,r):
        return aims(obs,paddle,sd,r)
    reports = []
    val = {kind + "_" + a: np.empty((15,99)) for a in ARMS for kind in ("ll","belief","landing","orthbelief")}
    for f,old in enumerate(archived[s]["folds"]):
        test = np.arange(15) % 5 == f
        assert np.flatnonzero(test).tolist() == old["test_blocks"]
        gate = old["params"]
        init = e.initial(gate)
        old_prof = {x["sd"]: x for x in previous()[s]["folds"][f]["training_profile"]}
        profile, best = [], {}
        for sd in dict.fromkeys([*SD,old["noise_sd"]]):
            for r in R:
                feat = e.features(obs,paddle,locations(sd,r),gate)
                train = np.ascontiguousarray(feat[~test].reshape(-1,4))
                # Audited historical training optima for the exactly identical orthodox arms.
                if r == 0 and sd in old_prof:
                    fits = [(old_prof[sd][key]["train_ll"], np.array(old_prof[sd][key]["theta"])) for key in (UNIT,FREE)]
                    assert all(abs(e.score(train,x)[0]-ll)<1e-7 for ll,x in fits)
                else:
                    fits = fit_pair(train, init, old_prof.get(sd))
                profile.append([sd,r,*[float(ll) for ll,x in fits]])
                for arm, (ll,x) in zip(ARMS, (fits[0],fits[1],fits[0],fits[1],fits[0],fits[1])):
                    if arm in ARMS[:2] and r != 0 or arm in ARMS[-2:] and r != 1:
                        continue
                    if arm not in best or ll > best[arm]["train_ll"] + 1e-9:
                        best[arm] = dict(sd=sd, r=r, theta=x.tolist(), train_ll=ll)
        for a,p in best.items():
            b = locations(p["sd"],p["r"])
            feat = e.features(obs[test],paddle[test],b[test],gate)
            ll = e.score(feat,np.array(p["theta"]))[2].reshape(3,99)
            val["ll_"+a][test] = ll
            val["belief_"+a][test] = b[test,:-1]
            val["orthbelief_"+a][test] = locations(p["sd"],0)[test,:-1]
            val["landing_"+a][test] = (paddle[test,:-1] + p["theta"][0] * feat[:,:,1]) % 360
            p["heldout_loss"] = float(-ll.mean())
        reports.append(dict(fold=f, test_blocks=old["test_blocks"], models=best, profile=profile))
    np.savez_compressed(WORK/f"person-{s}.npz",**val)
    e.save_json(WORK/f"person-{s}.json",dict(subject=data.ids[s], folds=reports))
    print("Participant",s+1,"complete",flush=True)

def paired(d):
    out = e.paired(d)
    out["p"] = float(ttest_1samp(d,0).pvalue) if np.std(d)>0 else 1.
    out["participant_gains"] = d.tolist()
    return out

def collect():
    data,_ = e.inputs()
    people = [json.loads((WORK/f"person-{i}.json").read_text()) for i in range(30)]
    vals = {}
    for i in range(30):
        with np.load(WORK/f"person-{i}.npz") as z:
            for k in z.files:
                vals.setdefault(k,[]).append(z[k])
    vals = {k:np.stack(v) for k,v in vals.items()}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**vals)
    comparisons = [("joint","action_only"),("faithful_recenter","action_only"),("literal_faithful","action_only"),
                   ("joint","faithful_recenter"),("faithful_recenter","orthodox_faithful"),("action_only","orthodox_faithful"),
                   ("literal_free","literal_faithful"),("joint","literal_free"),("literal_faithful","orthodox_faithful")]
    contrasts = {a+"_over_"+b:paired((vals["ll_"+a]-vals["ll_"+b]).mean((1,2))) for a,b in comparisons}
    summ = dict(subjects=people, responses=30*15*99, means={a:float(-vals["ll_"+a].mean()) for a in ARMS},contrasts=contrasts)
    e.save_json(HERE/"results.json",summ)
    print(summ["means"],contrasts["joint_over_action_only"],flush=True)

if __name__ == "__main__":
    import argparse
    par=argparse.ArgumentParser()
    par.add_argument("--workers",type=int,default=2)
    par.add_argument("--resume",action="store_true")
    args=par.parse_args()
    native()
    e.native()
    e.inputs()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(subject,[i for i in range(30) if not args.resume or not (WORK/f"person-{i}.json").exists()]))
    collect()
