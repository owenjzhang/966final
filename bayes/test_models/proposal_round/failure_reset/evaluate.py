"""Participant-level blocked prediction of next paddle location."""
import argparse
import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
BAYES = HERE.parents[2]
sys.dont_write_bytecode = True
for name in ("TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH", "MPLCONFIGDIR"):
    os.environ[name] = str(WORK)
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.stats import t as student_t
sys.path.insert(0, str(BAYES))
from core import engine
engine.BUILD_DIR = WORK

LIB = WORK / "reset.dylib"
ARMS = ("loss", "angular", "independent")
MODELS = ("null", *ARMS, "transient")
SDS = (8., 13., 20., 30., 45., 60.)
AMPLITUDES = (.001, .01, .08, .35, .8)
FOLDS = np.arange(15) % 5
TOL = 1e-6


def build():
    includes = [HERE / "learner.cpp", *(BAYES / "core" / s for s in engine.SOURCES)]
    if not LIB.exists() or LIB.stat().st_mtime < max(p.stat().st_mtime for p in includes):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES/"core"),
                        "-o", str(LIB), str(HERE/"learner.cpp")], check=True)
    engine.library()


@lru_cache(None)
def native():
    lib = ctypes.CDLL(str(LIB))
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i, d = ctypes.c_int, ctypes.c_double
    lib.histories.argtypes = [vec, vec, vec, i, i, d, d, i, i, vec, vec]
    lib.histories.restype = i
    lib.fits.argtypes = [vec, vec, vec, i, i, vec, vec]
    lib.fits.restype = None
    return lib


def history(x,p,w,sd,amp,arm,transient=False):
    x,p,w = (np.ascontiguousarray(a, dtype=float) for a in (x,p,w))
    loc, post_reset = np.empty_like(x), np.empty_like(x)
    code = native().histories(x,p,w,*x.shape,sd,amp,ARMS.index(arm),transient,loc,post_reset)
    if code:
        raise ArithmeticError(f"Invalid filter at {code-1}")
    return loc, post_reset


def logtrials(x,p,i,theta):
    return np.stack([engine.block_log_likelihood(a,b,c,theta) for a,b,c in zip(x,p,i)])


def fit_subject(s, data, archived):
    x, p, w = (arr[s] for arr in (data.obs,data.paddle,data.width))
    defaults = []
    for f, row in enumerate(archived["folds"]):
        assert row["test_blocks"] == np.flatnonzero(FOLDS==f).tolist()
        theta = [row["params"][k] for k in engine.PARAM_NAMES]
        defaults.append((row["train_log_likelihood"], row["noise_sd"], 0., theta))
    chosen = {"null":defaults}
    for arm in ARMS:
        @lru_cache(None)
        def profile(sd,amp):
            loc = history(x,p,w,sd,amp,arm)[0]
            ll, th = np.empty(5), np.empty((5,3))
            native().fits(x,p,loc,*x.shape,ll,th)
            return ll, th
        fits = []
        for f, default in enumerate(defaults):
            best = default
            def consider(sd,amp):
                nonlocal best
                ll, th = profile(float(sd),float(amp))
                if ll[f] > best[0]+TOL:
                    best = (float(ll[f]),float(sd),float(amp),th[f].tolist())
            for sd in (*SDS, default[1]):
                for amp in AMPLITUDES:
                    consider(sd,amp)
            _, sd, amp, _ = best
            if amp>0:
                for factor in (.85,1,1.18):
                    for mult in (.5,1,2):
                        consider(np.clip(sd*factor,2,60), np.clip(amp*mult,.0001,1))
            fits.append(best)
        chosen[arm] = fits
        profile.cache_clear()
    chosen["transient"] = chosen["loss"]
    logs = {k:np.empty((15,99)) for k in MODELS}
    probs = np.empty((15,99))
    rows = []
    for f in range(5):
        blocks = np.flatnonzero(FOLDS==f)
        fold = dict(fold=f,test_blocks=blocks.tolist())
        for key in MODELS:
            ll,sd,h,theta = chosen[key][f]
            arm = key if key in ARMS else "loss"
            loc, reset = history(x[blocks],p[blocks],w[blocks],sd,h,arm,key=="transient")
            logs[key][blocks] = logtrials(x[blocks],p[blocks],loc,theta)
            if key=="loss":
                probs[blocks] = reset[:,:-1]
            fold[key] = dict(sd=sd,amplitude=h,params=dict(zip(engine.PARAM_NAMES,theta)),
                             heldout_nll=float(-logs[key][blocks].mean()))
            if key!="transient":
                fold[key]["train_log_likelihood"] = ll
            if key=="null":
                assert abs(fold[key]["heldout_nll"]-archived["folds"][f]["heldout_log_loss"])<1e-8
        rows.append(fold)
    assert all(np.isfinite(z).all() for z in (*logs.values(),probs))
    record = dict(subject=data.ids[s],heldout_nll={k:float(-z.mean()) for k,z in logs.items()},folds=rows)
    np.savez_compressed(WORK/f"{s:02}.npz",**logs,reset_p=probs)
    (WORK/f"{s:02}.json").write_text(json.dumps(record, allow_nan=False))


def paired(d):
    d = np.asarray(d)
    se = float(d.std(ddof=1)/np.sqrt(len(d)))
    m = float(d.mean())
    ci = float(student_t.ppf(.975,len(d)-1))*se
    return dict(mean=m,se=se,ci95=[m-ci,m+ci],better=int((d<-1e-9).sum()),
                tied=int((abs(d)<=1e-9).sum()),worse=int((d>1e-9).sum()),n=len(d))


def aggregate(data):
    records = [json.loads((WORK/f"{s:02}.json").read_text()) for s in range(30)]
    arrays = {}
    for s in range(30):
        with np.load(WORK/f"{s:02}.npz") as z:
            for k in z.files:
                arrays.setdefault(k,[]).append(z[k])
    arrays = {k:np.stack(v) for k,v in arrays.items()}
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**arrays)
    score = {k:-arrays[k].mean(axis=(1,2)) for k in MODELS}
    prior = json.loads((BAYES/"models/evidence_mult/results.json").read_text())["subjects"]
    assert [p["subject"] for p in prior]==data.ids
    score["archived_evidence_multiplier"] = np.array([p["heldout_log_loss"] for p in prior])
    delta = {f"loss_minus_{k}":paired(score["loss"]-v) for k,v in score.items() if k!="loss"}
    for k in ("angular","independent"):
        delta[k+"_minus_null"] = paired(score[k]-score["null"])
    edge = abs(engine.circ_diff(data.obs[:,:,:-1],data.paddle[:,:,:-1]))-data.width[:,:,:-1]/2
    hit = edge<0
    lag_one = np.zeros_like(hit)
    lag_two = lag_one.copy()
    lag_one[:,:,1:] = (~hit[:,:,:-1]) & hit[:,:,1:]
    lag_two[:,:,2:] = (~hit[:,:,:-2]) & hit[:,:,1:-1] & hit[:,:,2:]
    diag = {}
    for label,mask in dict(inside_five=(edge>=-5)&hit,outside_five=(edge<=5)&~hit,
                           far=abs(edge)>5,catch_after_miss=lag_one,
                           second_catch_after_miss=lag_two,miss=~hit).items():
        n = mask.sum(axis=(1,2))
        valid = n>0
        def means(arr):
            return (arr*mask).sum(axis=(1,2))[valid]/n[valid]
        diag[label] = dict(n_responses=int(mask.sum()),subjects=int(valid.sum()),
                           loss_posterior_reset_mean=float(means(arrays["reset_p"]).mean()),
                           differences={k:paired(means(arrays[k]-arrays["loss"])) for k in
                                        ("null","angular","transient")})
    summ = dict(n_responses=int(arrays["null"].size),heldout_nll={k:float(v.mean()) for k,v in score.items()},
                differences=delta,diagnostics=diag,
                positive_amplitude_folds={k:sum(f[k]["amplitude"]>0 for r in records for f in r["folds"]) for k in ARMS})
    assert abs(summ["heldout_nll"]["null"]-3.48538373699)<1e-10
    (HERE/"results.json").write_text(json.dumps(dict(summary=summ,subjects=records),indent=1,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in summ.items() if k!="diagnostics"},indent=1),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    build()
    data = engine.load_data()
    saved = json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    assert data.ids==[r["subject"] for r in saved] and data.obs.shape==(30,15,100)
    for s in range(30):
        if not (args.resume and all((WORK/f"{s:02}.{ext}").exists() for ext in ("json","npz"))):
            fit_subject(s,data,saved[s])
            print(f"Completed participant {s+1}/30",flush=True)
    aggregate(data)
