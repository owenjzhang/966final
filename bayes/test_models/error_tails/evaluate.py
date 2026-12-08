"""Cross-validated beam shape with the authors' response layer."""
import ctypes
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
BAYES = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.update(dict.fromkeys(("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH",
                                 "JOBLIB_TEMP_FOLDER","MPLCONFIGDIR"), str(WORK)))
os.environ.update(dict.fromkeys(("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS",
                                 "VECLIB_MAXIMUM_THREADS","PYTHONDONTWRITEBYTECODE"), "1"))
import numpy as np
from scipy.special import gammainc
sys.path.insert(0, str(BAYES))
from core import engine
engine.BUILD_DIR = WORK
NAME = ("archived", "gaussian", "quartic", "selected")
FOLDS = np.arange(15) % 5
TOL = 1e-6
LIB = WORK/"learner.dylib"


def build():
    if not LIB.exists() or LIB.stat().st_mtime < max(p.stat().st_mtime for p in
            [HERE/"learner.cpp", *(BAYES/"core"/name for name in engine.SOURCES)]):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES/"core"),
                        "-o", str(LIB), str(HERE/"learner.cpp")], check=True)
    engine.library()


@lru_cache(None)
def native():
    lib = ctypes.CDLL(str(LIB))
    v = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i, d = ctypes.c_int, ctypes.c_double
    lib.histories.argtypes = [v,i,i,d,i,d,v,i,v,v,v]
    lib.histories.restype = i
    lib.fits.argtypes = [v,v,v,i,i,v,v]
    lib.fits.restype = None
    return lib


def scale(sd, p):
    return sd * math.sqrt(math.gamma(1/p)/math.gamma(3/p))


@lru_cache(64)
def rewards(sd, p):
    loc = engine.circ_diff(np.arange(3600)/10, 0)
    def cdf(x):
        return (1+np.sign(x)*gammainc(1/p, np.abs(x/scale(sd,p))**p))/2
    result = []
    for half, gain in ((30,20),(60,15)):
        lo, hi = loc-half, loc+half
        mass = cdf(np.minimum(hi,180)) - cdf(np.maximum(lo,-180))
        mask = lo < -180
        mass[mask] += cdf(180) - cdf(lo[mask]+360)
        mask = hi > 180
        mass[mask] += cdf(hi[mask]-360) - cdf(-180)
        result.append(gain*mass-10)
    return np.ascontiguousarray(result)


def history(obs, sd, p, diagnostic=False):
    obs = np.ascontiguousarray(obs, dtype=float)
    result = [np.empty_like(obs) for _ in range(3)]
    r = rewards(sd,p) if p!=2 else np.empty(0)
    code = native().histories(obs, *obs.shape, sd, p, scale(sd,p), r, diagnostic, *result)
    if code:
        raise ArithmeticError(f"Invalid filter state at row {code-1}, SD {sd}, shape {p}")
    return result


def logtrials(obs,paddle,ideal,theta,blocks):
    return np.stack([engine.block_log_likelihood(obs[b],paddle[b],ideal[b],theta) for b in blocks])


def fit(job):
    sid, obs, paddle, archived = job
    frozen = []
    for f, row in enumerate(archived["folds"]):
        assert row["test_blocks"] == np.flatnonzero(FOLDS==f).tolist()
        sd = row["noise_sd"]
        theta = list(row["params"][k] for k in engine.PARAM_NAMES)
        ideal = history(obs,sd,2)[0]
        ll = logtrials(obs,paddle,ideal,theta,np.flatnonzero(FOLDS!=f)).sum()
        assert abs(ll-row["train_log_likelihood"]) < 1e-5
        frozen.append((float(ll), sd, 2, theta, True))

    models = {}
    for p in (2,4):
        @lru_cache(None)
        def profile(sd):
            ideal = history(obs,sd,p)[0]
            ll, theta = np.empty(5), np.empty((5,3))
            native().fits(obs,paddle,ideal,*obs.shape,ll,theta)
            return ll, theta
        fits = []
        for f in range(5):
            best = frozen[f] if p==2 else None
            points = set()
            def try_sds(sds):
                nonlocal best
                for sd in sds:
                    sd = float(sd)
                    if sd in points:
                        continue
                    points.add(sd)
                    ll, theta = profile(sd)
                    if best is None or ll[f]>best[0]+TOL:
                        best = (float(ll[f]), sd, p, theta[f].tolist(), False)
            try_sds([frozen[f][1], *engine.NOISE_SDS])
            # Re-bisect both sides of the current maximizing point in log SD.
            for j in range(12):
                ordered = sorted(points)
                idx = ordered.index(best[1])
                near = ordered[max(0,idx-1):idx] + ordered[idx+1:idx+2]
                candidates = [math.sqrt(sd*best[1]) for sd in near
                              if abs(math.log(sd/best[1])) > .0049]
                if not candidates:
                    break
                try_sds(candidates)
            fits.append(best)
        models[p] = fits
        profile.cache_clear()

    logs = {k: np.empty((15,99)) for k in NAME}
    diagnostic = {k: np.full((15,99), np.nan) for k in
                  ("z","gaussian_signed_shift","quartic_signed_shift","quartic_common_logp")}
    rows = []
    for f in range(5):
        test = np.flatnonzero(FOLDS==f)
        selected = models[4][f] if models[4][f][0]>models[2][f][0]+TOL else models[2][f]
        fr = {"fold":f,"test_blocks":test.tolist()}
        for name, choice in zip(NAME,(frozen[f],models[2][f],models[4][f],selected)):
            ll,sd,p,theta,is_saved = choice
            ideal,width,z = history(obs[test],sd,p, name=="archived")
            logs[name][test] = logtrials(obs[test],paddle[test],ideal,theta,range(len(test)))
            fr[name] = {"p":p,"sd":sd,"params":dict(zip(engine.PARAM_NAMES,theta)),
                        "saved_parameters":is_saved,"train_log_likelihood":ll,
                        "heldout_nll":float(-logs[name][test].mean())}
            if name=="archived":
                assert abs(fr[name]["heldout_nll"]-archived["folds"][f]["heldout_log_loss"]) < 1e-8
                quart = history(obs[test],sd,4)[0]
                diagnostic["z"][test] = z[:,:-1]
                for label, policy in (("gaussian",ideal),("quartic",quart)):
                    diagnostic[label+"_signed_shift"][test,1:] = (
                        engine.circ_diff(policy[:,1:-1],policy[:,:-2])*np.sign(z[:,1:-1]))
                diagnostic["quartic_common_logp"][test] = logtrials(
                    obs[test],paddle[test],quart,theta,range(len(test)))
        rows.append(fr)
    assert all(np.isfinite(a).all() for a in logs.values())
    np.savez_compressed(WORK/f"{sid:02d}.npz", **logs, **diagnostic)
    record = {"subject":archived["subject"],"folds":rows,
              "heldout_nll":{k:float(-v.mean()) for k,v in logs.items()}}
    (WORK/f"{sid:02d}.json").write_text(json.dumps(record,allow_nan=False))
    return sid


def paired(delta):
    rng=np.random.default_rng(966)
    delta=np.asarray(delta)
    boot=np.mean(rng.choice(delta,size=(20000,len(delta)),replace=True),axis=1)
    return dict(mean=float(delta.mean()),sem=float(delta.std(ddof=1)/np.sqrt(len(delta))),
                ci95=np.quantile(boot,[.025,.975]).tolist(),better=int((delta < -1e-9).sum()),
                tied=int((np.abs(delta)<=1e-9).sum()),worse=int((delta>1e-9).sum()))


def aggregate(ids):
    rows=[json.loads((WORK/f"{s:02d}.json").read_text()) for s in range(len(ids))]
    archives=[np.load(WORK/f"{s:02d}.npz") for s in range(len(ids))]
    arrays={k:np.stack([a[k] for a in archives]) for k in archives[0].files}
    for a in archives:
        a.close()
    np.savez_compressed(HERE/"heldout.npz", subjects=ids, **arrays)
    losses={k:np.array([r["heldout_nll"][k] for r in rows]) for k in NAME}
    summary = {"n_subjects":len(ids),"n_next_paddles":int(arrays["selected"].size),
               "heldout_nll":{k:float(v.mean()) for k,v in losses.items()},
               "differences":{a+"_minus_"+b:paired(losses[a]-losses[b]) for a,b in
                   (("selected","archived"),("selected","gaussian"),("quartic","archived"),
                    ("quartic","gaussian"),("gaussian","archived"))},
               "fold_shape_counts":{str(p):sum(f["selected"]["p"]==p for r in rows for f in r["folds"])
                                    for p in (2,4)},"diagnostic":{}}
    az=np.abs(arrays["z"])
    for name, mask in (("moderate",(az>=.5)&(az<1.5)),("large",az>=2)):
        person_counts=mask.sum(axis=(1,2))
        valid=person_counts>0
        def means(v):
            return np.where(mask,v,0.).sum(axis=(1,2))[valid]/person_counts[valid]
        gq=means(-arrays["quartic_common_logp"]+arrays["archived"])
        gshift,qshift=(means(arrays[k+"_signed_shift"]) for k in ("gaussian","quartic"))
        summary["diagnostic"][name]=dict(trials=int(mask.sum()),subjects=int(valid.sum()),
            gaussian_shift=float(gshift.mean()),quartic_shift=float(qshift.mean()),
            gaussian_nll=float(means(-arrays["archived"]).mean()),
            quartic_nll=float(means(-arrays["quartic_common_logp"]).mean()),
            paired_quartic_minus_gaussian_nll=paired(gq),signed_shift_delta=float((qshift-gshift).mean()))
    result=dict(summary=summary,subjects=rows)
    (HERE/"results.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=1),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    build()
    data=engine.load_data()
    saved=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    assert data.obs.shape==(30,15,100) and data.ids==[r["subject"] for r in saved]
    jobs=[(i,data.obs[i],data.paddle[i],saved[i]) for i in range(30)
          if not(args.resume and (WORK/f"{i:02d}.json").exists() and (WORK/f"{i:02d}.npz").exists())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i in pool.map(fit,jobs):
            print(f"Finished participant {i+1}/30",flush=True)
    aggregate(data.ids)
