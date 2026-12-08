"""Five-fold fits of intended-amplitude-dependent circular scatter."""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for key in ("TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH", "JOBLIB_TEMP_FOLDER", "MPLCONFIGDIR"):
    os.environ[key] = str(WORK)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import ctypes
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e
from scipy.stats import t as student_t
BAYES = HERE.parents[1]
sys.path.insert(0, str(BAYES))
from core import engine
engine.BUILD_DIR = WORK
LIB = WORK/"precision.dylib"
ARCHIVE = BAYES/"models/constant_noise/results.json"
FOLDS = np.arange(15) % 5
ARMS = ("constant", "signal", "constant_mix", "signal_mix")
RANGE = [(0,np.log(60)),(.0001,.59),(np.log(.5),np.log(40)),(0,6.25),(0,.95),(0,np.log(8))]
AXIS = engine.NOISE_SD


def build():
    deps = [HERE/"precision.cpp", BAYES/"core/response.hpp"]
    if not LIB.exists() or LIB.stat().st_mtime < max(p.stat().st_mtime for p in deps):
        subprocess.run([*engine.COMPILE,"-I",str(BAYES/"core"),"-o",str(LIB),str(deps[0])],check=True)
    engine.library()


def scorer():
    native = ctypes.CDLL(str(LIB))
    ar = np.ctypeslib.ndpointer(dtype=float, flags="C_CONTIGUOUS")
    native.score.argtypes = [ar,ctypes.c_int,ar,ctypes.c_int,ctypes.c_int,ar,ar]
    native.score.restype = ctypes.c_double
    return native.score


def score(fn, rows, x, mixture, strict=False):
    grad, trial = np.empty(6), np.empty(len(rows))
    ll = fn(rows, len(rows), np.ascontiguousarray(x,dtype=float), mixture, strict, grad, trial)
    return ll, grad, trial


def make_rows(obs, paddle, sd):
    cond = np.zeros(obs.shape[-1],dtype=np.uint8)
    setting = engine.constant_noise(sd)
    ideal = np.array([engine.ideal_locations(b,cond,setting) for b in obs])
    current, actual = paddle[:,:-1], paddle[:,1:]
    miss = abs(engine.circ_diff(obs[:,:-1], current))
    delta = np.deg2rad(engine.circ_diff(actual,current))
    stay = 3283*(np.cos(delta)-1) - np.log(360*i0e(3283))
    e = np.deg2rad(engine.circ_diff(actual,ideal[:,:-1]))
    amp2 = engine.circ_diff(ideal[:,:-1],current)**2
    return np.stack((miss,stay,np.cos(e)-1,amp2),axis=-1), ideal


def fit_response(fn,rows,x,arm):
    mix = arm.endswith("mix")
    bounds = RANGE.copy()
    if not arm.startswith("signal"):
        bounds[3]=(0.,0.)
    if not mix:
        bounds[4:]=[(0.,0.),(0.,0.)]
    x0 = np.clip(x, *np.asarray(bounds).T)
    def objective(xx):
        ll, grad, _ = score(fn, rows, xx, mix)
        return -ll / len(rows), -grad / len(rows)
    result = minimize(objective,x0,jac=True,method="L-BFGS-B",bounds=bounds,
                      options=dict(ftol=1e-12,gtol=2e-7,maxiter=150,maxls=40))
    result_ll = -result.fun*len(rows)
    initial_ll = score(fn,rows,x0,mix)[0]
    return (result_ll,result.x) if result_ll >= initial_ll else (initial_ll,x0)


def public_params(x):
    return dict(sigma_resp=np.exp(x[0]),p_stay_lapse=x[1],s0_deg=np.exp(x[2]),
                k=.2*np.sqrt(x[3]),wide_share=x[4],wide_sd_ratio=np.exp(x[5]))


def search(fn, rows_at, fold, arm, parents):
    """Profile the learner on its coarse/full-range grid and then refine on its 1% lattice."""
    state = {}
    mix = arm.endswith("mix")
    def attempt(i,x):
        sd = AXIS.value(i)
        rows = rows_at(sd)[FOLDS!=fold].reshape(-1,4)
        ll, fitted = fit_response(fn,rows,x,arm)
        if i not in state or ll>state[i][0]:
            state[i] = (ll,fitted)
    for _,sd,x in parents:
        i = AXIS.index(sd)
        attempt(i,x)  # explicit nested candidate
        y=x.copy()
        if arm.startswith("signal") and y[3]==0:
            y[3]=.65
        if mix and y[4]==0:
            y[2]-=.45
            y[4:]=(.15,np.log(3.5))
        attempt(i,y)
        if mix:
            y=y.copy()
            y[2]-=.45
            y[4:]=(.6,np.log(4))
            attempt(i,y)
    def best():
        return max(state,key=lambda i:state[i][0])
    seed = state[best()][1]
    coarse = [AXIS.index(sd) for sd in AXIS.coarse()+[20.]]
    for i in coarse:
        if i not in state: attempt(i,seed)
    for h in (8,4,2,1):
        while True:
            start=best()
            for j in (max(0,start-h),min(AXIS.K,start+h)):
                if j not in state: attempt(j,state[start][1])
            if best()==start: break
    i = best()
    return state[i][0],AXIS.value(i),state[i][1]


def fit_subject(job):
    idx,obs,paddle,arch=job
    fn = scorer()
    cache = {}
    def rows_at(sd):
        if sd not in cache: cache[sd]=make_rows(obs,paddle,sd)[0]
        return cache[sd]
    report = []
    logs = {a:np.empty((15,99)) for a in (*ARMS,"rotated","baseline_amplitude","signal_mix_amplitude","signal_mix_width")}
    for fold,old in enumerate(arch["folds"]):
        test=FOLDS==fold
        assert np.flatnonzero(test).tolist()==old["test_blocks"]
        p=old["params"]; sd=old["noise_sd"]
        initial=np.array([np.log(p["sigma_resp"]),p["p_stay_lapse"],np.log(p["move_sd_deg"]),0.,0.,0.])
        fits={"constant":(old["train_log_likelihood"],sd,initial)}
        for arm in ARMS[1:]:
            parents=[fits["constant"]] if arm!="signal_mix" else [fits["signal"],fits["constant_mix"]]
            fits[arm]=search(fn,rows_at,fold,arm,parents)
        record={}
        for arm,(train,sd,x) in fits.items():
            rows=rows_at(sd)
            mixture=arm.endswith("mix")
            train_rows=rows[~test].reshape(-1,4)
            strict_train=score(fn,train_rows,x,mixture,True)[0]
            assert abs(strict_train-train)<.001, (idx,arm,fold,train,strict_train)
            held=rows[test].reshape(-1,4)
            exact=score(fn,held,x,mixture,True)[2]
            interp=score(fn,held,x,mixture)[2]
            error=np.max(abs(exact-interp))
            assert error<.0001
            logs[arm][test]=exact.reshape(3,99)
            record[arm]=dict(noise_sd=sd,params=public_params(x),train_log_likelihood=strict_train,
                             test_blocks=old["test_blocks"],heldout_nll=-float(exact.mean()),
                             max_abs_interpolation_error=error)
            if arm=="constant":
                assert abs(-exact.mean()-old["heldout_log_loss"])<1e-9
                logs["baseline_amplitude"][test]=np.sqrt(rows[test,:,3])
            if arm=="signal_mix":
                reassigned=[]
                for shift in (33,66):
                    rotated=rows[test].copy()
                    rotated[:,:,3]=np.roll(rotated[:,:,3],shift,axis=1)
                    reassigned.append(score(fn,rotated.reshape(-1,4),x,True,True)[2])
                logs["rotated"][test]=np.mean(reassigned,axis=0).reshape(3,99)
                logs["signal_mix_amplitude"][test]=np.sqrt(rows[test,:,3])
                logs["signal_mix_width"][test]=np.sqrt(np.exp(2*x[2])+.04*x[3]*rows[test,:,3])
        for a,b in (("signal","constant"),("constant_mix","constant"),("signal_mix","signal"),("signal_mix","constant_mix")):
            assert record[a]["train_log_likelihood"]>=record[b]["train_log_likelihood"]-.001
        report.append(record)
    np.savez_compressed(WORK/f"{idx:02d}.npz",**logs)
    (WORK/f"{idx:02d}.json").write_text(json.dumps(dict(subject=arch["subject"],folds=report),allow_nan=False))
    return idx


def paired(a):
    se=a.std(ddof=1)/np.sqrt(a.size); m=a.mean()
    return dict(mean=m,se=se,ci95=[m-student_t.ppf(.975,len(a)-1)*se,m+student_t.ppf(.975,len(a)-1)*se],
                positive=int((a>1e-10).sum()),tied=int((abs(a)<=1e-10).sum()),negative=int((a< -1e-10).sum()))


def combine(data):
    subjects=[json.loads((WORK/f"{i:02d}.json").read_text()) for i in range(len(data.ids))]
    sources=[np.load(WORK/f"{i:02d}.npz") for i in range(len(data.ids))]
    logs={k:np.stack([s[k] for s in sources]) for k in sources[0].files}
    for s in sources: s.close()
    assert data.ids==[s["subject"] for s in subjects]
    assert all(a.shape==(30,15,99) and np.isfinite(a).all() for a in logs.values())
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**logs)
    loss={a:-logs[a].mean(axis=(1,2)) for a in (*ARMS,"rotated")}
    summary=dict(n_responses=int(logs["constant"].size),loss={a:float(v.mean()) for a,v in loss.items()})
    summary["gain"]={a+"_over_"+b:paired(loss[b]-loss[a]) for a,b in
                     (("signal_mix","constant_mix"),("signal","constant"),("constant_mix","constant"),
                      ("signal_mix","constant"),("signal_mix","signal"),("signal_mix","rotated"))}
    summary["bands"]=[]
    for lo,hi in ((0,10),(10,30),(30,181)):
        mask=(logs["baseline_amplitude"]>=lo)&(logs["baseline_amplitude"]<hi)
        delta=logs["signal_mix"]-logs["constant_mix"]
        by_pid=(delta*mask).sum(axis=(1,2))/mask.sum(axis=(1,2))
        summary["bands"].append(dict(low=lo,high=hi,count=int(mask.sum()),gain=paired(by_pid),
                                     median_fitted_main_sd=float(np.median(logs["signal_mix_width"][mask]))))
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=subjects),indent=1,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--workers",type=int,default=3,choices=(1,2,3))
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    build()
    d=engine.load_data()
    baseline=json.loads(ARCHIVE.read_text())["subjects"]
    assert d.ids==[s["subject"] for s in baseline]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(fit_subject,(i,d.obs[i],d.paddle[i],r)) for i,r in enumerate(baseline)
                 if not (args.resume and (WORK/f"{i:02d}.json").exists() and (WORK/f"{i:02d}.npz").exists())]
        for f in as_completed(futures): print("Finished participant",f.result()+1,flush=True)
    print(json.dumps(combine(d),indent=1))
