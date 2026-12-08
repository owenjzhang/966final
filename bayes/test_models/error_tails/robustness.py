"""Post-hoc comparison with intended-amplitude-dependent single-width response."""
import evaluate as e
import ctypes
import json
import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e, i1e, ndtr

SIBLING=e.HERE.parent/"movement_precision"
LIB=e.WORK/"precision.dylib"
BOUNDS=[(0,np.log(60)),(.0001,.59),(np.log(.5),np.log(40)),(0,6.25)]


def build():
    e.build()
    source=SIBLING/"precision.cpp"
    if not LIB.exists() or LIB.stat().st_mtime<max(p.stat().st_mtime for p in (source,e.BAYES/"core/response.hpp")):
        subprocess.run([*e.engine.COMPILE,"-I",str(e.BAYES/"core"),"-o",str(LIB),str(source)],check=True)


@lru_cache(None)
def scorer():
    fn=ctypes.CDLL(str(LIB)).score
    v=np.ctypeslib.ndpointer(dtype=float,flags="C_CONTIGUOUS")
    fn.argtypes=[v,ctypes.c_int,v,ctypes.c_int,ctypes.c_int,v,v]
    fn.restype=ctypes.c_double
    return fn


def score(rows,x,strict):
    grad,lp=np.empty(6),np.empty(len(rows))
    ll=scorer()(rows,len(rows),np.r_[x,0.,0.],0,strict,grad,lp)
    return ll,grad[:4],lp


def independent(rows,x):
    # Newton inversion of I1/I0 for each circular SD, independent of the C++ table.
    sigma,lapse,s0,g=np.exp(x[0]),x[1],np.exp(x[2]),x[3]
    sd=np.sqrt(s0*s0+.04*g*rows[:,3])
    r=np.exp(-.5*np.deg2rad(sd)**2)
    kappa=r*(2-r*r)/(1-r*r)
    for _ in range(7):
        ratio=i1e(kappa)/i0e(kappa)
        kappa-=(ratio-r)/(1-ratio**2-ratio/kappa)
    assert np.max(abs(i1e(kappa)/i0e(kappa)-r))<1e-12
    pmove=(1-lapse)*(ndtr(rows[:,0]/sigma)-.5)/(ndtr(180/sigma)-.5)
    with np.errstate(divide="ignore"):
        move=np.log(pmove)+kappa*rows[:,2]-np.log(360*i0e(kappa))
    return np.logaddexp(rows[:,1]+np.log1p(-pmove),move)


def optimize(rows,x):
    def obj(z):
        ll,grad,_=score(rows,z,False)
        return -ll/len(rows),-grad/len(rows)
    result=minimize(obj,x,jac=True,method="L-BFGS-B",bounds=BOUNDS,
                    options=dict(ftol=1e-12,gtol=2e-7,maxiter=150,maxls=40))
    ll,_,_=score(rows,result.x,True)
    return ll,result.x


def fit(job):
    index,obs,paddle,primary,sibling=job
    def convert(theta,signal):
        return np.array([np.log(theta["sigma_resp"]),theta["p_stay_lapse"],
                         np.log(theta["s0_deg"] if signal else theta["move_sd_deg"]),
                         (theta["k"]/.2)**2 if signal else 0.])
    @lru_cache(180)
    def rows_at(p,sd):
        ideal=e.history(obs,sd,p)[0][:,:-1]
        actual,current=paddle[:,1:],paddle[:,:-1]
        circ=e.engine.circ_diff
        stay=3283*(np.cos(np.deg2rad(circ(actual,current)))-1)-np.log(360*i0e(3283))
        return np.stack((abs(circ(obs[:,:-1],current)),stay,
                         np.cos(np.deg2rad(circ(actual,ideal)))-1,circ(ideal,current)**2),axis=-1)
    reports=[]
    scores={name:np.empty((15,99)) for name in e.NAME}
    max_error=0.
    for f in range(5):
        signal=sibling["folds"][f]["signal"]
        frozen_sd=signal["noise_sd"]
        frozen_x=convert(signal["params"],True)
        test=e.FOLDS==f
        slice_rows=lambda p,sd,mask:np.ascontiguousarray(rows_at(p,sd)[mask].reshape(-1,4))
        assert signal["test_blocks"]==np.flatnonzero(test).tolist()
        train=score(slice_rows(2,frozen_sd,~test),frozen_x,True)[0]
        assert abs(train-signal["train_log_likelihood"])<1e-7
        frozen=(train,frozen_sd,2,frozen_x)
        best_by_p={}
        for p in (2,4):
            primary_fit=primary["folds"][f]["gaussian" if p==2 else "quartic"]
            inherited=convert(primary_fit["params"],False)
            sd_main=primary_fit["sd"]
            train=score(slice_rows(p,sd_main,~test),inherited,True)[0]
            assert abs(train-primary_fit["train_log_likelihood"])<1e-5
            best=frozen if p==2 else (train,sd_main,p,inherited)
            points=set()
            def attempt(sd,x,repeat=False):
                nonlocal best
                sd=float(sd)
                if sd in points and not repeat:
                    return
                points.add(sd)
                rows=slice_rows(p,sd,~test)
                ll0=score(rows,x,True)[0]
                ll,y=optimize(rows,x)
                if ll0>ll:
                    ll,y=ll0,x
                if ll>best[0]+e.TOL:
                    best=(ll,sd,p,y.copy())
            attempt(frozen_sd,frozen_x)
            attempt(sd_main,inherited,True)
            for sd in e.engine.NOISE_SDS:
                attempt(sd,best[3])
            for _ in range(12):
                ordered=sorted(points)
                j=ordered.index(best[1])
                neighbors=ordered[max(0,j-1):j]+ordered[j+1:j+2]
                steps=[math.sqrt(s*best[1]) for s in neighbors if abs(math.log(s/best[1]))>.0049]
                if not steps:
                    break
                for sd in steps:
                    attempt(sd,best[3])
            best_by_p[p]=best
        selected=best_by_p[4] if best_by_p[4][0]>best_by_p[2][0]+e.TOL else best_by_p[2]
        fr=dict(fold=f,test_blocks=np.flatnonzero(test).tolist())
        for name,(ll,sd,p,x) in zip(e.NAME,(frozen,best_by_p[2],best_by_p[4],selected)):
            rows=slice_rows(p,sd,test)
            lp=score(rows,x,True)[2]
            max_error=max(max_error,float(np.max(abs(independent(rows,x)-lp))))
            scores[name][test]=lp.reshape(3,99)
            fr[name]=dict(p=p,sd=sd,train_log_likelihood=ll,heldout_nll=float(-lp.mean()),
                          sigma_resp=np.exp(x[0]),p_stay_lapse=x[1],s0_deg=np.exp(x[2]),k=.2*np.sqrt(x[3]))
            if name=="archived":
                assert abs(-lp.mean()-signal["heldout_nll"])<1e-9
        assert fr["selected"]["train_log_likelihood"]+1.01e-6>=max(fr[k]["train_log_likelihood"] for k in e.NAME)
        reports.append(fr)
    assert max_error<1e-6
    result=dict(subject=primary["subject"],folds=reports,max_independent_trial_error=max_error,
                heldout_nll={k:float(-v.mean()) for k,v in scores.items()})
    (e.WORK/f"signal_{index:02d}.json").write_text(json.dumps(result,allow_nan=False))
    np.savez_compressed(e.WORK/f"signal_{index:02d}.npz",**scores)
    return index


def combine(ids):
    rows=[json.loads((e.WORK/f"signal_{s:02d}.json").read_text()) for s in range(len(ids))]
    archives=[np.load(e.WORK/f"signal_{s:02d}.npz") for s in range(len(ids))]
    logs={k:np.stack([a[k] for a in archives]) for k in e.NAME}
    for a in archives:
        a.close()
    assert all(a.shape==(30,15,99) and np.isfinite(a).all() for a in logs.values())
    np.savez_compressed(e.HERE/"robustness_heldout.npz",subjects=ids,**logs)
    losses={k:-v.mean(axis=(1,2)) for k,v in logs.items()}
    nquarts=[sum(f["selected"]["p"]==4 for f in r["folds"]) for r in rows]
    summary=dict(n_responses=44550,heldout_nll={k:float(v.mean()) for k,v in losses.items()},
                 differences={a+"_minus_"+b:e.paired(losses[a]-losses[b]) for a,b in
                 (("selected","gaussian"),("selected","archived"),("quartic","gaussian"),("gaussian","archived"))},
                 quartic_folds=int(sum(nquarts)),all_quartic=nquarts.count(5),all_gaussian=nquarts.count(0),
                 max_independent_trial_error=max(r["max_independent_trial_error"] for r in rows))
    (e.HERE/"robustness_results.json").write_text(json.dumps(
        dict(summary=summary,subjects=rows),indent=1,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=1),flush=True)


if __name__=="__main__":
    build()
    data=e.engine.load_data()
    primary=json.loads((e.HERE/"results.json").read_text())["subjects"]
    sibling=json.loads((SIBLING/"results.json").read_text())["subjects"]
    assert data.ids==[r["subject"] for r in primary]==[r["subject"] for r in sibling]
    jobs=[(i,data.obs[i],data.paddle[i],primary[i],sibling[i]) for i in range(len(data.ids))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i in pool.map(fit,jobs):
            print("Finished",i+1,"/ 30",flush=True)
    combine(data.ids)
