"""Estimate two unrestricted changes and their common retention from pooled training blocks."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
BUILD=HERE/".work"
BUILD.mkdir(exist_ok=True)
os.environ["NUMBA_CACHE_DIR"]=str(BUILD)
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import erf,i0e
from scipy.stats import t,ttest_1samp

LIMIT=np.log(16.)
CAP=np.log(64.)
ARMS=("unity","one_trial","blind","dynamic")
RAD=np.pi/180


@njit
def exponents(sign,over,under,rho):
    shape=sign.shape
    seq=sign.reshape(-1,shape[-1])
    weight=np.empty(seq.shape)
    for b in range(seq.shape[0]):
        state=0.
        for j in range(seq.shape[1]):
            state=rho*state
            if seq[b,j]>0:
                state+=over
            elif seq[b,j]<0:
                state+=under
            weight[b,j]=np.exp(min(CAP,max(-CAP,state)))
    return weight.reshape(shape)


@njit
def screen_score(obs,end,sign,logstay,logmove,noise,kappa,over,under,rho):
    total=0.
    for s in range(obs.shape[0]):
        variance=noise[s]**2
        for b in range(obs.shape[1]):
            mean=obs[s,b,0]
            var=variance
            state=0.
            for j in range(obs.shape[2]):
                state*=rho
                if sign[s,b,j]>0:
                    state+=over
                elif sign[s,b,j]<0:
                    state+=under
                weight=np.exp(min(CAP,max(-CAP,state)))
                if j:
                    pred=var+225.
                    gain=pred/(pred+variance/weight)
                    mean+=gain*((obs[s,b,j]-mean+180.)%360.-180.)
                    var=(variance/weight)*gain
                movement=logmove[s,b,j]+kappa[s]*(np.cos(RAD*(end[s,b,j]-mean))-1.)
                stay=logstay[s,b,j]
                peak=max(stay,movement)
                total+=peak+np.log(np.exp(stay-peak)+np.exp(movement-peak))
    return -total/obs.size


def full_params(x,arm):
    if arm=="dynamic":
        return tuple(x)
    if arm=="one_trial":
        return x[0],x[1],0.
    if arm=="blind":
        return x[0],x[0],x[1]
    return 0.,0.,0.


def grouped_objective(data,archive,features,fold,train):
    n=len(data.ids)
    train=np.array(train)
    raw=data.obs[:n,train,:-1].copy(order="C")
    dest=data.paddle[:n,train,1:].copy(order="C")
    sign=features["sign"][:n,train].copy(order="C")
    sd=np.array([a["folds"][fold]["noise_sd"] for a in archive[:n]])
    params=[a["folds"][fold]["params"] for a in archive[:n]]
    scorers=[c.paper_scorer(data.obs[s,train],data.paddle[s,train],p) for s,p in enumerate(params)]
    kappa=np.array([c.move_kappa(p["move_sd_deg"]) for p in params])
    logstay=np.empty(raw.shape)
    logmove=np.empty(raw.shape)
    for s,p in enumerate(params):
        prev=data.paddle[s,train,:-1]
        prob=(1-p["p_stay_lapse"])*erf(abs(c.circ(raw[s],prev))/(np.sqrt(2)*p["sigma_resp"]))/erf(180/(np.sqrt(2)*p["sigma_resp"]))
        with np.errstate(divide="ignore"):
            logstay[s]=np.log1p(-prob)+3283*(np.cos(RAD*(dest[s]-prev))-1)-np.log(360*i0e(3283.))
            logmove[s]=np.log(prob)-np.log(360*i0e(kappa[s]))
    def smooth(par):
        return screen_score(raw,dest,sign,logstay,logmove,sd,kappa,*par)
    @lru_cache(None)
    def exact(par):
        wt=exponents(sign,*par)
        ll=0.
        for s in range(n):
            aim=c.trajectory(raw[s],sd[s],wt[s])
            ll+=scorers[s](aim).sum()
        return -ll/raw.size
    return smooth,exact


def optimize(arm,smooth,exact,nested=()):
    if arm=="unity":
        p=(0.,0.,0.)
        return p,exact(p),dict(smooth_parameters=p,smooth_nll=smooth(p),exact_calls=1)
    if arm=="dynamic":
        seeds=[(0.,0.,rho)for rho in (.05,.55,.9)]+list(nested)
        bounds=[(-LIMIT,LIMIT),(-LIMIT,LIMIT),(0.,1.)]
    elif arm=="one_trial":
        seeds=[(0.,0.),(.5,-.5),(-.5,.5)]
        bounds=[(-LIMIT,LIMIT)]*2
    else:
        seeds=[(0.,rho) for rho in (.05,.55,.9)]
        bounds=[(-LIMIT,LIMIT),(0.,1.)]
    screens=[]
    for seed in seeds:
        op=minimize(lambda x:smooth(full_params(x,arm)),seed,bounds=bounds,method="L-BFGS-B",options=dict(maxiter=150,ftol=1e-13,gtol=3e-8,eps=3e-6))
        screens.append((op.fun,tuple(op.x)))
    smooth_value,x=min(screens)
    candidates=[(exact(full_params(x,arm)),tuple(x))]
    for seed in seeds:
        candidates.append((exact(full_params(seed,arm)),tuple(seed)))
    val,start=min(candidates)
    # A free, data-centered simplex refines the non-smooth 0.1-degree core objective.
    simplex=np.tile(start,(len(start)+1,1))
    for i,(lo,hi) in enumerate(bounds):
        step=.028 if lo==0 else .052
        simplex[i+1,i]=simplex[i,i]-step if start[i]+step>hi else start[i]+step
    before=exact.cache_info().misses
    opt=minimize(lambda z:exact(full_params(tuple(z),arm)),start,bounds=bounds,method="Nelder-Mead",
                 options=dict(initial_simplex=simplex,maxiter=45,xatol=.0025,fatol=4e-8))
    if not opt.success:
        opt=minimize(lambda z:exact(full_params(tuple(z),arm)),opt.x,bounds=bounds,method="Nelder-Mead",
                     options=dict(initial_simplex=opt.final_simplex[0],maxiter=120,xatol=.0025,fatol=4e-8))
    if opt.fun<val:
        val,start=opt.fun,tuple(opt.x)
    return full_params(start,arm),float(val),dict(smooth_parameters=full_params(x,arm),smooth_nll=smooth_value,exact_refinement_gain=exact(full_params(x,arm))-val,
            exact_calls=exact.cache_info().misses-before,refinement_success=bool(opt.success))


def paired(x):
    mean=x.mean()
    se=x.std(ddof=1)/len(x)**.5
    half=t.ppf(.975,len(x)-1)*se
    return dict(mean=mean,ci95=[mean-half,mean+half],positive=int((x>1e-10).sum()),tied=int((abs(x)<=1e-10).sum()),negative=int((x< -1e-10).sum()),p=float(ttest_1samp(x,0).pvalue) if se else 1.)


def run_fold(f,data,archive,features):
    train,test=c.fold_masks(f)
    smooth,exact=grouped_objective(data,archive,features,f,train)
    opts={}
    diagnostics={}
    for arm in ARMS:
        nested=(opts["one_trial"],opts["blind"]) if arm=="dynamic" else ()
        par,val,audit=optimize(arm,smooth,exact,nested)
        opts[arm]=par
        rho=par[2]
        half=(float(np.log(.5)/np.log(rho)) if 0<rho<1 else 0. if rho==0 else None)
        diagnostics[arm]=dict(A=np.exp(par[0]),B=np.exp(par[1]),ratio=np.exp(par[0]-par[1]),rho=rho,
                              half_life_trials=half,train_nll=val,**audit)
    assert diagnostics["dynamic"]["train_nll"]<=min(diagnostics["blind"]["train_nll"],diagnostics["one_trial"]["train_nll"])+1e-12
    par=opts["dynamic"]
    opts["frozen_no_memory"]=(par[0],par[1],0.)
    scores={};max_archive=0.
    for arm,p in opts.items():
        sign=features["sign"][:,test].copy(order="C")
        beta=exponents(sign,*p)
        reports=[]
        for s in range(len(data.ids)):
            r=archive[s]["folds"][f]
            target=c.trajectory(data.obs[s,test,:-1],r["noise_sd"],beta[s])
            ll=c.paper_score(data.obs[s,test],data.paddle[s,test],target,r["params"])
            if arm=="unity":
                max_archive=max(max_archive,abs(ll.mean()+r["heldout_log_loss"]))
            reports.append(ll)
        scores[arm]=np.asarray(reports)
        if arm=="dynamic":
            scores["exponent"]=beta
            diagnostics[arm]["heldout_exponent_range"]=[beta.min(),beta.max()]
            diagnostics[arm]["n_heldout_at_cap"]=int(((beta<=1/64+1e-12)|(beta>=64-1e-12)).sum())
    return scores, dict(fold=f,test_blocks=np.flatnonzero(test).tolist(),fits=diagnostics,max_archive_error=max_archive,train_people=len(data.ids))


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--fold",type=int,choices=range(5))
    arg.add_argument("--collect",action="store_true")
    args=arg.parse_args()
    data,archive=c.inputs()
    features=c.features(data.obs,data.paddle,data.width)
    if not args.collect:
        folds=range(5) if args.fold is None else [args.fold]
        for f in folds:
            scores,details=run_fold(f,data,archive,features)
            np.savez_compressed(BUILD/f"fold{f}.npz",**scores)
            (BUILD/f"fold{f}.json").write_text(json.dumps(details,indent=1,allow_nan=False))
            print(f"Fold {f} completed",details["fits"]["dynamic"],flush=True)
    if args.collect or args.fold is None:
        collect(data)


def collect(data):
    saved={};folds=[]
    for f in range(5):
        tr,he=c.fold_masks(f)
        r=json.loads((BUILD/f"fold{f}.json").read_text())
        assert r["test_blocks"]==np.flatnonzero(he).tolist() and r["max_archive_error"]<1e-8
        folds.append(r)
        with np.load(BUILD/f"fold{f}.npz") as arr:
            for key in arr:
                saved.setdefault(key,np.zeros((len(data.ids),15,99)))[:,he,:]=arr[key]
    gains={}
    for a,b in (("dynamic","one_trial"),("dynamic","blind"),("dynamic","unity"),("dynamic","frozen_no_memory"),("one_trial","unity"),("blind","unity")):
        gains[a+"_over_"+b]=paired((saved[a]-saved[b]).mean(axis=(1,2)))
    summary=dict(loss={key:-v.mean() for key,v in saved.items() if key!="exponent"},gain=gains)
    (HERE/"pooled_results.json").write_text(json.dumps(dict(summary=summary,folds=folds),indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"pooled_heldout.npz",subjects=data.ids,**saved)
    print(summary)
if __name__=="__main__":
    main()
