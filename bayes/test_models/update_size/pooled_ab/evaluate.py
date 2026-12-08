"""Positive continuous A/B exponents, pooled across participants with common training folds."""
from functools import lru_cache
from pathlib import Path
from itertools import product
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erf
from scipy.stats import t, ttest_1samp
from scipy.interpolate import RectBivariateSpline

BOUND=4.0   # log2(16)
IDS=np.arange(30)
UNIT=np.zeros(2)

class Objective:
    def __init__(self,fold,test=False):
        self.rows=[]
        self.cache={}
        data,archive=c.inputs()
        for s in IDS:
            group=[]
            for f in (range(5) if fold is None else [fold]):
                tr,te=c.fold_masks(f)
                take=te if test or fold is None else tr
                o=data.obs[s,take]
                p=data.paddle[s,take]
                w=data.width[s,take]
                sign=c.features(o,p,w)["sign"]
                old=archive[s]["folds"][f]
                group.append((o,sign,old["noise_sd"],c.paper_scorer(o,p,old["params"]),take))
            self.rows.append(group)

    def evaluate(self,xy,approx=False,whole=False):
        xy=tuple(map(float,np.atleast_1d(xy)))
        if len(xy)==1:
            xy=xy*2
        key=(xy,approx)
        if not whole and key in self.cache:
            return self.cache[key]
        fn=c.kalman_trajectory if approx else c.trajectory
        a,b=2.**np.asarray(xy)
        out=np.full((30,15,99),np.nan) if whole else np.zeros(30)
        for s,group in enumerate(self.rows):
            for obs,sign,sd,score,blocks in group:
                beta=np.where(sign>0,a,np.where(sign<0,b,1.))
                logd=score(fn(obs,sd,beta))
                if whole:
                    out[s,blocks]=logd
                else:
                    out[s]+=logd.sum()
        if not whole:
            self.cache[key]=out
        return out

def best(points,loss):
    return np.array(min(points,key=loss))

def solve(obj,weights=None,around=None):
    weights=np.ones(30) if weights is None else weights
    def cost(x,approx=False):
        if np.max(np.abs(x))>BOUND:
            return 1e25
        return -float(weights @ obj.evaluate(x,approx))
    if around is None:
        smooth=minimize(lambda x:cost(x,True),[0.,0.],method="L-BFGS-B",
                        bounds=[(-BOUND,BOUND)]*2,options=dict(ftol=1e-12,eps=.0005)).x
        c0=minimize_scalar(lambda x:cost([x],True),bounds=(-BOUND,BOUND),method="bounded").x
        def line(x): return cost([x])
        scalar=minimize_scalar(line,bounds=(max(-BOUND,c0-1),min(BOUND,c0+1)),method="bounded",
                               options=dict(xatol=.0007))
        common=float(best([0.,c0,scalar.x],line))
        centers=[smooth,np.repeat(common,2),UNIT]
    else:
        common=None
        centers=[np.array(around)]
    def refine(start,step):
        initial=np.stack([start,start+[step,0.],start+[0.,step]])
        res=minimize(cost,start,method="Nelder-Mead",bounds=[(-BOUND,BOUND)]*2,
                     options=dict(initial_simplex=initial,xatol=.001,fatol=.001,maxiter=85))
        return res.x
    seed=best(centers,cost)
    if around is None:
        pts=[refine(seed,.19),refine(seed,-.23)]
    else:
        pts=[refine(seed,.11)]
    optimum=best([*centers,*pts],cost)
    # Probe eight surrounding directions at both a moderate and a small radius.
    for radius in (.11,.035):
        checks=[optimum+radius*np.array(d) for d in product((-1,0,1),repeat=2)]
        pick=best(checks,cost)
        if cost(pick)<cost(optimum):
            optimum=best([pick,refine(pick,radius)],cost)
    return dict(log2=optimum.tolist(),A=2.**optimum[0],B=2.**optimum[1],ratio=2.**(optimum[0]-optimum[1]),
                C=None if common is None else 2.**common, log_likelihood=-cost(optimum),
                common_ll=None if common is None else -cost([common]),unity_ll=-cost(UNIT),
                distinct_exact_evaluations=sum(not k[1] for k in obj.cache))

def paired(d):
    v=d.mean(axis=(1,2)); m=v.mean(); se=v.std(ddof=1)/np.sqrt(len(v)); h=t.ppf(.975,29)*se
    return dict(mean=m,sem=se,ci95=[m-h,m+h],p=ttest_1samp(v,0).pvalue,
                wins=int((v>1e-10).sum()),losses=int((v< -1e-10).sum()))

def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def fit():
    all_data=Objective(None)
    desc=solve(all_data)
    write("descriptive.json",desc)
    print("descriptive",desc,flush=True)
    data,_=c.inputs()
    trials={n:np.full((30,15,99),np.nan) for n in ("ab","shared","unity")}
    folds=[]
    for f in range(5):
        obj=Objective(f)
        r=solve(obj)
        folds.append(r)
        print("fold",f,r,flush=True)
        test=Objective(f,test=True)
        _,te=c.fold_masks(f)
        for key,xy in (("ab",r["log2"]),("shared",[np.log2(r["C"])]),("unity",UNIT)):
            trials[key][:,te]=test.evaluate(xy,whole=True)[:,te]
    assert all(np.isfinite(d).all() for d in trials.values())
    metrics={name:paired(trials[a]-trials[b]) for name,a,b in (
        ("ab_vs_shared","ab","shared"),("ab_vs_unity","ab","unity"),("shared_vs_unity","shared","unity"))}
    write("cv.json",dict(folds=folds,loss={k:-v.mean() for k,v in trials.items()},paired=metrics))
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**trials)
    print("CV",metrics,flush=True)

if __name__=="__main__":
    fit()
