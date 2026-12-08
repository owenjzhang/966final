"""Shared continuous likelihood power versus previous error size, with full cross-validation."""
import os
import sys
import json
from functools import lru_cache
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c

BOUND=np.log(16.)
MILES=np.array([0.,15.,30.,60.])
ARMS=("neutral","blind_constant","constant","blind_size","size")
DIMS={"blind_constant":1,"constant":2,"blind_size":2,"size":4}


def expand(theta,mode):
    # Row = original overshoot or undershoot. Columns = log beta at f=0 or f=1.
    q=np.asarray(theta)
    if mode=="neutral":return np.zeros((2,2))
    if mode=="size":return q.reshape(2,2)
    if mode=="blind_size":return np.tile(q,(2,1))
    if mode=="constant":return np.repeat(q[:,None],2,axis=1)
    return np.full((2,2),q[0])


def report(theta,mode):
    v=expand(theta,mode)
    f=MILES/(30+MILES)
    return {k:dict(intercept_log=v[j,0],intercept_power=np.exp(v[j,0]),slope_log=v[j,1]-v[j,0],
                   powers=np.exp(v[j,0]+(v[j,1]-v[j,0])*f).tolist(),
                   asymptote_power=np.exp(v[j,1])) for j,k in enumerate(("over","under"))}


class Rows:
    def __init__(self,data,archive,g,person,fold,blocks):
        idx=(person,blocks)
        sign=g["sign"][idx]
        over,under=sign>0,sign<0
        m=g["size"][idx]
        f=m/(m+30)
        self.cols=np.stack([over*(1-f),over*f,under*(1-f),under*f])
        self.obs=data.obs[idx]
        self.person=person
        self.blocks=blocks
        self.sd=archive[person]["folds"][fold]["noise_sd"]
        self.score=c.paper_scorer(self.obs,data.paddle[idx],archive[person]["folds"][fold]["params"])

    def score_theta(self,theta,exact):
        beta=np.exp(np.einsum("i,ijk->jk",theta,self.cols))
        aim=(c.trajectory if exact else c.kalman_trajectory)(self.obs,self.sd,beta)
        return self.score(aim)


class Fit:
    def __init__(self,rows):
        self.rows=rows
        self.full=lru_cache(maxsize=20000)(self.sum_ll)

    def sum_ll(self,theta,exact):
        return sum(row.score_theta(theta,exact).sum() for row in self.rows)

    def obj(self,theta,mode,exact):
        return -self.full(tuple(expand(theta,mode).ravel()),exact)

    def estimate(self,mode,seeds):
        if mode=="neutral":
            return self.record([],mode,0)
        n=DIMS[mode]
        bounds=[(-BOUND,BOUND)]*n
        seeds=[np.array(x,dtype=float) for x in seeds]
        seeds.append(np.zeros(n))
        # The smooth objective admits standard finite-difference optimization from independent starts.
        near=[]
        for x in seeds+[np.linspace(-.5,.5,n)]:
            opt=minimize(self.obj,x,args=(mode,False),method="L-BFGS-B",bounds=bounds,
                         options=dict(maxiter=100,ftol=1e-13,gtol=1e-5,eps=5e-5))
            near.append(opt.x)
        # Select and refine with the true reward-maximizing target / normalized circular response.
        # A full-dimensional initial simplex avoids degenerate search along a nested model.
        starts=seeds+near
        best=min(starts,key=lambda x:self.obj(x,mode,True)).copy()
        nev=0
        for radius in (.16,.045):
            simplex=np.tile(best,(n+1,1))
            for j in range(n):
                sign=1 if best[j]+radius<BOUND else -1
                simplex[j+1,j]+=sign*radius
            opt=minimize(self.obj,best,args=(mode,True),method="Nelder-Mead",bounds=bounds,
                         options=dict(initial_simplex=simplex,maxiter=120,xatol=.008,fatol=.008))
            nev+=opt.nfev
            if self.obj(opt.x,mode,True)<self.obj(best,mode,True):best=opt.x
        # Guard against a simplex that stops on a plateau near a worse investment in one endpoint.
        for radius in (.08,.04,.02):
            choices=[best]
            for j in range(n):
                for sign in (-1,1):
                    x=best.copy();x[j]=np.clip(x[j]+sign*radius,-BOUND,BOUND);choices.append(x)
            best=min(choices,key=lambda x:self.obj(x,mode,True))
        return self.record(best,mode,nev)

    def record(self,theta,mode,nev):
        return dict(theta=np.asarray(theta).tolist(),params=report(theta,mode),
                    exact_loglik=-self.obj(theta,mode,True),simplex_evaluations=int(nev))

    def all(self,extra_constant=None,extra_size=None):
        best={}
        for arm in ARMS:
            seeds=[]
            if arm in ("constant","blind_size"):
                seeds.append(np.repeat(best["blind_constant"]["theta"],2))
                if arm=="constant" and extra_constant is not None:seeds.append(extra_constant)
            if arm=="size":
                seeds.extend((expand(best["constant"]["theta"],"constant").ravel(),
                              expand(best["blind_size"]["theta"],"blind_size").ravel()))
                if extra_size is not None:seeds.append(extra_size)
            best[arm]=self.estimate(arm,seeds)
        assert best["size"]["exact_loglik"]>=max(best[k]["exact_loglik"] for k in ARMS[:-1])-1e-7
        return best


def reconcile_constants(fitter,best,reference):
    """Keep the better exact training solution from two independent optimizers."""
    for arm,keys in (("constant",("A","B")),("blind_constant",("C",))):
        params=np.log([reference[k] for k in keys])
        if np.max(abs(params))<=BOUND:
            rec=fitter.record(params,arm,0)
            if rec["exact_loglik"]>best[arm]["exact_loglik"]:
                rec["source"]="independent pooled_ab optimization"
                best[arm]=rec
    for arm in ("constant","blind_size"):
        pivot=best["blind_constant"]
        if pivot["exact_loglik"]>best[arm]["exact_loglik"]:
            best[arm]=fitter.record([pivot["theta"][0]]*2,arm,0)
    for arm in ("constant","blind_size"):
        if best[arm]["exact_loglik"]>best["size"]["exact_loglik"]:
            best["size"]=fitter.record(expand(best[arm]["theta"],arm).ravel(),"size",0)
    return best

def paired(x,mask):
    v=np.array([a[m].mean() for a,m in zip(x,mask) if m.any()])
    n=len(v);m=v.mean();se=v.std(ddof=1)/np.sqrt(n);rad=t.ppf(.975,n-1)*se
    return dict(n=n,count=int(mask.sum()),mean=m,se=se,ci95=[m-rad,m+rad],
                positive=int((v>0).sum()),p=float(2*t.sf(abs(m/se),n-1)) if se else 1.)


def summarize(scores,g,folds,full,profiles,subjects):
    summary={}
    sign=g["sign"]
    masks=dict(all=np.ones_like(sign,bool),over=sign>0,under=sign<0,trigger=sign!=0,unclassified=sign==0)
    summary["gains"]={a+"_over_"+b:{k:paired(scores[a]-scores[b],v) for k,v in masks.items()}
                      for a,b in (("size","neutral"),("size","constant"),("size","blind_size"),
                                  ("blind_size","neutral"),("constant","neutral"),
                                  ("blind_size","blind_constant"),("constant","blind_constant"))}
    summary["loss"]={k:-v.mean() for k,v in scores.items()}
    summary["counts"]={}
    for lab,sel in (("over",sign>0),("under",sign<0)):
        m=g["size"][sel]
        summary["counts"][lab]=dict(n=len(m),quantiles=np.quantile(m,[0,.25,.5,.75,.9,1]).tolist(),
                                    bands=np.histogram(m,[0,10,30,60,np.inf])[0].tolist())
    out=dict(summary=summary,folds=folds,full_data=full,full_data_fixed_median_slope_perturbation=profiles,
             distances=MILES.tolist(),log_power_bounds=[-BOUND,BOUND])
    (HERE/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=subjects,sign=sign,size_degrees=g["size"],**scores)


def main():
    data,archive=c.inputs()
    g=c.features(data.obs,data.paddle,data.width)
    scores={arm:np.empty_like(g["size"],dtype=float) for arm in ARMS}
    rows_all=[];folds=[]
    shared=HERE.parent/"pooled_ab"
    agreed=json.loads((shared/"cv.json").read_text())["folds"] if (shared/"cv.json").exists() else []
    tmp=HERE.parents[5]/"codex/966-final-bayes/update_size/free_ab_size"
    tmp.mkdir(parents=True,exist_ok=True)
    for f in range(5):
        tra,tes=c.fold_masks(f)
        train=np.flatnonzero(tra); test=np.flatnonzero(tes)
        rows=[Rows(data,archive,g,s,f,train) for s in range(len(data.ids))]
        held=[Rows(data,archive,g,s,f,test) for s in range(len(data.ids))]
        rows_all.extend(held)
        cache=tmp/f"fold-{f}.json"
        if "--resume" in sys.argv and cache.exists():best=json.loads(cache.read_text())
        else:
            best=Fit(rows).all()
            cache.write_text(json.dumps(best))
        if agreed:best=reconcile_constants(Fit(rows),best,agreed[f])
        for arm,fit in best.items():
            theta=expand(fit["theta"],arm).ravel()
            for row in held:scores[arm][row.person,test]=row.score_theta(theta,True)
        for s in range(len(data.ids)):
            assert abs(-scores["neutral"][s,test].mean()-archive[s]["folds"][f]["heldout_log_loss"])<1e-6
        print("fold",f,best["size"],flush=True)
        folds.append(dict(test_blocks=test.tolist(),fits=best))
    full_fit=Fit(rows_all)
    avg=np.mean([f["fits"]["size"]["theta"] for f in folds],axis=0)
    full=full_fit.all(extra_constant=np.mean([f["fits"]["constant"]["theta"] for f in folds],axis=0),extra_size=avg)
    if (shared/"descriptive.json").exists():
        full=reconcile_constants(full_fit,full,json.loads((shared/"descriptive.json").read_text()))
    th=np.asarray(full["size"]["theta"])
    profiles={}
    for j,lab in enumerate(("over","under")):
        sign=(g["sign"]==[1,-1][j])
        median=np.median(g["size"][sign]); pivot=median/(30+median)
        profiles[lab]=dict(median_deg=median,conditional_ll_changes={})
        for diff in (-.5,.5):
            q=th.copy()
            q[2*j]-=pivot*diff
            q[2*j+1]+=(1-pivot)*diff
            if np.all(abs(q)<=BOUND):
                profiles[lab]["conditional_ll_changes"][str(diff)]=-full_fit.obj(q,"size",True)-full["size"]["exact_loglik"]
    summarize(scores,g,folds,full,profiles,data.ids)
    print("full",full["size"],flush=True)


if __name__=="__main__":
    main()
