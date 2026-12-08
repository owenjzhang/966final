"""Audit every individual's size fit against dispersed exact starts on its own training data."""
import csv
import json
import sys
from pathlib import Path

from scipy.optimize import minimize
from scipy.stats import qmc
from fit import HERE,WORK,table
from evaluate import Fit,Rows,ARMS,BOUND,expand,report,paired,c,np


def audit(rows,old):
    opt=Fit(rows)
    point=np.array(old["theta"])
    def fun(x):return opt.obj(x,"size",True)
    ref=fun(point)
    u=qmc.Sobol(4,scramble=True,seed=72921).random_base2(5)
    candidates=[point,*((2*u-1)*BOUND),*np.clip(point+(2*u-1)*.5,-BOUND,BOUND)]
    ordered=sorted(candidates,key=fun)
    starts=[ordered[0],next(x for x in ordered if max(abs(x-ordered[0]))>.6)]
    best=point.copy()
    for start in starts:
        corners=np.tile(start,(5,1));rad=.35
        for j in range(4):corners[j+1,j]+=rad if start[j]+rad<=BOUND else -rad
        res=minimize(fun,start,method="Nelder-Mead",bounds=[(-BOUND,BOUND)]*4,
                     options=dict(initial_simplex=corners,xatol=.006,fatol=.005,maxiter=90))
        if res.fun<fun(best):best=res.x
    out=opt.record(best,"size",old["simplex_evaluations"])
    out.update(audit_extra_gain=ref-fun(best),audit_max_abs_log_endpoint_change=float(max(abs(point-best))))
    return out


def identify(rows,best):
    # An unobserved class has no fitted effect. One observed severity identifies a
    # single power only; use that constant to avoid arbitrary test extrapolation.
    for j in (0,1):
        blocks=[r.cols[2*j+1][(r.cols[2*j]+r.cols[2*j+1])>0] for r in rows]
        f=np.unique(np.round(np.concatenate(blocks),12))
        if len(f)>1:
            continue
        for arm in ("size","constant"):
            vals=np.array(best[arm]["theta"])
            if arm=="constant":
                if not len(f):vals[j]=0.
            else:
                u,v=vals[2*j:2*j+2]
                vals[2*j:2*j+2]=(u*(1-f[0])+v*f[0]) if len(f) else 0.
            best[arm]["theta"]=vals.tolist()
            best[arm]["params"]=report(vals,arm)
            best[arm]["weak_class_default"]=dict(group=("over","under")[j],distinct_severities=len(f))

def main():
    data,arc=c.inputs()
    g=c.features(data.obs,data.paddle,data.width)
    blob=json.loads((HERE/"results.json").read_text())
    records=blob["subjects"];scores={}
    with np.load(HERE/"heldout.npz") as z:
        scores={arm:z[arm] for arm in ARMS}
    for s,rec in enumerate(records):
        cache=WORK/f"audit-{s:02d}.json"
        old=json.loads((WORK/f"person-{s:02d}.json").read_text())
        cached=json.loads(cache.read_text()) if "--resume" in sys.argv and cache.exists() else {}
        rows_all=[]
        for f,fold in enumerate(rec["folds"]):
            train,test=map(np.flatnonzero,c.fold_masks(f))
            tr=Rows(data,arc,g,s,f,train);te=Rows(data,arc,g,s,f,test)
            rows_all.append(te)
            if str(f) not in cached:cached[str(f)]=audit([tr],old["folds"][f]["fits"]["size"])
            fit=cached[str(f)]
            fold["fits"]["size"]=fit
            assert fit["exact_loglik"]>=max(fold["fits"][arm]["exact_loglik"] for arm in ARMS[:-1])-1e-7
            identify([tr],fold["fits"])
            for arm in ("size","constant"):
                scores[arm][s,test]=te.score_theta(expand(fold["fits"][arm]["theta"],arm).ravel(),True)
        if "all" not in cached:cached["all"]=audit(rows_all,old["descriptive"]["fits"]["size"])
        rec["descriptive"]["fits"]["size"]=cached["all"]
        identify(rows_all,rec["descriptive"]["fits"])
        rec["loss"]={arm:-scores[arm][s].mean() for arm in ARMS}
        cache.write_text(json.dumps(cached,allow_nan=False))
        print(s+1,flush=True)
    summary=dict(loss={arm:-v.mean() for arm,v in scores.items()},gain={})
    masks=dict(all=np.ones_like(g["sign"],bool),over=g["sign"]>0,under=g["sign"]<0,trigger=g["sign"]!=0,
               unclassified=g["sign"]==0)
    for a,b in (("size","constant"),("size","blind_size"),("size","neutral"),("blind_size","neutral"),
                ("constant","neutral"),("size","blind_constant")):
        summary["gain"][a+"_over_"+b]={k:paired(scores[a]-scores[b],m) for k,m in masks.items()}
    table(records)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=records),indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,sign=g["sign"],size_degrees=g["size"],**scores)


if __name__=="__main__":
    main()
