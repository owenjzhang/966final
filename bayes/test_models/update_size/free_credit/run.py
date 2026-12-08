"""Population-shared continuous powers for probabilistic retrospective credit."""
import json
import os
from functools import lru_cache
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
BUILD=HERE/".build"
BUILD.mkdir(exist_ok=True)
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
for k in ("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH"):
    os.environ[k]=str(BUILD)
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"diagnostic"))
import common as c
import credit
import numpy as np
from scipy.optimize import minimize,minimize_scalar

LIMIT=4.
ARMS=("neutral","pooled","credit","raw_pooled","raw","q_weighted","readout","frozen_readout")

@lru_cache(None)
def inputs():
    d,archive=c.inputs()
    g=c.features(d.obs,d.paddle,d.width)
    q=np.stack([credit.probabilities(d.obs[i],d.paddle[i],{k:v[i] for k,v in g.items()}) for i in range(len(d.ids))])
    with np.load(HERE.parent/"diagnostic/heldout.npz") as prev:
        np.testing.assert_array_equal(d.ids,prev["subjects"])
        np.testing.assert_allclose(q,prev["q"],atol=1e-12,rtol=0)
    return d,archive,g["sign"],q

def weights(sign,q,gate):
    if gate=="raw":
        return np.ones_like(q)
    return q if gate=="q" else np.maximum(0,2*q-1)

def powers(sign,w,x,y):
    return np.exp2(w*np.where(sign>0,x,np.where(sign<0,y,0.)))

def fit_fold(f,person=None):
    data,archive,sign,q=inputs()
    full=f==5
    tr,te=c.fold_masks(0 if full else f)
    ix=range(len(data.ids)) if person is None else [person]
    def setup(mask):
        out=[]
        for i in ix:
            for ff in range(5) if full else [f]:
                fit=archive[i]["folds"][ff]
                fold_test=c.fold_masks(ff)[1]
                assert fit["test_blocks"]==np.flatnonzero(fold_test).tolist()
                select=fold_test if full else mask
                o,p=data.obs[i,select],data.paddle[i,select]
                sign_i=sign[i,select]
                out.append((o,fit["noise_sd"],sign_i,{gate:weights(sign_i,q[i,select],gate) for gate in ("cred","q","raw")},
                            c.paper_scorer(o,p,fit["params"])))
        return out
    train=setup(tr)
    test=train if full else setup(te)
    def evaluate(parts,gate,x,y,transient=False):
        scores=[]
        for o,sd,s,wt,sc in parts:
            beta=powers(s,wt[gate],x,y)
            aim=c.trajectory(o,sd,beta,retained=1. if transient else None)
            scores.append(sc(aim))
        return np.stack(scores)
    @lru_cache(None)
    def objective(gate,x,y,transient):
        return -float(evaluate(train,gate,x,y,transient).sum())
    fits={}
    def guess(gate,pooled,transient=False,seeds=()):
        n0=objective.cache_info().misses
        def fn(x,y):
            return objective(gate,float(np.clip(x,-LIMIT,LIMIT)),float(np.clip(y,-LIMIT,LIMIT)),transient)
        if pooled:
            obs={v:fn(v,v) for v in (-4.,-2.,-1.,0.,1.,2.,4.)}
            grid=list(obs)
            ix=min(range(len(grid)),key=lambda i:obs[grid[i]])
            res=minimize_scalar(lambda x:fn(x,x),bounds=(grid[max(0,ix-1)],grid[min(len(grid)-1,ix+1)]),
                               method="bounded",options={"xatol":.01,"maxiter":25})
            obs[float(res.x)]=float(res.fun)
            x=min(obs,key=obs.get)
            return dict(x=x,y=x,train_nll=obs[x],evaluations=objective.cache_info().misses-n0)
        # Start from the best among nested and asymmetric alternatives. A second local
        # optimization on a smaller simplex guards against the core's 0.1-degree reward grid.
        seeds=[(0.,0.),(1.,-1.),(-1.,1.),(2.,1.),(1.,2.),(-1.,-2.),*seeds]
        values={tuple(pair):fn(*pair) for pair in seeds}
        l=[]
        for step in (.5,.12):
            xy=np.array(min(values,key=values.get))
            simplex=np.array([xy,xy+np.array([step if xy[0]<3.75 else -step,0]),
                             xy+np.array([0,step if xy[1]<3.75 else -step])])
            res=minimize(lambda v:fn(*v),xy,method="Nelder-Mead",bounds=[(-4.,4.)]*2,
                options=dict(initial_simplex=simplex,maxiter=45,xatol=.025,fatol=.02))
            key=tuple(map(float,res.x))
            values[key]=float(res.fun)
            l.append(dict(x=key[0],y=key[1],train_nll=float(res.fun),success=bool(res.success)))
        x,y=min(values,key=values.get)
        return dict(x=x,y=y,train_nll=values[(x,y)],refinements=l,evaluations=objective.cache_info().misses-n0)
    fits["neutral"]=dict(x=0.,y=0.,train_nll=objective("cred",0.,0.,False),evaluations=1)
    for name,gate in (("pooled","cred"),("raw_pooled","raw")):
        fits[name]=guess(gate,True)
    for name,gate,seed,transient in (("credit","cred","pooled",False),("raw","raw","raw_pooled",False),
                                    ("q_weighted","q","credit",False),("readout","cred","credit",True)):
        z=fits[seed]
        fits[name]=guess(gate,False,transient,[(z["x"],z["y"])])
    fits["frozen_readout"]=dict(x=fits["credit"]["x"],y=fits["credit"]["y"],evaluations=0)
    out={}
    for name,a in fits.items():
        gate="q" if name=="q_weighted" else "raw" if name.startswith("raw") else "cred"
        trans=name in ("readout","frozen_readout")
        x,y=a["x"],a["y"]
        if name=="frozen_readout":
            x,y=fits["credit"]["x"],fits["credit"]["y"]
        if person is not None:
            diag={}
            for dim,label in enumerate(("over","under")):
                selected=1 if label=="over" else -1
                eff=np.concatenate([WT[gate][S==selected] for _,_,S,WT,_ in train])
                n=int((eff>1e-12).sum())
                if n==0 and name not in ("pooled","raw_pooled","neutral","frozen_readout"):
                    if dim==0: x=0.
                    else: y=0.
                v=x if dim==0 else y
                diag[label]=dict(n_label=len(eff),n_informative=n,sum_squared_confidence=float((eff**2).sum()),
                                 endpoint_at_bound=bool(abs(v)>LIMIT-.05),unidentified=(n==0))
            a.update(x=x,y=y,identification=diag)
            if name=="credit":
                for dim,label in enumerate(("over","under")):
                    deltas=[]
                    for step in (-1.,1.):
                        v=[x,y]
                        v[dim]=np.clip(v[dim]+step,-LIMIT,LIMIT)
                        if abs(v[dim]-(x,y)[dim])<.9: continue
                        deltas.append(objective(gate,float(v[0]),float(v[1]),False)-a["train_nll"])
                    diag[label]["one_octave_nll_increases"]=list(map(float,deltas))
                    diag[label]["weak_one_octave_slice"]=bool(not deltas or min(deltas)<1.92)
        a.update(A=float(2**x),B=float(2**y))
        if not full:
            out[name]=evaluate(test,gate,x,y,trans)
            psign=sign[:,te] if person is None else sign[person:person+1,te]
            pq=q[:,te] if person is None else q[person:person+1,te]
            out[name+"_power"]=powers(psign,weights(psign,pq,gate),x,y)
            a["test_mean_nll"]=-float(out[name].mean())
    prefix=f"fold-{f}" if person is None else f"person-{person:02}-fold-{f}"
    if not full:
        np.savez_compressed(BUILD/(prefix+".npz"),**out)
    record=dict(fold=f,test=np.flatnonzero(te).tolist() if not full else [],models=fits)
    if person is not None:
        record.update(subject=data.ids[person],fitting_blocks=15 if full else 12)
    (BUILD/(prefix+".json")).write_text(json.dumps(record,allow_nan=False))
    return f

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    pending=[f for f in range(5) if not(a.resume and (BUILD/f"fold-{f}.json").exists())]
    with ProcessPoolExecutor(max_workers=min(a.workers,2)) as pool:
        for f in pool.map(fit_fold,pending):
            print("Finished fold",f,flush=True)
    from report import summarize
    summarize()
if __name__=="__main__":
    main()
