"""Unordered population A and B fit to conditional rich-HMM predictions over five held-out folds."""
from pathlib import Path
import os
import sys
import json
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

HERE=Path(__file__).resolve().parent
WORK=HERE/".work";WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("rich_signed_size",HERE.parent/"rich/evaluate.py")
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
for k in ("TMPDIR","TMP","TEMP","CLANG_MODULE_CACHE_PATH","NUMBA_CACHE_DIR","XDG_CACHE_HOME"):
    os.environ[k]=str(WORK)
import numpy as np
from scipy.optimize import minimize,minimize_scalar
from scipy.stats import t as student

@lru_cache(None)
def data():
    d,_=r.c.inputs();tr=r.rule.Trials(d)
    gates=r.tol.gate(tr)[0];state=tr.recent_fraction(r.tol.MEMORY)-r.rule.NEUTRAL_FRACTION
    a=json.loads((r.VT/"followup_results.json").read_text())["subjects"]
    h=json.loads((r.ANC/"fits.json").read_text())
    sign=r.c.features(d.obs,d.paddle,d.width)["sign"]
    with np.load(r.ANC/"heldout.npz") as z: gold=z["paddle_persistent"]
    return d,tr,gates,state,a,h,sign,gold

def blocks(f,subset):
    d,tr,ga,state,a,h,sg,_=data()
    chunks=[]
    for s,sid in enumerate(d.ids):
        for fold in (range(5) if f==5 else (f,)):
            mask=r.c.fold_masks(fold)[0 if subset=="train" and f<5 else 1]
            raw=a[s]["folds"][fold];hh=h[s*5+fold]
            assert hh["subject"]==sid and hh["test_blocks"]==raw["test_blocks"]
            idx=np.flatnonzero(mask)
            chunk=r.Decoder(tr.move[s,idx],ga[s,idx],state[s,idx],tr.half[s,idx],d.paddle[s,idx,:-1],
                            np.array(raw["theta"]),hh["models"]["paddle"])
            chunks.append((s,idx,raw["noise_sd"],d.obs[s,idx,:-1],sg[s,idx],chunk))
    return chunks

def evaluate(chunks,a,b,whole=False):
    out=np.zeros(30) if not whole else np.full((30,15,99),np.nan)
    for s,idx,sd,obs,sign,dec in chunks:
        beta=np.where(sign>0,a,np.where(sign<0,b,1.))
        aim=r.c.trajectory(obs,sd,beta)
        val=dec.decode(dec.parts(aim))
        if whole: out[s,idx]=val
        else: out[s]+=val.sum()
    return out

def optimize(chunks):
    @lru_cache(None)
    def score(a,b):
        if max(abs(a),abs(b))>8: return -1e9
        return float(evaluate(chunks,2**a,2**b).sum())
    def value(x):
        return score(float(x[0]),float(x[1]))
    grid=(-2.,-1.,0.,1.,2.)
    shared=[(score(x,x),x) for x in grid]
    for _,x in sorted(shared,reverse=True)[:2]:
        op=minimize_scalar(lambda v:-score(float(v),float(v)),bounds=(x-1.,x+1.),method="bounded",
                           options={"xatol":.0003})
        shared.append((-op.fun,float(op.x)))
    _,cc=max(shared)
    starts=[(a,b) for a in grid for b in grid]+[(cc,cc)]
    seeds=sorted(starts,key=value,reverse=True)[:2]
    steps=(.5,.22,.09,.035,.012,.004,.001)
    bests=[]
    for x in seeds:
        for d in steps:
            for _ in range(5):
                pts=[(x[0]+a*d,x[1]+b*d) for a,b in ((0,0),(-1,0),(1,0),(0,1),(0,-1),(-1,-1),(1,1),(1,-1),(-1,1))]
                new=max(pts,key=value)
                if new==x: break
                x=new
        bests.append(x)
    x=max(bests+[(cc,cc)],key=value)
    # Continuous derivative-free local polish, retaining all better nesting and mesh incumbents.
    op=minimize(lambda v:-value(v),x,method="Powell",bounds=[(z-.06,z+.06) for z in x],
                options={"xtol":.0002,"ftol":1e-12,"maxiter":4,"maxfev":90})
    x=max((x,tuple(op.x)),key=value)
    return dict(A=float(2**x[0]),B=float(2**x[1]),C=float(2**cc),
                objective_free=value(x),objective_shared=score(cc,cc),objective_neutral=score(0.,0.),
                n_exact_objective_evals=score.cache_info().currsize)

def fit(f):
    tr=blocks(f,"train");models=optimize(tr)
    fits={"free":(models["A"],models["B"]),"shared":(models["C"],models["C"]),"neutral":(1.,1.)}
    hold=blocks(f,"test")
    vals={arm:evaluate(hold,a,b,True) for arm,(a,b) in fits.items()}
    ids=np.arange(15) if f==5 else np.flatnonzero(r.c.fold_masks(f)[1])
    vals={a:x[:,ids] for a,x in vals.items()}
    assert all(np.isfinite(x).all() for x in vals.values())
    err=float(np.max(abs(vals["neutral"]-data()[-1][:,ids])))
    assert err<1e-8
    models.update(fold=f,test_blocks=ids.tolist(),max_archive_error=err)
    (WORK/f"fold-{f}.json").write_text(json.dumps(models,allow_nan=False))
    np.savez_compressed(WORK/f"fold-{f}.npz",**vals)

def paired(d):
    mu=float(d.mean());sem=float(d.std(ddof=1)/np.sqrt(len(d)));w=student.ppf(.975,len(d)-1)*sem
    return dict(mean=mu,ci95=[mu-w,mu+w],p=float(2*student.sf(abs(mu/sem),len(d)-1)) if sem else 1.,
                better=int((d>1e-9).sum()),tied=int((abs(d)<=1e-9).sum()),worse=int((d< -1e-9).sum()),subject_deltas=d.tolist())
def collect():
    folds=[json.loads((WORK/f"fold-{f}.json").read_text()) for f in range(6)]
    vals={k:np.empty((30,15,99)) for k in ("neutral","shared","free")}
    for f in range(5):
        with np.load(WORK/f"fold-{f}.npz") as z:
            for a in vals: vals[a][:,folds[f]["test_blocks"]]=z[a]
    contrasts={a+"_over_"+b:paired((vals[a]-vals[b]).mean((1,2))) for a,b in (("free","shared"),("free","neutral"),("shared","neutral"))}
    subs={};sign=data()[-2]
    for k,mask in (("over",sign>0),("under",sign<0),("other",sign==0)):
        n=mask.sum((1,2));subs[k]=dict(trials=int(n.sum()),**paired(((vals["free"]-vals["shared"])*mask).sum((1,2))[n>0]/n[n>0]))
    result=dict(responses=44550,fold_fits=folds[:5],all_data_fit=folds[5],losses={a:float(-x.mean()) for a,x in vals.items()},contrasts=contrasts,by_cue=subs)
    (HERE/"results.json").write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data()[0].ids,sign=sign,**vals)
    print(result["losses"],contrasts["free_over_shared"],folds[5],flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=3);p.add_argument("--resume",action="store_true");args=p.parse_args()
    r.c.native();data()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(fit,[f for f in range(6) if not args.resume or not (WORK/f"fold-{f}.npz").exists()]))
    collect()
