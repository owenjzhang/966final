"""Pooled continuous correction-size and unconstrained branch weights."""
from functools import lru_cache
from pathlib import Path
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE=Path(__file__).resolve().parent
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
for k in ("VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student

MODELS=("shared","fraction","constant","angular","tuned_shared","tuned_fraction")
BOUNDS=(-3.,3.)


def unpack(model,theta):
    a=float(theta[0])
    b=a if "shared" in model else float(theta[1])
    scale=2.**theta[-1] if "tuned" in model else 1.
    return a,b,float(scale)


def fraction(movement,excess,scale):
    return np.divide(excess,excess+scale*movement,out=np.zeros_like(excess,dtype=float),
                     where=(excess+scale*movement)>0)


def design(model,sign,excess,move,theta):
    over,under,s=unpack(model,theta)
    if model=="constant":
        h=1.
    elif model=="angular":
        h=excess/(excess+30.)
    else:
        h=fraction(move,excess,s)
    return np.exp2(np.where(sign>0,over,np.where(sign<0,under,0.))*h)


def setup(data,archive,fold,part):
    # Descriptive whole-data fit uses each block only once, with parameters
    # calibrated without that block. CV train/test use one nuisance fold.
    cells=[]
    folds=range(5) if fold<0 else [fold]
    for f in folds:
        tr,te=c.fold_masks(f)
        idx=np.flatnonzero(tr if part=="train" and fold>=0 else te)
        for s in range(len(data.ids)):
            obs=data.obs[s,idx]
            pad=data.paddle[s,idx]
            g=c.features(obs,pad,data.width[s,idx])
            rec=archive[s]["folds"][f]
            cells.append(dict(s=s,idx=idx,obs=obs,sign=g["sign"],m=g["size"],d=abs(g["prior_move"]),
                              score=c.paper_scorer(obs,pad,rec["params"]),sd=rec["noise_sd"]))
    return cells


def arrays(cells,model,theta,method,save=False):
    ll=0.
    outputs=[]
    for cell in cells:
        beta=design(model,cell["sign"],cell["m"],cell["d"],theta)
        target=method(cell["obs"],cell["sd"],beta)
        lp=cell["score"](target)
        ll+=lp.sum()
        if save:
            outputs.append((cell["s"],cell["idx"],lp,beta,target))
    return outputs if save else float(ll)


def fit(cells,model,initial=()):
    n=(1 if "shared" in model else 2)+("tuned" in model)
    bounds=[BOUNDS]*(n-("tuned" in model))+([(-2.,2.)] if "tuned" in model else [])
    seeds=[np.zeros(n),*map(np.array,initial)]
    if "tuned" in model:
        seeds.extend([np.r_[np.array(seeds[-1])[:-1],v] for v in (-2.,2.)])
    objective=lambda th:-arrays(cells,model,th,c.kalman_trajectory)
    @lru_cache(None)
    def exact(*t):
        return arrays(cells,model,t,c.trajectory)
    candidates=list(seeds)
    for x in seeds:
        result=minimize(objective,x,method="L-BFGS-B",bounds=bounds,
                    options=dict(ftol=1e-13,maxiter=75,finite_diff_rel_step=1e-4,eps=1e-4))
        candidates.append(result.x)
    center=max(candidates,key=lambda t:exact(*t))
    log=[]
    # Refine on the exact discrete action-grid likelihood. Multiple steps
    # traverse small flat regions where a numerical derivative vanishes.
    for radius in (.12,.045,.016,.006):
        for cycle in range(3):
            previous=np.array(center)
            for j,(lo,hi) in enumerate(bounds):
                trial=[center]
                for direction in (-1.,1.):
                    th=np.array(center)
                    th[j]=np.clip(th[j]+direction*radius,lo,hi)
                    trial.append(th)
                center=max(trial,key=lambda t:exact(*t))
            if np.array_equal(center,previous):
                break
        log.append([radius,exact(*center)])
    k=np.array(center)
    a,b,scale=unpack(model,k)
    return dict(theta=k.tolist(),over_log2=a,under_log2=b,half_saturation=scale,
                over_endpoint=2**a,under_endpoint=2**b,train_ll=exact(*k),
                exact_evaluations=exact.cache_info().currsize,refinement_path=log)


def paired(values,mask=None):
    use=np.ones(values.shape,dtype=bool) if mask is None else np.broadcast_to(mask,values.shape)
    count=use.sum((1,2))
    per=np.divide(np.where(use,values,0.).sum((1,2)),count,out=np.full(len(count),np.nan),where=count!=0)
    v=per[np.isfinite(per)]
    if len(v)<2:
        return dict(people=len(v),trials=int(count.sum()))
    se=v.std(ddof=1)/np.sqrt(len(v))
    m=v.mean()
    h=student.ppf(.975,len(v)-1)*se
    return dict(gain=float(m),sem=float(se),ci95=[m-h,m+h],p=float(2*student.sf(abs(m/se),len(v)-1)) if se else 1.,
                people=len(v),better=int((v>1e-10).sum()),worse=int((v< -1e-10).sum()),tied=int((abs(v)<=1e-10).sum()),
                trials=int(count.sum()),participant_gains=[float(x) if np.isfinite(x) else None for x in per])


def run(f):
    data,archive=c.inputs()
    train=setup(data,archive,f,"train")
    models={}
    for arm in MODELS:
        seeds=[]
        if arm=="fraction":
            seeds=[[models["shared"]["theta"][0]]*2]
        if arm in ("constant","angular"):
            seeds=[models["fraction"]["theta"]]
        if arm=="tuned_shared":
            seeds=[models["shared"]["theta"]+[0.]]
        if arm=="tuned_fraction":
            seeds=[models["fraction"]["theta"]+[0.],
                   [*([models["tuned_shared"]["theta"][0]]*2),models["tuned_shared"]["theta"][1]]]
        models[arm]=fit(train,arm,seeds)
    for large,small in (("fraction","shared"),("tuned_fraction","fraction"),("tuned_shared","shared"),("tuned_fraction","tuned_shared")):
        assert models[large]["train_ll"]>=models[small]["train_ll"]-1e-6
    if f>=0:
        test=setup(data,archive,f,"test")
        out={}
        for model in (*MODELS,"neutral"):
            family="shared" if model=="neutral" else model
            th=[0.] if model=="neutral" else models[model]["theta"]
            res=arrays(test,family,th,c.trajectory,True)
            for j,k in enumerate((model,model+"_beta",model+"_aim"),start=2):
                out[k]=np.stack([r[j] for r in res])
        np.savez_compressed(WORK/f"held-{f}.npz",**out)
    (WORK/f"fit-{f}.json").write_text(json.dumps(models))
    print("Finished fit",f,flush=True)
    return models


def main():
    data,archive=c.inputs()
    c.native()
    with ProcessPoolExecutor(max_workers=2) as pool:
        fits=list(pool.map(run,[0,1,2,3,4,-1]))
    stats={}
    arrays_out={}
    for f in range(5):
        idx=c.fold_masks(f)[1]
        with np.load(WORK/f"held-{f}.npz") as o:
            for k in o.files:
                arrays_out.setdefault(k,np.full((30,15,99),np.nan))[:,idx]=o[k]
    assert all(np.all(np.isfinite(v)) for v in arrays_out.values())
    g=c.features(data.obs,data.paddle,data.width)
    for a,b in (("fraction","shared"),("fraction","constant"),("fraction","neutral"),("fraction","angular"),
                ("shared","neutral"),("constant","neutral"),("tuned_fraction","fraction"),
                ("tuned_fraction","tuned_shared"),("tuned_fraction","constant"),("tuned_fraction","neutral")):
        stats[a+"_vs_"+b]=paired(arrays_out[a]-arrays_out[b])
    strata={}
    for name,mask in [("over",g["over"]),("under",g["under"]),("untagged",~g["eligible"])]:
        strata[name+"_gain_vs_shared"]=paired(arrays_out["fraction"]-arrays_out["shared"],mask)
        if name=="untagged":
            continue
        for label,cond in [("all",True),("small",abs(g["prior_move"])<=30),("large",abs(g["prior_move"])>30)]:
            tags=mask&cond
            mid=tags&(g["size"]>=5)&(g["size"]<=15)
            def row(z):
                return dict(trials=int(z.sum()),people=int(np.any(z,axis=(1,2)).sum()),
                            geomean_beta=float(np.exp(np.mean(np.log(arrays_out["fraction_beta"][z])))) if z.any() else None)
            strata[name+"_"+label]=dict(overall=row(tags),correction_5_to_15_deg=row(mid))
    neutral_error=max(abs(-arrays_out["neutral"][s].mean()-p["heldout_log_loss"]) for s,p in enumerate(archive))
    assert neutral_error<1e-8
    score=dict(contrasts=stats,strata=strata,mean_loss={a:float(-arrays_out[a].mean()) for a in (*MODELS,"neutral")},
               archive_loss_max_error=neutral_error,fold_fits=fits[:5],descriptive_all_data=fits[-1])
    np.savez_compressed(HERE/"heldout.npz",subjects=np.array(data.ids),**arrays_out)
    (HERE/"results.json").write_text(json.dumps(score,indent=1,allow_nan=False)+"\n")
    print(stats["fraction_vs_shared"],flush=True)


if __name__=="__main__":
    main()
