"""Post hoc matched comparison with unit move gain on the first report of each block."""
import json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import evaluate as m
import numpy as np
from scipy.optimize import minimize

def split(rows):
    return np.ascontiguousarray(rows[:,0]), np.ascontiguousarray(rows[:,1:].reshape(-1,4))

def score(parts,x,save=False):
    unit=x.copy()
    unit[:2]=1
    a,ga,va=m.e.score(parts[0],unit)
    b,gb,vb=m.e.score(parts[1],x)
    ga[:2]=0
    if save:
        return np.column_stack((va,vb.reshape(len(va),98)))
    return a+b,ga+gb

def fit(parts,seeds):
    idx=[0,2,3,4]
    n=len(parts[0])+len(parts[1])
    def obj(v):
        x=v[[0,0,1,2,3]]
        ll,g=score(parts,x)
        g[0]+=g[1]
        return -ll/n,-g[idx]/n
    best=(-np.inf,None)
    for seed in seeds:
        ll=score(parts,seed)[0]
        if ll>best[0]:
            best=(ll,seed)
        opt=minimize(obj,seed[idx],method="L-BFGS-B",jac=True,bounds=[m.e.BOX[j] for j in idx],
                     options=dict(maxiter=150,gtol=4e-8,ftol=2e-12,maxls=35))
        if -opt.fun*n>best[0]:
            best=(-opt.fun*n,opt.x[[0,0,1,2,3]])
    return best

def subject(s):
    data,arch=m.e.inputs()
    obs,pad=data.obs[s],data.paddle[s]
    rec=json.loads((m.WORK/f"person-{s}.json").read_text())
    @lru_cache(None)
    def targets(sd,r):
        return m.aims(obs,pad,sd,r)
    saved={k:np.empty((15,99)) for k in ("action_only","joint")}
    folds=[]
    for f,fold in enumerate(rec["folds"]):
        test=np.arange(15)%5==f
        gate=arch[s]["folds"][f]["params"]
        best={}
        seeds=[np.array(fold["models"][key]["theta"]) for key in ("joint","action_only","faithful_recenter")]
        for sd,r,_,_ in fold["profile"]:
            feat=m.e.features(obs,pad,targets(sd,r),gate)
            ll,x=fit(split(feat[~test]),seeds)
            for key in saved:
                if key=="action_only" and r:
                    continue
                if key not in best or best[key]["train_ll"]<ll-1e-9:
                    best[key]=dict(sd=sd,r=r,theta=x.tolist(),train_ll=float(ll))
        for key,p in best.items():
            feat=m.e.features(obs[test],pad[test],targets(p["sd"],p["r"])[test],gate)
            saved[key][test]=score(split(feat),np.array(p["theta"]),True)
        folds.append(best)
    m.e.save_json(m.WORK/f"start-{s}.json",dict(subject=data.ids[s],folds=folds))
    np.savez_compressed(m.WORK/f"start-{s}.npz",**saved)

if __name__=="__main__":
    m.native()
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(subject,range(30)))
    people=[json.loads((m.WORK/f"start-{i}.json").read_text()) for i in range(30)]
    vals={k:np.stack([np.load(m.WORK/f"start-{i}.npz")[k] for i in range(30)]) for k in ("joint","action_only")}
    np.savez_compressed(m.HERE/"block_start_heldout.npz",subjects=m.e.inputs()[0].ids,**vals)
    out=dict(means={k:float(-v.mean()) for k,v in vals.items()}, joint_over_action_only=m.paired((vals["joint"]-vals["action_only"]).mean((1,2))),subjects=people)
    m.e.save_json(m.HERE/"block_start_results.json",out)
    print(out["means"],out["joint_over_action_only"])
