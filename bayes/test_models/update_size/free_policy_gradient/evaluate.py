"""Precision counterfactuals from a common pre-beam prior."""
import json
from functools import lru_cache
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t

ARM=("neutral","unsigned","free","frozen_report")
PEN=2*np.log(2)**2


def lag(x):
    return np.concatenate((np.zeros_like(x[...,:1]),x[...,:-1]),axis=-1)


def cues(o,p,w,sd,delta=.25):
    # Column j is the beam whose update predicts paddle j+1.
    beams=o[...,:-1]
    hi=c.trajectory(beams,sd,float(2**delta),retained=1.)
    lo=c.trajectory(beams,sd,float(2**(-delta)),retained=1.)
    ref=c.trajectory(beams,sd,1.)
    slope=c.circ(hi,lo)/(2*delta)
    slope[...,0]=0.   # A uniform source prior gives no directional leverage on its first observation.
    miss=abs(c.circ(beams,p[...,:-1]))>=w[...,:-1]/2
    error=c.circ(beams,p[...,:-1])
    edge=np.sign(error)*np.maximum(abs(error)-w[...,:-1]/2,0.)
    edge=np.where(abs(error)>=180-1e-9,0.,edge)
    # At revealing beam t the action was set using the preceding beam's leverage.
    sens=lag(slope)
    raw=sens*edge/(sens*sens+100)
    q=np.clip(raw,-1,1)
    def counterfactual_edge(aim):
        hypothetical=p[...,:-1]+lag(c.circ(aim,ref))
        return np.maximum(abs(c.circ(beams,hypothetical))-w[...,:-1]/2,0.)
    gain=counterfactual_edge(lo)**2-counterfactual_edge(hi)**2
    return dict(q=lag(q),raw=lag(raw),miss=lag(miss).astype(float),sensitivity=lag(sens),
                edge=lag(edge),benefit=lag(gain))


def exponent(par,h):
    return np.exp2(np.clip(par[0]*h["miss"]+par[1]*abs(h["q"])+par[2]*h["q"],-2,2))


def paired(diff,mask):
    n=mask.sum(axis=(1,2)); eligible=n>0
    v=np.sum(np.where(mask,diff,0),axis=(1,2))[eligible]/n[eligible]
    se=np.std(v,ddof=1)/np.sqrt(len(v)); avg=v.mean(); delta=t.ppf(.975,len(v)-1)*se
    return dict(n=int(n.sum()),people=len(v),gain=avg,se=se,ci=[avg-delta,avg+delta],
                p=2*t.sf(abs(avg)/se,len(v)-1) if se else 1.,
                better=int((v>1e-10).sum()),worse=int((v< -1e-10).sum()),tied=int((abs(v)<=1e-10).sum()),
                per_person=v.tolist())


def estimate(o,p,h,sd,params):
    score=c.paper_scorer(o,p,params)
    approx=c.kalman_trajectory
    evaluations=[0,0]
    @lru_cache(None)
    def value(theta,exact):
        evaluations[int(exact)]+=1
        x=np.array(theta)
        fn=c.trajectory if exact else approx
        aim=fn(o,sd,exponent(x,h))
        return float(score(aim).sum()-PEN*x@x)
    def propose(start,dim):
        def objective(s):
            x=tuple(np.r_[s,np.zeros(3-dim)])
            return -value(x,False)
        fit=minimize(objective,start[:dim],method="Powell",bounds=[(-2,2)]*dim,
                     options=dict(xtol=.004,ftol=2e-9,maxiter=55))
        return tuple(np.r_[fit.x,np.zeros(3-dim)])
    def refine(seeds,dim):
        # Compare exact continuous surrogate solutions and the nested fit, then
        # maximize the discrete-target training objective along each free coefficient.
        seed=max(seeds,key=lambda v:value(v,True))
        current=seed
        for step in (.25,.08,.025):
            for _ in range(4):
                old=current
                for k in range(dim):
                    variants=[current]
                    for direction in (-1,1):
                        v=list(current); v[k]=float(np.clip(v[k]+direction*step,-2,2))
                        variants.append(tuple(v))
                    current=max(variants,key=lambda v:value(v,True))
                if current==old:break
        return current
    zero=(0.,0.,0.)
    bs=propose(zero,2)
    blind=refine([bs,zero],2)
    fs=propose(blind,3)
    # A second separated start screens the wrapped-innovation surrogate's other basin.
    alt_start=(*blind[:2],1. if fs[2]<0 else -1.)
    fs2=propose(alt_start,3)
    free=refine([blind,fs,fs2,zero],3)
    theta={"neutral":zero,"unsigned":blind,"free":free,"frozen_report":free}
    assert value(free,True)>=value(blind,True)-1e-7
    return theta,dict(exact_evaluations=evaluations[1],surrogate_evaluations=evaluations[0],
                      exact_free=value(free,True),exact_unsigned=value(blind,True),
                      exact_free_at_best_surrogate=max(value(fs,True),value(fs2,True)),
                      exact_unsigned_at_surrogate=value(bs,True))


def run():
    data,archive=c.inputs()
    shape=data.obs[...,:-1].shape
    assert shape==(30,15,99)
    ll={arm:np.full(shape,np.nan) for arm in ARM}
    history={k:np.full(shape,np.nan) for k in ("q","raw","miss","sensitivity","edge","benefit")}
    powers={a:np.empty(shape) for a in ("unsigned","free")}
    records=[]
    for i,r in enumerate(archive):
        obs,paddle,w=data.obs[i],data.paddle[i],data.width[i]
        cache={}; folds=[]
        for f,ar in enumerate(r["folds"]):
            train,test=c.fold_masks(f); sd=ar["noise_sd"];par=ar["params"]
            if sd not in cache:cache[sd]=cues(obs,paddle,w,sd)
            h=cache[sd]
            htrain={k:v[train] for k,v in h.items()}
            htest={k:v[test] for k,v in h.items()}
            for k,v in htest.items():history[k][i,test]=v
            theta,optimization=estimate(obs[train],paddle[train],htrain,sd,par)
            score=c.paper_scorer(obs[test],paddle[test],par)
            for arm in ARM:
                x=theta[arm]
                beta=exponent(x,htest)
                mem=exponent((*x[:2],0),htest) if arm=="frozen_report" else None
                aim=c.trajectory(obs[test],sd,beta,retained=mem)
                ll[arm][i,test]=score(aim)
                if arm in powers: powers[arm][i,test]=beta
            folds.append(dict(fold=f,test_blocks=np.flatnonzero(test).tolist(),sd=sd,
                              theta=theta,optimization=optimization))
        records.append(dict(subject=r["subject"],folds=folds));print(i+1,flush=True)
    sign=c.features(data.obs,data.paddle,data.width)["sign"]
    q=history["q"];mask=np.ones(shape,bool)
    gains={a+"_over_"+b:paired(ll[a]-ll[b],mask) for a,b in [
       ("free","unsigned"),("free","neutral"),("unsigned","neutral"),("free","frozen_report")]}
    subgroups={"could_increase":q>1e-9,"could_decrease":q< -1e-9,"over":sign>0,"under":sign<0,
               "no_gradient":abs(q)<=1e-9,"outside_geometric_tags":(abs(q)>1e-9)&(sign==0)}
    subs={k:paired(ll["free"]-ll["unsigned"],m) for k,m in subgroups.items()}
    summary=dict(loss={a:float(-x.mean()) for a,x in ll.items()},contrasts=gains,subgroups=subs)
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,geometric_sign=sign,
       **ll,**history,**{"beta_"+a:v for a,v in powers.items()})
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=records),indent=1,allow_nan=False)+"\n")
    print(gains["free_over_unsigned"])
if __name__=="__main__":run()
