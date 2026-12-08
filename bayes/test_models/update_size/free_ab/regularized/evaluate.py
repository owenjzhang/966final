"""Participant-specific continuous A/B models with fixed, nested penalties."""
import argparse
import json
import os
from pathlib import Path
import sys
from functools import lru_cache

HERE=Path(__file__).resolve().parent
WORK=HERE/'.work';WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parents[1]))
import common as c
import numpy as np
from scipy.optimize import minimize,minimize_scalar

TAUS=(1.,.5,2.)
BOX=12.

def write(path,data):path.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')

def name(tau):return {1.:'one',.5:'half',2.:'two'}[tau]

def aim(obs,sign,sd,x,y):return c.trajectory(obs,sd,np.where(sign>0,np.exp2(x),np.where(sign<0,np.exp2(y),1.)))

def cost(x,y,tau):
    level=(x+y)/2.;contrast=(x-y)/2.
    return .5*(level*level+contrast*contrast)/(tau*tau)


def profile(f,seed):
    grid=np.unique(np.clip(np.r_[-12.,-6.,-3.,-1.5,-.5,0.,.5,1.5,3.,6.,12.,seed,seed-.2,seed+.2],-BOX,BOX))
    ll=np.array([f(v) for v in grid]);best=(ll.max(),grid[ll.argmax()])
    for j in range(len(grid)):
        lo=max(0,j-1);hi=min(j+1,len(grid)-1)
        if ll[j]<ll[lo] or ll[j]<ll[hi] or ll[j]<max(ll)-1.:continue
        opt=minimize_scalar(lambda v:-f(v),bounds=(grid[lo],grid[hi]),method='bounded', options={'xatol':.0005,'maxiter':45})
        if -opt.fun>best[0]+1e-9:best=(-opt.fun,opt.x)
    return best[1]


def simplex(f,q,step):
    corners=np.repeat(np.asarray(q,float)[None,:],3,axis=0)
    for j in range(2): corners[j+1,j]+=step if q[j]+step<=BOX else -step
    res=minimize(lambda a:-f(*a),q,method='Nelder-Mead',bounds=[(-BOX,BOX)]*2,
                 options={'initial_simplex':corners,'xatol':.001,'fatol':1e-8,'maxiter':100})
    return tuple(res.x)


def optimize(ll,mle,tau,over,under,prev):
    def obj(x,y):return ll(x,y)-cost(x,y,tau)
    C=profile(lambda v:obj(v,v),mle['logC'])
    if not over or not under:
        # Cost in separate x,y coordinates factorizes; an unseen coefficient has optimum zero.
        ash=profile(lambda x:obj(x,0.),mle['logA']) if over else 0.
        bsh=profile(lambda y:obj(0.,y),mle['logB']) if under else 0.
        q=(ash,bsh);polish=0.
    else:
        candidates=[(0.,0.),(C,C),(mle['logA'],mle['logB']),(mle['logA']*.5,mle['logB']*.5),
                    (1.,-1.),(-1.,1.),(C+.5,C-.5),(C-.5,C+.5)]
        if prev is not None:candidates.append(prev)
        candidates=sorted(dict.fromkeys(candidates),key=lambda q:obj(*q),reverse=True)
        starts=[]
        for seed in candidates:
            if all(np.linalg.norm(np.subtract(seed,z))>.3 for z in starts):starts.append(seed)
            if len(starts)==3:break
        results=[simplex(obj,seed,.32) for seed in starts]
        q=max([*results,*candidates],key=lambda v:obj(*v));initial=obj(*q)
        for _ in range(2):
            a=profile(lambda x:obj(x,q[1]),q[0]);b=profile(lambda y:obj(a,y),q[1]);cand=(a,b)
            if obj(*cand)<=obj(*q)+1e-8:break
            q=cand
        trials=[q,simplex(obj,q,.067)]
        q=max(trials,key=lambda v:obj(*v));polish=obj(*q)-initial
    assert obj(*q)>=obj(C,C)-1e-7 and obj(C,C)>=ll(0.,0.)-1e-7
    return dict(logA=q[0],logB=q[1],logC=C,A=2.**q[0],B=2.**q[1],C=2.**C,train_ll_free=ll(*q),train_ll_blind=ll(C,C),
                objective_free=obj(*q),objective_blind=obj(C,C),penalty_free=cost(*q,tau),penalty_blind=cost(C,C,tau),
                post_simplex_improvement=polish)


def person(i,old):
    data,_=c.inputs();obs,paddle=data.obs[i],data.paddle[i];sign=c.features(obs,paddle,data.width[i])['sign']
    out={k+'_'+name(tau):np.full(sign.shape,np.nan) for tau in TAUS for k in ('free','blind')};folds=[]
    for f,fold in enumerate(old['folds']):
        train,test=c.fold_masks(f);sd,params=fold['sd'],fold['params'];score=c.paper_scorer(obs[train],paddle[train],params)
        train_obs,train_sign=obs[train],sign[train]
        @lru_cache(None)
        def ll(x,y):return score(aim(train_obs,train_sign,sd,x,y)).sum()
        o=int((train_sign>0).sum());u=int((train_sign<0).sum());score_te=c.paper_scorer(obs[test],paddle[test],params)
        fits={};prev=None
        for tau in TAUS:
            rec=optimize(ll,fold,tau,o,u,prev);prev=(rec['logA'],rec['logB']);label=name(tau)
            for mode,q in [('free',prev),('blind',(rec['logC'],rec['logC']))]:
                val=score_te(aim(obs[test],sign[test],sd,*q));out[mode+'_'+label][test]=val
                rec['heldout_nll_'+mode]=-val.mean()
            fits[label]=rec
        folds.append(dict(fold=f,test_blocks=fold['test_blocks'],sd=sd,params=params,n_over=o,n_under=u,
                          distinct_exact_training_scores=ll.cache_info().misses,models=fits))
    write(WORK/f'{i:02}.json',dict(subject=data.ids[i],folds=folds));np.savez_compressed(WORK/f'{i:02}.npz',**out)
    print(f'Fixed penalty, person {i+1}/30',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');args=p.parse_args()
    base=json.loads((HERE.parent/'results.json').read_text())['subjects']
    for i,row in enumerate(base):
        if not (args.resume and (WORK/f'{i:02}.npz').exists()):person(i,row)
