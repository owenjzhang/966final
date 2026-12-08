"""Unpenalized independent categorical likelihood powers, fit on continuous log scales."""
import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE/'.work'
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode=True
for env in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.optimize import minimize_scalar,minimize

BOUND=12.
ANCHORS=np.array([-12.,-8.,-4.,-2.,-1.,0.,1.,2.,4.,8.,12.])


def write(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


def aim(obs,sign,sd,x,y):
    return c.trajectory(obs,sd,np.where(sign>0,np.exp2(x),np.where(sign<0,np.exp2(y),1.)))


def line(f,center):
    """Refine each coarse local peak continuously, keeping old and boundary fits."""
    pts=np.unique(np.clip(np.r_[ANCHORS,center,center-.35,center+.35],-BOUND,BOUND))
    scores=np.array([f(v) for v in pts]);best=int(np.argmax(scores))
    best_x=float(pts[best]);best_ll=scores[best]
    for j in range(len(pts)):
        l=max(0,j-1);r=min(len(pts)-1,j+1)
        if scores[j]<scores[l] or scores[j]<scores[r]: continue
        if scores[j]<best_ll-2.0: continue
        trial=minimize_scalar(lambda x:-f(x),method='bounded',bounds=(pts[l],pts[r]),
                              options={'xatol':.0003,'maxiter':45})
        if -trial.fun>best_ll+1e-9:best_x,best_ll=float(trial.x),-trial.fun
    return best_x


def optimize(obs,paddle,sign,sd,params):
    scorer=c.paper_scorer(obs,paddle,params)
    @lru_cache(None)
    def score(x,y):
        return float(scorer(aim(obs,sign,sd,x,y)).sum())
    def paired(q): return score(*q)
    C=line(lambda v:score(v,v),0.)
    aa=int((sign>0).sum());bb=int((sign<0).sum())
    if not aa or not bb:
        a=C if aa else 0.;b=C if bb else 0.
        return dict(logA=a,logB=b,logC=C,A=2.**a,B=2.**b,C=2.**C,train_ll=score(a,b),blind_train_ll=score(C,C),
                    neutral_train_ll=score(0.,0.),n_over=aa,n_under=bb,evals=score.cache_info().misses,
                    final_polish_ll=0.,coarse_to_final_ll=0.,multistart_spread=0.,degenerate=True)
    # Establish data-dependent independent starting values and their crossed combinations.
    a=line(lambda v:score(v,0.),0.);b=line(lambda v:score(0.,v),0.)
    candidates=[(0.,0.),(C,C),(a,b),(a,0.),(0.,b),(1.,-1.),(-1.,1.)]
    for v in (-8.,-3.,0.,3.,8.):
        candidates.extend((v,w) for w in (-8.,-3.,0.,3.,8.))
    seeds=sorted(dict.fromkeys(candidates),key=paired,reverse=True)
    chosen=[]
    for q in seeds:
        if all(np.linalg.norm(np.subtract(q,z))>.8 for z in chosen):chosen.append(q)
        if len(chosen)==3:break
    def simplex(seed,step):
        corners=np.array([seed,seed,seed],dtype=float)
        for j in range(2):corners[j+1,j]+=step if seed[j]+step<=BOUND else -step
        opt=minimize(lambda q:-score(float(q[0]),float(q[1])),seed,method='Nelder-Mead',bounds=[(-BOUND,BOUND)]*2,
                     options=dict(initial_simplex=corners,xatol=.001,fatol=1e-7,maxiter=110))
        return tuple(opt.x)
    start_ll=paired(seeds[0]);polished=[simplex(seed,.55) for seed in chosen]
    best=max([*seeds,*polished],key=paired)
    for repeat in range(2):
        old=best
        a=line(lambda v:score(v,best[1]),best[0]);best=(a,best[1]);b=line(lambda v:score(best[0],v),best[1]);best=(best[0],b)
        if paired(best)<=paired(old)+1e-9:break
    before=paired(best)
    # Independent local recheck, with narrower simplexes and fine off-axis probes.
    trials=[best,simplex(best,.10)]
    for dx,dy in ((.023,0.),(-.023,0.),(0.,.023),(0.,-.023),(.017,.017),(-.017,.017),(.017,-.017),(-.017,-.017)):
        trials.append(tuple(np.clip(np.array(best)+(dx,dy),-BOUND,BOUND)))
    probe=max(trials,key=paired)
    best=max([probe,simplex(probe,.025)],key=paired)
    a,b=map(float,best)
    return dict(logA=a,logB=b,logC=C,A=2.**a,B=2.**b,C=2.**C,train_ll=score(a,b),blind_train_ll=score(C,C),
                neutral_train_ll=score(0.,0.),n_over=aa,n_under=bb,evals=score.cache_info().misses,
                final_polish_ll=score(a,b)-before,coarse_to_final_ll=score(a,b)-start_ll,
                multistart_spread=float(np.ptp([paired(z) for z in polished])),degenerate=False)


def person(i):
    data,archive=c.inputs();obs,paddle=data.obs[i],data.paddle[i]
    sign=c.features(obs,paddle,data.width[i])['sign'];assert (sign[:,:2]==0).all()
    arrays={a:np.empty(sign.shape) for a in ('free','blind','neutral')};folds=[]
    for f,old in enumerate(archive[i]['folds']):
        train,test=c.fold_masks(f);sd=old['noise_sd'];params=old['params'];assert np.flatnonzero(test).tolist()==old['test_blocks']
        fit=optimize(obs[train],paddle[train],sign[train],sd,params)
        assert fit['train_ll']+1e-7>=fit['blind_train_ll']>=fit['neutral_train_ll']-1e-7
        fit.update(fold=f,test_blocks=old['test_blocks'],sd=sd,params=params,heldout_nll={})
        score=c.paper_scorer(obs[test],paddle[test],params)
        for k,(x,y) in dict(free=(fit['logA'],fit['logB']),blind=(fit['logC'],fit['logC']),neutral=(0.,0.)).items():
            arrays[k][test]=score(aim(obs[test],sign[test],sd,x,y));fit['heldout_nll'][k]=-arrays[k][test].mean()
        assert abs(fit['neutral_train_ll']-old['train_log_likelihood'])<1e-7 and abs(fit['heldout_nll']['neutral']-old['heldout_log_loss'])<1e-8
        folds.append(fit)
    write(WORK/f'{i:02}.json',dict(subject=data.ids[i],folds=folds));np.savez_compressed(WORK/f'{i:02}.npz',**arrays)
    print(f'Free A/B {i+1}/30',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--person',type=int);q=p.parse_args()
    for i in ([q.person] if q.person is not None else range(30)):
        if not(q.resume and (WORK/f'{i:02}.npz').exists()):person(i)
