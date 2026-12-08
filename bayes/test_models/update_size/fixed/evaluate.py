"""Fixed post-overshoot/undershoot exponents on the following beam's likelihood."""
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
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np

ARMS=('candidate','rival','reverse','free','neutral','literal','literal_reverse','straddle','immediate','immediate_at_candidate')
ZERO=(0,0,0)

def write(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


def categories(feat):
    sign=feat['sign']
    assert (sign[...,:2]==0).all()
    return np.where(sign>0,2,np.where(sign<0,3,np.where(feat['miss'],1,0))).astype(np.uint8)


def exponents(q):
    h,g,z=np.asarray(q,dtype=float)*.25
    return np.exp2([0.,h,g+z,g-z])


def targets(obs,kind,sd,q,one_report):
    coeff=exponents(q)
    read=coeff[kind]
    retained=exponents((q[0],q[1],0))[kind] if one_report and q[2] else None
    return c.trajectory(obs,sd,read,retained=retained)


def allowed(q,arm):
    h,g,z=q
    if max(abs(h),abs(g+z),abs(g-z))>8: return False
    if arm=='rival': return z==0
    if arm=='reverse': return z<=0
    if arm=='straddle': return g+z>=0 and g-z<=0
    return z>=0


def optimize(seeds,arm,score):
    challenger=armpoints(arm)
    def descend(seed):
        point=seed
        value=score(point)
        for step in (2,1):
            for _ in range(20):
                start=point
                for direction in challenger:
                    neighbors=[tuple(v+j*step*w for v,w in zip(point,direction)) for j in (-1,1)]
                    for p in neighbors:
                        if allowed(p,arm):
                            proposal=score(p)
                            if proposal>value+1e-8:
                                point,value=p,proposal
                if point==start: break
        return point
    candidates=[descend(seed) for seed in dict.fromkeys(seeds) if allowed(seed,arm)]
    return max(candidates,key=score)


def armpoints(arm):
    base=((1,0,0),(0,1,0))
    if arm=='rival': return base
    return (*base,(0,0,1),(0,1,1),(0,1,-1))


def fit_problem(obs,paddle,kind,sd,params):
    score=c.paper_scorer(obs,paddle,params)
    @lru_cache(None)
    def objective(q,immediate=False):
        if immediate and q[2]==0: return objective(q,False)
        x=np.asarray(q)*.25
        return score(targets(obs,kind,sd,q,immediate)).sum()-2.*np.sum((x*np.log(2.))**2)
    blind=optimize([ZERO,(2,2,0),(-2,-2,0)],'rival',objective)
    h,g,_=blind
    pos=optimize([blind,(h,0,4),(h,g,1),ZERO],'candidate',objective)
    neg=optimize([blind,(h,0,-4),(h,g,-1),ZERO],'reverse',objective)
    strict=optimize([(h,0,0),(h,0,4),pos,(h,g,abs(g))],'straddle',objective)
    # Include the best strict fit as an admissible direction-only solution.
    if objective(strict)>objective(pos)+1e-8: pos=optimize([strict,pos],'candidate',objective)
    cur=lambda q:objective(q,True)
    immediate=optimize([blind,(h,0,4),pos,ZERO],'candidate',cur)
    fits={'rival':blind,'candidate':pos,'reverse':neg,'free':max([pos,neg],key=objective),
          'straddle':strict,'neutral':ZERO,'literal':(0,0,4),'literal_reverse':(0,0,-4),
          'immediate':immediate,'immediate_at_candidate':pos}
    assert objective(pos)>=objective(blind)-1e-7 and objective(neg)>=objective(blind)-1e-7
    return {a:dict(q=list(q),log2_coefficients=(np.array(q)*.25).tolist(),
                   exponents=exponents(q)[1:].tolist(),objective=objective(q,a.startswith('immediate')))
            for a,q in fits.items()}


def person(i):
    data,archive=c.inputs()
    obs,paddle,width=data.obs[i],data.paddle[i],data.width[i]
    feat=c.features(obs,paddle,width);kind=categories(feat)
    out={arm:np.full(kind.shape,np.nan) for arm in ARMS}
    bin_id=np.full(kind.shape,-1,np.int8)
    folds=[]
    for f,old in enumerate(archive[i]['folds']):
        train,test=c.fold_masks(f)
        assert np.flatnonzero(test).tolist()==old['test_blocks']
        sd=old['noise_sd'];params=old['params']
        fits=fit_problem(obs[train],paddle[train],kind[train],sd,params)
        score=c.paper_scorer(obs[test],paddle[test],params)
        for arm,rec in fits.items():
            aim=targets(obs[test],kind[test],sd,rec['q'],arm.startswith('immediate'))
            out[arm][test]=score(aim)
            rec['heldout_nll']=-out[arm][test].mean()
        assert abs(fits['neutral']['heldout_nll']-old['heldout_log_loss'])<1e-8
        assert abs(fits['neutral']['objective']-old['train_log_likelihood'])<1e-7
        training=feat['size'][train][kind[train]>=2]
        bounds=np.quantile(training,[1/3,2/3])
        b=np.searchsorted(bounds,feat['size'][test],side='right').astype(np.int8)
        b[kind[test]<2]=-1
        bin_id[test]=b
        folds.append(dict(fold=f,test_blocks=old['test_blocks'],sd=sd,params=params,
                          severity_cuts=bounds.tolist(),models=fits))
    assert all(np.isfinite(v).all() for v in out.values())
    write(WORK/f'{i:02}.json',dict(subject=data.ids[i],folds=folds))
    np.savez_compressed(WORK/f'{i:02}.npz',**out,kind=kind,severity_bin=bin_id)
    print(f'Fixed {i+1}/30',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--person',type=int);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for i in ([args.person] if args.person is not None else range(30)):
        if not (args.resume and (WORK/f'{i:02}.npz').exists()): person(i)
