"""Precision-conditioned feedback attribution with a prospectively inferred action mode."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path
from functools import lru_cache

HERE=Path(__file__).resolve().parent
BAYES=HERE.parents[2]
WORK=HERE/'.work'
WORK.mkdir(exist_ok=True)
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
for k in ('TMPDIR','TMP','TEMP','XDG_CACHE_HOME','CLANG_MODULE_CACHE_PATH'):
    os.environ[k]=str(WORK)
sys.dont_write_bytecode=True
sys.path.insert(0,str(BAYES))
import numpy as np
from scipy.special import i0e,erf,expit
from core import engine
engine.BUILD_DIR=WORK
FOLD=np.arange(15)%5
ARCH=BAYES/'test_models/visible_target/author_gain'
ARMS=('neutral','main','immediate','stored','positive','negative','lagged','stored_at_immediate')


def write(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


@lru_cache(None)
def native():
    name=WORK/'attribution.dylib'
    src=HERE/'attribution.cpp'
    if not name.exists() or name.stat().st_mtime<max(p.stat().st_mtime for p in (src,*(BAYES/'core'/s for s in engine.SOURCES))):
        subprocess.run([*engine.COMPILE,'-I',str(BAYES/'core'),'-fno-access-control',str(src),'-o',str(name)],check=True)
    fn=ctypes.CDLL(str(name)).trajectory
    v=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    u=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    fn.argtypes=[v,u,ctypes.c_int,ctypes.c_int,ctypes.c_double,v,v,v]
    fn.restype=None
    return fn


@lru_cache(None)
def inputs():
    data=engine.load_data()
    profile=json.loads((ARCH/'observer_results.json').read_text())['subjects']
    authors=json.loads((BAYES/'models/constant_noise/results.json').read_text())['subjects']
    assert data.ids==[r['subject'] for r in profile]==[r['subject'] for r in authors]
    return data,profile,authors


def vm(error,k):
    return k*(np.cos(np.deg2rad(error))-1.)-np.log(360.*i0e(k))


def decoder(obs,paddle,gate,theta):
    move=engine.circ_diff(paddle[:,1:],paddle[:,:-1])
    err=abs(engine.circ_diff(obs[:,:-1],paddle[:,:-1]))
    scale=gate['sigma_resp']*np.sqrt(2.)
    chance=(1.-gate['p_stay_lapse'])*erf(err/scale)/erf(180./scale)
    logmove=np.full_like(chance,-np.inf)
    np.log(chance,out=logmove,where=chance>0.)
    stay=np.log1p(-chance)+vm(move,3283.)
    gain,g2,w1,w2,wm=theta
    assert gain==g2
    k=3283./(1.+np.exp(2.*np.array([w1,w2])))
    mix=expit(wm) if wm>=-25 else 0.
    shares=np.array([1.-mix,mix])
    def joint(aim):
        residual=move-gain*engine.circ_diff(aim,paddle[:,:-1])
        j=[]
        for weight,kap in zip(shares,k):
            j.append(logmove+np.log(weight)+vm(residual,kap) if weight else np.full_like(move,-np.inf))
        return np.stack([stay,*j])
    def score(aim):
        j=joint(aim)
        return np.logaddexp(j[0],np.logaddexp(j[1],j[2]))
    def precision(aim):
        j=joint(aim)
        tight=int(np.argmax(k))
        return np.logaddexp(j[0],j[1+tight])-j[2-tight]
    return score,precision


def covariates(obs,paddle,hit,sd,gate,theta,train):
    ordinary=np.stack([engine.ideal_locations(o,h,engine.constant_noise(sd)) for o,h in zip(obs,hit)])[:,:-1]
    _,precision=decoder(obs,paddle,gate,theta)
    # The t-1 response density describes P_t. Shift before combining it with X_t.
    precision_odds=precision(ordinary)[:,:-1]
    prior_precision=expit(precision_odds)
    innovation=abs(engine.circ_diff(obs[:,1:-1],ordinary[:,:-1]))
    cutlog=float(np.median(precision_odds[train]))
    cutp=float(expit(cutlog))
    cuts=float(np.median(innovation[train]))
    high=precision_odds>cutlog
    surprising=innovation>cuts
    # Bits 0,1,2 are surprise, precision, and miss; bits 3-4 encode previous precision.
    code=np.full(ordinary.shape,24,np.uint8)
    lag=np.full(high.shape,2,np.uint8)
    lag[:,1:]=high[:,:-1]
    code[:,1:]=(1-hit[:,1:-1])*4+high*2+surprising+8*lag
    return ordinary,code,np.pad(prior_precision,((0,0),(1,0)),constant_values=.5),np.pad(innovation,((0,0),(1,0))),cutp,cuts


@lru_cache(None)
def weights(parameters,mode):
    a,b,c,d=parameters
    code=np.arange(24)
    miss=((code%8)//4).astype(float)
    precise=(code//2)%2-.5
    surprise=code%2-.5
    main=a*miss+b*precise+c*surprise
    effect=miss*precise*d
    if mode=='lagged':
        lag=code//8
        effect=miss*np.where(lag==2,0.,lag-.5)*d
    full=np.exp2(np.r_[main+effect,0.])
    retained=main+effect
    if mode=='immediate': retained=main
    if mode=='transient_precision': retained=main-b*precise
    if mode=='transient_surprise': retained=main-c*surprise
    if mode=='all_transient': retained=np.zeros_like(main)
    return np.exp2(np.r_[retained,0.]),full


def trajectory(obs,code,sd,params,mode):
    ret,read=weights(tuple(params),mode)
    out=np.empty_like(obs,order='C')
    native()(np.ascontiguousarray(obs),np.ascontiguousarray(code),*obs.shape,sd,ret,read,out)
    assert np.isfinite(out).all()
    return out


def search(start,score,coordinates,d_range):
    # Integer lattice in quarter-octaves, progressively reduced to its finest step.
    current=tuple(start)
    low=[-8,-8,-8,d_range[0]]
    high=[8,8,8,d_range[1]]
    best=score(current)
    for step in (2,1):
        for passes in range(12):
            before=current
            for j in coordinates:
                center=current
                for direction in (-1,1):
                    while True:
                        trial=list(current)
                        trial[j]+=direction*step
                        if trial[j]<low[j] or trial[j]>high[j]: break
                        trial=tuple(trial)
                        val=score(trial)
                        if val<=best+1e-8: break
                        current,best=trial,val
                    if current!=center: break
            if current==before: break
    return current


def subject(i):
    data,profile,authors=inputs()
    obs,paddle,hit=data.obs[i],data.paddle[i],data.hit[i]
    saved={k:np.empty((15,99)) for k in (*ARMS,'code','precision_probability','innovation','aim_matched_stored','aim_matched_immediate')}
    folds=[]
    for f,old in enumerate(profile[i]['folds']):
        test=FOLD==f
        assert np.flatnonzero(test).tolist()==old['test_blocks']==authors[i]['folds'][f]['test_blocks']
        gate=authors[i]['folds'][f]['params']
        model=old['one_gain_two_widths']
        sd,theta=model['sd'],model['theta']
        ordinary,code,prob,innov,cutp,cuts=covariates(obs,paddle,hit,sd,gate,theta,~test)
        saved['code'][test]=code[test]
        saved['precision_probability'][test]=prob[test]
        saved['innovation'][test]=innov[test]
        tr=np.ascontiguousarray(obs[~test,:-1]); tc=code[~test]
        score_train=decoder(obs[~test],paddle[~test],gate,theta)[0]
        @lru_cache(None)
        def objective(q,mode):
            if q[3]==0 and mode!='stored': return objective(q,'stored')
            x=np.array(q)*.25
            aim=trajectory(tr,tc,sd,x,mode)
            return score_train(aim).sum()-2.*np.sum((x*np.log(2.))**2)
        null=(0,0,0,0)
        nuisance=search(null,lambda x:objective(x,'stored'),range(3),(0,0))
        def interact(mode,span):
            return search(nuisance,lambda x:objective(x,mode),(3,0,1,2),span)
        fits={'main':('stored',nuisance),'neutral':('stored',null)}
        for mode,arm in [('immediate','immediate'),('stored','stored'),('lagged','lagged')]:
            pos=interact(mode,(0,8)); neg=interact(mode,(-8,0))
            fits[arm]=(mode,max((pos,neg),key=lambda q:objective(q,mode)))
            if mode=='stored':
                fits['positive']=(mode,pos); fits['negative']=(mode,neg)
        fits['stored_at_immediate']=('stored',fits['immediate'][1])
        fold=dict(fold=f,test_blocks=old['test_blocks'],sd=sd,theta=theta,gate=gate,
                  training_median_precision=cutp,training_median_abs_innovation=cuts,models={})
        for arm,(mode,q) in fits.items():
            coeff=np.array(q)*.25
            aim=trajectory(obs[test,:-1],code[test],sd,coeff,mode)
            val=decoder(obs[test],paddle[test],gate,theta)[0](aim)
            saved[arm][test]=val
            if arm in ('immediate','stored_at_immediate'):
                saved['aim_matched_'+('immediate' if arm=='immediate' else 'stored')][test]=aim
            fold['models'][arm]=dict(coeff=coeff.tolist(),objective=objective(q,mode),heldout_nll=-val.mean())
        assert abs(fold['models']['neutral']['heldout_nll']-model['heldout_loss'])<1e-8
        folds.append(fold)
    write(WORK/f'{i:02}.json',dict(subject=data.ids[i],folds=folds))
    np.savez_compressed(WORK/f'{i:02}.npz',**saved)
    print(f'Participant {i+1}/30',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--person',type=int);p.add_argument('--resume',action='store_true');args=p.parse_args()
    engine.library();native()
    for i in ([args.person] if args.person is not None else range(30)):
        if not (args.resume and (WORK/f'{i:02}.npz').exists()): subject(i)
