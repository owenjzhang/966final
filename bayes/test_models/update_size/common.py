"""Shared causal signed-miss geometry, exact observer, and frozen one-width response."""
from functools import lru_cache
from pathlib import Path
import ctypes
import fcntl
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BAYES=HERE.parents[1]
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode=True
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
sys.path.insert(0,str(BAYES))
import numpy as np
from scipy.special import erf,i0e,i1e
from scipy.optimize import brentq
from core import engine
engine.BUILD_DIR=WORK
circ=engine.circ_diff
EPS=1e-9

@lru_cache(None)
def inputs():
    with (WORK/"data.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=engine.load_data()
    archive=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    assert data.ids==[row["subject"] for row in archive]
    return data,archive

def fold_masks(f,nblocks=15):
    if f not in range(5):
        raise ValueError("fold must be 0 through 4")
    test=np.arange(nblocks)%5==f
    return ~test,test

def geometry(obs,paddle,width):
    obs,paddle,width=np.broadcast_arrays(np.asarray(obs,float),np.asarray(paddle,float),np.asarray(width,float))
    if obs.ndim==0 or obs.shape[-1]<1:
        raise ValueError("Pass at least one block trial")
    prev=np.concatenate((paddle[...,:1],paddle[...,:-1]),axis=-1)
    d=circ(paddle,prev);u=circ(obs,prev)
    error=circ(obs,paddle);half=width*.5
    miss=np.abs(error)>=half
    magnitude=np.abs(d)-np.abs(u)
    same=(d*u>0)&(abs(d)>EPS)&(abs(u)>EPS)
    valid=(same & miss & (abs(d)<180.-EPS) & (abs(u)<180.-EPS) & (abs(magnitude)>EPS))
    valid[...,0]=False
    sign=np.where(valid,np.sign(magnitude),0.).astype(np.int8)
    return dict(sign=sign,eligible=valid,miss=miss,catch=~miss,over=sign>0,under=sign<0,prior_move=d,u=u,
                half=half,error=error,gap=np.abs(magnitude),size=np.where(valid,np.maximum(abs(magnitude)-half,0.),0.),
                current_error=error,current_miss=miss)

def features(obs,paddle,width):
    raw=geometry(obs,paddle,width)
    def lag(v):
        # Output j uses reveal j−1. The last raw beam has no scored successor.
        return np.concatenate((np.zeros_like(v[...,:1]),v[...,:-1]),axis=-1)[...,:-1]
    out={k:(v[...,:-1] if k.startswith("current_") else lag(v)) for k,v in raw.items()}
    # A positive width sentinel permits size/half on the cue-free opening report.
    if out["half"].shape[-1]:
        out["half"][...,0]=raw["half"][...,0]
    return out

@lru_cache(None)
def native():
    src=HERE/"common.cpp";lib=WORK/"common.dylib"
    with (WORK/"compile.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stale=not lib.exists() or max(p.stat().st_mtime for p in (src,BAYES/"core/learner.hpp",BAYES/"core/fft360.hpp"))>lib.stat().st_mtime
        if stale:
            pending=WORK/f"common-{os.getpid()}.dylib"
            env=dict(os.environ,TMPDIR=str(WORK),CLANG_MODULE_CACHE_PATH=str(WORK/"clang"))
            subprocess.run([*engine.COMPILE,"-fno-access-control","-I",str(BAYES/"core"),str(src),"-o",str(pending)],env=env,check=True)
            os.replace(pending,lib)
    obj=ctypes.CDLL(str(lib))
    a=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    args=[a,a,a,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,a]
    obj.update_trajectories.argtypes=args;obj.update_trajectories.restype=ctypes.c_int
    obj.kalman_trajectories.argtypes=args;obj.kalman_trajectories.restype=None
    return obj

def _run(obs,sd,beta,retained,drift,approx):
    obs=np.asarray(obs,float);b=np.asarray(beta,float)
    if obs.ndim==0 or not np.isfinite(sd) or sd<=0 or not np.isfinite(drift) or drift<=0:
        raise ValueError("Require trial array, positive observer SD and positive drift")
    if b.ndim and b.shape[-1]==obs.shape[-1]-1 and b.shape[-1]>0:
        obs=obs[...,:-1]
    r=b if retained is None else np.asarray(retained,float)
    if r.ndim and r.shape[-1]==obs.shape[-1]+1:
        r=r[...,:-1]
    obs,b,r=np.broadcast_arrays(obs,b,r)
    if not obs.shape[-1] or not np.isfinite(obs).all() or not np.isfinite(b).all() or not np.isfinite(r).all() or np.any(b<=0) or np.any(r<=0):
        raise ValueError("Finite angles and finite, positive exponents required")
    out=np.empty(obs.shape)
    beams=np.ascontiguousarray(obs%360.)
    raw=np.ascontiguousarray(b)
    mem=raw if retained is None else np.ascontiguousarray(r)
    fn=native().kalman_trajectories if approx else native().update_trajectories
    rc=fn(beams,raw,mem,obs.size//obs.shape[-1],obs.shape[-1],sd,drift,out)
    if rc:
        raise FloatingPointError(f"Invalid Bayesian normalization on flattened row {rc-1}")
    return out

def trajectory(obs,sd,beta,retained=None,drift=15.):
    return _run(obs,sd,beta,retained,drift,False)

def kalman_trajectory(obs,sd,beta,retained=None,drift=15.):
    return _run(obs,sd,beta,retained,drift,True)

@lru_cache(1024)
def move_kappa(sd):
    target=np.exp(-.5*np.deg2rad(sd)**2)
    return brentq(lambda z:i1e(z)/i0e(z)-target,.00001,5e4)

def paper_scorer(obs,paddle,params):
    sigma,lapse,move_sd=([params[key] for key in engine.PARAM_NAMES] if isinstance(params,dict) else params)
    obs,paddle=np.broadcast_arrays(np.asarray(obs,float),np.asarray(paddle,float))
    delta=abs(circ(obs[...,:-1],paddle[...,:-1]))
    p=(1.-lapse)*erf(delta/(np.sqrt(2.)*sigma))/erf(180./(np.sqrt(2.)*sigma))
    # A stable normalized von Mises density per degree.
    stay=3283.*(np.cos(np.deg2rad(circ(paddle[...,1:],paddle[...,:-1])))-1)-np.log(360.*i0e(3283.))
    k=move_kappa(float(move_sd))
    with np.errstate(divide="ignore"):
        logstay=np.log1p(-p)+stay
        logmove=np.log(p)-np.log(360.*i0e(k))
    dest=paddle[...,1:]
    def log_density(aim):
        aim=np.asarray(aim,float)
        if aim.shape[-1]==paddle.shape[-1]:
            aim=aim[...,:-1]
        if aim.shape[-1]!=dest.shape[-1]:
            raise ValueError("Observer length must equal raw trial count or raw trial count minus one")
        return np.logaddexp(logstay,logmove+k*(np.cos(np.deg2rad(circ(dest,aim)))-1))
    return log_density

def paper_score(obs,paddle,aim,params):
    return paper_scorer(obs,paddle,params)(aim)
