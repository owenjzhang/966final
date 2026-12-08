"""Direct change-point transfer. Run from this directory using python3 -B run.py."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.special import erf,i0e,i1e
from scipy.optimize import brentq,minimize_scalar

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"replication"))
from evaluate import load, wrap, paired
SD=(5,6,8,10,13,17,22,28,36,46,60)
NAMES=("orthodox","paddle","transient","motor")
ARMS=tuple(f"{setting}_{kind}" for setting in ("fixed","profiled") for kind in NAMES)
arr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
def native():
    lib=HERE/"cp.dylib"
    if not lib.exists() or lib.stat().st_mtime<(HERE/"cp.cpp").stat().st_mtime:
        subprocess.run(["clang++","-std=c++17","-O3","-shared","-fPIC","-I",str(HERE.parents[2]/"core"),str(HERE/"cp.cpp"),"-o",str(lib)],check=True)
    c=ctypes.CDLL(str(lib))
    c.aims.argtypes=[arr,arr,ctypes.c_int,ctypes.c_int,ctypes.c_double,arr]
    c.cv.argtypes=[arr,arr,arr,arr,arr]
    c.aims.restype=c.cv.restype=None
    return c
def aims(c,obs,pad,sd):
    out=np.empty((*obs.shape,3))
    c.aims(np.ascontiguousarray(obs),np.ascontiguousarray(pad),obs.size//100,100,sd,out)
    return out
def make_aims():
    _,data,_=load("change-point-env")
    c=native()
    result=np.empty((len(SD),30,15,100,3))
    for i,sd in enumerate(SD):
        result[i]=aims(c,data[:,:,:,0],data[:,:,:,1],sd)
        print("targets",sd,flush=True)
    assert np.all(result[:,:,:,0,:]==result[:,:,:,0,0,None])
    np.save(HERE/"target_grid.npy",result)
def logvm_deg(angle,k):
    return -2*k*np.sin(np.deg2rad(angle)/2)**2-np.log(360*i0e(k))
def kappa(sd):
    target=np.exp(-.5*np.deg2rad(sd)**2)
    return brentq(lambda k:i1e(k)/i0e(k)-target,.001,1e7)
def movement(diff,stay,params):
    sigma,lapse,sd=params
    p=(1-lapse)*erf(diff/(np.sqrt(2)*sigma))/erf(180/(np.sqrt(2)*sigma))
    with np.errstate(divide="ignore"):
        return np.log1p(-p)+stay,np.log(p),kappa(sd)
def score(m,act,shift):
    logstay,logmove,k=m
    return np.logaddexp(logstay,logmove+logvm_deg(act-shift,k))
def train_gain(train,m,act,target):
    tr=np.broadcast_to(train[:,None],target.shape).copy()
    tr[:,0]=False
    s,l,k=m
    m=(s[tr],l[tr],k)
    action=act[tr]
    goal=target[tr]
    def cost(g):
        return -score(m,action,g*goal).sum()
    grid=np.linspace(0,2,17)
    vals=[cost(g) for g in grid]
    j=np.argmin(vals)
    best=(vals[j],grid[j])
    for j in range(1,16):
        if vals[j]<=min(vals[j-1],vals[j+1]):
            fit=minimize_scalar(cost,bounds=(grid[j-1],grid[j+1]),method="bounded",options=dict(xatol=1e-7))
            best=min(best,(fit.fun,fit.x))
    return float(best[1])
def evaluate():
    ids,data,integ=load("change-point-env")
    grid=np.load(HERE/"target_grid.npy",mmap_mode="r")
    c=native()
    ll={a:np.zeros((30,15,99)) for a in ARMS}
    centers={a:np.zeros((30,15,99)) for a in ARMS}
    records=[]
    for i,participant in enumerate(ids):
        obs,pad=data[i,:,:,0],data[i,:,:,1]
        diff=abs(wrap(obs[:,:-1]-pad[:,:-1]))
        act=wrap(pad[:,1:]-pad[:,:-1])
        stay=logvm_deg(act,3283.)
        base=np.empty((len(SD),5))
        pars=np.empty((len(SD),5,3))
        for j in range(len(SD)):
            cs=np.cos(np.deg2rad(pad[:,1:]-grid[j,i,:,:-1,0]))
            c.cv(diff,stay,cs,base[j],pars[j])
        folds=[]
        for f in range(5):
            test=np.arange(15)%5==f
            train=~test
            ix=base[:,f].argmax()
            params=pars[ix,f]
            m=movement(diff,stay,params)
            best={}
            opening=grid[ix,i,:,0,0]
            for j in range(len(SD)):
                for arm_index,kind in enumerate(NAMES):
                    loc=grid[j,i,:,:-1,arm_index%3].copy()
                    loc[:,0]=opening
                    shift=wrap(loc-pad[:,:-1])
                    g=1.
                    if kind=="motor":
                        g=train_gain(train,m,act,shift)
                        shift[:,1:]*=g
                    val=score(m,act,shift)
                    value=float(val[train].sum())
                    for setting in (("fixed","profiled") if j==ix else ("profiled",)):
                        arm=setting+"_"+kind
                        if arm not in best or value>best[arm]["train_ll"]+1e-9:
                            best[arm]=dict(sd=SD[j],gain=g,train_ll=value)
                            ll[arm][i,test]=val[test]
                            centers[arm][i,test]=(pad[test,:-1]+shift[test])%360
            assert abs(best["fixed_orthodox"]["train_ll"]-base[ix,f])<1e-6
            assert all(np.max(np.abs(ll[k][i,test,0]-ll["fixed_orthodox"][i,test,0]))<1e-10 for k in ARMS)
            folds.append(dict(fold=f,test_blocks=np.flatnonzero(test).tolist(),orthodox_sd=SD[ix],decoder=params.tolist(),models=best))
        records.append(dict(id=participant,folds=folds))
    out=dict(means={k:float(-v.mean()) for k,v in ll.items()},participants=records,sd_grid=SD,integrity=integ,contrasts={},separation={})
    for setting in ("fixed","profiled"):
        for a,b in (("paddle","orthodox"),("paddle","transient"),("paddle","motor"),("motor","orthodox"),("transient","orthodox")):
            left,right=setting+"_"+a,setting+"_"+b
            diff=ll[left]-ll[right]
            key=left+"_over_"+b
            out["contrasts"][key]=dict(**paired(diff.mean(axis=(1,2))),participant_differences=diff.mean(axis=(1,2)).tolist())
            sep=abs(wrap(centers[left]-centers[right]))
            out["separation"][key]=dict(mean=float(sep.mean()),median=float(np.median(sep)),p90=float(np.quantile(sep,.9)),over_1deg=int((sep>1).sum()))
    assert all(np.isfinite(v).all() for v in ll.values())
    (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    np.savez_compressed(HERE/"heldout.npz",ids=ids,**ll)
    np.savez_compressed(HERE/"centers.npz",ids=ids,**centers)
    print(out["means"],flush=True)
    for k,v in out["contrasts"].items():
        print(k,v["mean"],v["ci95"],v["improved"],flush=True)
if __name__=="__main__":
    make_aims()
    evaluate()
