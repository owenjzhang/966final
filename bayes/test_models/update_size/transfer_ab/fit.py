"""Pooled free A,B in the change-point cohort; all fitting on training blocks."""
import os
for k in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import ctypes
import json
import subprocess
import sys
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erf,i0e
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"transfer"))
import run as old
from common import move_kappa
from evaluate import paired

@lru_cache(None)
def native():
    lib=HERE/"continuous.dylib"; src=HERE/"continuous.cpp"
    if not lib.exists() or max(src.stat().st_mtime,(old.CP/"cp.cpp").stat().st_mtime)>lib.stat().st_mtime:
        subprocess.run(["clang++","-O3","-std=c++17","-shared","-fPIC","-I",str(HERE.parents[2]/"core"),str(src),"-o",str(lib)],check=True)
    c=ctypes.CDLL(str(lib));a=lambda dt:np.ctypeslib.ndpointer(dtype=dt,flags="C_CONTIGUOUS")
    c.create.argtypes=[a(np.float64),a(np.int8),a(np.int32),ctypes.c_int,ctypes.c_int];c.create.restype=ctypes.c_void_p
    c.destroy.argtypes=[ctypes.c_void_p];c.destroy.restype=None
    c.continuous.argtypes=[ctypes.c_void_p,ctypes.c_double,ctypes.c_double,a(np.float64)];c.continuous.restype=None
    return c

class Batch:
    def __init__(self,data,cat,indices,fold):
        self.index=indices
        i,b=indices.T
        cal=[old.ARCHIVE[s]["folds"][j%5 if fold is None else fold] for s,j in indices]
        obs,pad,_=np.moveaxis(data[i,b],-1,0)
        self.pad=pad[:,1:]
        self.cat=cat[i,b]
        sd=np.array([q["orthodox_sd"] for q in cal],np.int32)
        self.ptr=native().create(np.ascontiguousarray(obs[:,:-1]),np.ascontiguousarray(self.cat),sd,len(sd),99)
        sigma,lapse,width=np.transpose([q["decoder"] for q in cal])[:,:,None]
        self.k=np.array([move_kappa(float(w)) for w in width[:,0]])[:,None]
        err=abs((obs[:,:-1]-pad[:,:-1]+180)%360-180)
        prob=(1-lapse)*erf(err/(np.sqrt(2)*sigma))/erf(180/(np.sqrt(2)*sigma))
        with np.errstate(divide="ignore"):
            self.stay=np.log1p(-prob)-np.log(360*i0e(3283))-2*3283*np.sin(np.deg2rad(pad[:,1:]-pad[:,:-1])/2)**2
            self.move=np.log(prob)-np.log(360*i0e(self.k))
        self.shape=self.pad.shape
    def score(self,a,b):
        out=np.empty(self.shape)
        native().continuous(self.ptr,a,b,out)
        return np.logaddexp(self.stay,self.move-2*self.k*np.sin(np.deg2rad(self.pad-out)/2)**2)
    def close(self):
        native().destroy(self.ptr)

def optimize(batch):
    @lru_cache(None)
    def objective(x,y):
        if not np.isfinite(x+y) or max(x,y)>700 or min(x,y)<-700:return np.inf
        return -float(batch.score(np.exp(x),np.exp(y)).sum())
    eq=minimize_scalar(lambda x:objective(x,x),bracket=(-.45,.35),method="brent",options={"xtol":.001,"maxiter":70})
    pc=min([(0.,objective(0.,0.)),(float(eq.x),float(eq.fun))],key=lambda q:q[1])
    models={"unity":(0.,0.),"equal":(pc[0],pc[0])}
    seeds=[(pc[0],pc[0]),(.60,-.60),(-.60,.60)]
    runs=[]
    for x in seeds:
        z=np.array(x)
        # Explicit simplex avoids tiny initial steps on the quantized location score.
        simplex=np.stack((z,z+[.32,0],z+[0,.32]))
        res=minimize(lambda p:objective(float(p[0]),float(p[1])),x,method="Nelder-Mead",
                     options=dict(initial_simplex=simplex,xatol=.0015,fatol=.005,maxiter=125))
        runs.append({"start_log":z.tolist(),"end_log":res.x.tolist(),"train_nll_sum":float(res.fun),"nfev":int(res.nfev),"success":bool(res.success)})
    candidates=[models["unity"],models["equal"]]+[tuple(q["end_log"]) for q in runs]
    models["free"]=min(candidates,key=lambda p:objective(*p))
    result={k:dict(a=float(np.exp(x)),b=float(np.exp(y)),train_ll=-objective(x,y)) for k,(x,y) in models.items()}
    assert result["free"]["train_ll"]>=result["equal"]["train_ll"]>=result["unity"]["train_ll"]
    return dict(models=result,runs=runs,trials=int(batch.pad.size),function_evaluations=objective.cache_info().misses,
                over=int((batch.cat==2).sum()),under=int((batch.cat==3).sum()))

def main():
    ids,data,_=old.load("change-point-env")
    assert ids==[q["id"] for q in old.ARCHIVE]
    cat=old.category(data[:,:,:,0],data[:,:,:,1],data[:,:,:,2])
    ix=np.array([(i,b) for i in range(30) for b in range(15)],int)
    held={k:np.empty((30,15,99)) for k in ("free","equal","unity")}
    fits=[]
    for f in range(5):
        te=ix[:,1]%5==f
        training=Batch(data,cat,ix[~te],f)
        result=optimize(training);training.close()
        testing=Batch(data,cat,ix[te],f)
        for k,p in result["models"].items():
            v=testing.score(p["a"],p["b"])
            held[k][tuple(testing.index.T)]=v
            p["test_loss"]=float(-v.mean())
        testing.close()
        result["fold"]=f
        fits.append(result)
        (HERE/"folds.json").write_text(json.dumps(fits,indent=2)+"\n")
        print("fold",f,result["models"],flush=True)
    full=Batch(data,cat,ix,None)
    descriptive=optimize(full);full.close()
    output=dict(folds=fits,descriptive_all_blocks=descriptive,mean_training_estimates={k:{n:float(np.mean([fold["models"][k][n] for fold in fits])) for n in ("a","b")} for k in held},means={k:float(-v.mean()) for k,v in held.items()},contrasts={})
    for a,b in (("free","equal"),("free","unity"),("equal","unity")):
        d=(held[a]-held[b]).mean(axis=(1,2))
        output["contrasts"][a+"_over_"+b]=dict(**paired(d),participant_differences=d.tolist())
    path=old.HERE/"fitted_heldout.npz"
    with np.load(path) as neutral:
        assert list(neutral["ids"])==ids
        err=float(np.max(abs(held["unity"]-neutral["neutral"])))
    assert err<1e-8
    output["neutral_replay_error"]=err
    np.savez_compressed(HERE/"heldout.npz",ids=ids,**held)
    (HERE/"results.json").write_text(json.dumps(output,indent=2)+"\n")
    print("complete",descriptive["models"],output["means"],{k:(v["mean"],v["ci95"]) for k,v in output["contrasts"].items()},flush=True)
if __name__=="__main__":main()
