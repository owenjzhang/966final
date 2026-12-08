"""Matched posterior coarsening for closed-loop A2 forecasts."""
import ctypes
import json
import os
from pathlib import Path
from functools import lru_cache
import subprocess
import sys
import tempfile
HERE=Path(__file__).resolve().parent
BAYES=HERE.parents[2]
BUILD=HERE/".build"
BUILD.mkdir(exist_ok=True)
for k in ("TEMP","TMP","TMPDIR","CLANG_MODULE_CACHE_PATH","XDG_CACHE_HOME"):
    os.environ[k]=str(BUILD)
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
tempfile.tempdir=str(BUILD)
sys.dont_write_bytecode=True
sys.path.insert(0,str(BAYES))
import numpy as np
from core import engine,rule
from models.tolerance_zone import evaluate as tz
engine.BUILD_DIR=BUILD
GRID=(0.,.01,.05,.15,.35,.6,1.)
BLOCK=np.arange(15)
ARMS={"durable":(0,0),"immediate":(1,0),"centered":(0,1),"fixed90":(0,2)}
ARCH=BAYES/"test_models/width_as_evidence"
CAL=BAYES/"test_models/belief_round/calibration"
ENVS=("fitted","documented")
READOUTS=("mean","utility")

@lru_cache(None)
def native():
    src=HERE/"compress.cpp"
    dest=BUILD/"compress.dylib"
    deps=[src,*(BAYES/"core"/s for s in engine.SOURCES)]
    if not dest.exists() or dest.stat().st_mtime<max(s.stat().st_mtime for s in deps):
        subprocess.run([*engine.COMPILE,"-fno-access-control","-I",str(BAYES/"core"),str(src),"-o",str(dest)],check=True)
    lib=ctypes.CDLL(str(dest))
    v=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    i,d=ctypes.c_int,ctypes.c_double
    lib.trajectories.argtypes=[v,v,v,i,i,d,d,d,i,i,v,v,v,ctypes.POINTER(i)]
    lib.trajectories.restype=i
    lib.coarsen.argtypes=[v,i,d,i,d]
    lib.coarsen.restype=None
    return lib

def targets(o,p,w,lo,hi,a,mode,region,return_width=False):
    mean,utility,optimal_width=(np.empty_like(o) for _ in range(3))
    fallback=ctypes.c_int(0)
    r=native().trajectories(o,p,w,*o.shape,lo,hi,a,mode,region,mean,utility,optimal_width,ctypes.byref(fallback))
    assert r==0 and np.isfinite(mean).all() and np.isfinite(utility).all()
    return (mean,utility,optimal_width) if return_width else (mean,utility,fallback.value)

def score(tr,d,aim,params):
    delta=engine.circ_diff(aim[None,:,:-1],d.paddle[:,:,:-1])
    inside=np.sign(delta)*np.minimum(abs(delta),tr.half)
    model=rule.Rule(*tz.gate(tr),*tz.aim(tr,inside,delta-inside),tz.AIM_STARTS,execution="minimum")
    theta=rule.inner(model,[params[k] for k in model.names])
    return rule.log_density(model,theta,model.rows(0,BLOCK,tr)).reshape(15,99)

def run_person(index,data,archived,calibrated,baseline):
    o,p,w=data.obs[index],data.paddle[index],data.width[index]
    d=engine.Data([data.ids[index]],*(arr[index:index+1] for arr in (data.obs,data.paddle,data.width,data.hit)))
    tr=rule.Trials(d)
    assert data.ids[index]==archived["subject"]==calibrated["participant"]
    fallback_total=0
    @lru_cache(None)
    def at(lo,hi,a,mode,region):
        nonlocal fallback_total
        x,y,n=targets(o,p,w,lo,hi,a,mode,region)
        fallback_total+=n
        return x,y
    rows=[]
    output={}
    def store(name,test,x):
        if name not in output:
            output[name]=np.full((15,99),np.nan)
        output[name][test]=x[test,:99]
    maxerr=0.
    for env in ENVS:
        for f in range(5):
            r=archived["A2"]["no_cue"]["folds"][f] if env=="fitted" else calibrated["folds"][f]
            lo,hi=(r["noise_sd_low"],r["noise_sd_high"]) if env=="fitted" else (10.,30.)
            train=BLOCK[BLOCK%5!=f]
            test=BLOCK[BLOCK%5==f]
            assert r["test_blocks"]==test.tolist()
            par=r["params"]
            row=dict(env=env,fold=f,test=test.tolist(),sd=[lo,hi],params=par,readouts={})
            for j,readout in enumerate(READOUTS):
                base=at(lo,hi,0.,0,0)[j]
                nlp=score(tr,d,base,par)
                prefix=env+"_"+readout+"_"
                for suffix,x in (("ordinary_lp",nlp),("ordinary_aim",base)):
                    store(prefix+suffix,test,x)
                if j==1:
                    maxerr=max(maxerr,float(abs(nlp[test]-baseline[env][index,test]).max()))
                    assert maxerr<1e-8,maxerr
                selections={}
                grid_stats={}
                for arm,(mode,region) in ARMS.items():
                    best_ll=nlp[train].sum()
                    best=(0.,base,nlp)
                    loss=[float(-best_ll/nlp[train].size)]
                    for a in GRID[1:]:
                        aim=at(lo,hi,a,mode,region)[j]
                        lp=score(tr,d,aim,par)
                        ll=lp[train].sum()
                        loss.append(float(-ll/nlp[train].size))
                        if ll>best_ll+1e-8:
                            best_ll=ll
                            best=(a,aim,lp)
                    a,aim,lp=best
                    selections[arm]=dict(strength=a,train_ll=float(best_ll),heldout_nll=-float(lp[test].mean()),train_grid_nll=loss)
                    store(prefix+arm+"_lp",test,lp)
                    store(prefix+arm+"_aim",test,aim)
                a=selections["durable"]["strength"]
                for arm,mode in (("frozen_immediate",1),("last_only",2)):
                    aim=at(lo,hi,a,mode,0)[j] if a else base
                    store(prefix+arm+"_aim",test,aim)
                    store(prefix+arm+"_lp",test,score(tr,d,aim,par))
                for name,mode in (("durable",0),("immediate",1),("last_only",2)):
                    store(prefix+name+"_35_aim",test,at(lo,hi,.35,mode,0)[j])
                row["readouts"][readout]=selections
            rows.append(row)
    assert all(np.isfinite(v).all() for v in output.values())
    np.savez_compressed(BUILD/f"{index:02}.npz",**output)
    (BUILD/f"{index:02}.json").write_text(json.dumps(dict(subject=data.ids[index],folds=rows,archive_max=maxerr,
                          circular_fallback_calls=fallback_total),allow_nan=False))
    at.cache_clear()

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--resume",action="store_true")
    p.add_argument("--person",type=int)
    args=p.parse_args()
    a=json.loads((ARCH/"results.json").read_text())["subjects"]
    c=json.loads((CAL/"environment_results.json").read_text())["subjects"]
    data=engine.load_data()
    with np.load(ARCH/"heldout.npz") as x,np.load(CAL/"environment_heldout.npz") as y:
        base=dict(fitted=x["A2_no_cue"],documented=y["calibrated_lp"])
    for i in range(30) if args.person is None else [args.person]:
        if not (args.resume and (BUILD/f"{i:02}.json").exists()):
            run_person(i,data,a[i],c[i],base)
        print(f"Participant {i+1}/30",flush=True)
    if args.person is None:
        from report import aggregate
        aggregate(data)
if __name__=="__main__":
    main()
