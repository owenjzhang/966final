"""Exact change-point transfer of the temporally lagged update-size comparison."""
import os
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from functools import lru_cache
import ctypes
import json
import sys
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"belief_round"
sys.path.insert(0,str(HERE.parent))
import common as c
sys.path.insert(0,str(BASE/"replication"))
from evaluate import load, paired
CP=BASE/"paddle_prior_transfer"
ARCHIVE=json.loads((CP/"results.json").read_text())["participants"]
FIX=("neutral","literal","literal_reverse")
FITS=("blind","user","reverse","free","straddle","immediate","immediate_yoked")
NAMES=FIX+FITS
ZERO=(0,0,0)
WORK=HERE/"work"
WORK.mkdir(exist_ok=True)

@lru_cache(None)
def native():
    src=HERE/"weighted.cpp"
    lib=WORK/"weighted.dylib"
    if not lib.exists() or lib.stat().st_mtime<max(src.stat().st_mtime,(CP/"cp.cpp").stat().st_mtime):
        subprocess.run(["clang++","-O3","-std=c++17","-shared","-fPIC","-I",str(HERE.parents[2]/"core"),str(src),"-o",str(lib)],check=True)
    obj=ctypes.CDLL(str(lib))
    arr=lambda dtype:np.ctypeslib.ndpointer(dtype=dtype,flags="C_CONTIGUOUS")
    obj.cp_trajectory.argtypes=[arr(np.float64),arr(np.int8),ctypes.c_int,ctypes.c_int,ctypes.c_double,arr(np.int32),arr(np.int32),arr(np.float64)]
    obj.cp_trajectory.restype=None
    return obj
def category(obs,pad,width):
    g=c.features(obs,pad,width)
    return np.ascontiguousarray(np.select([g["over"],g["under"],g["miss"]],[2,3,1],default=0),dtype=np.int8)
def trajectory(obs,cat,sd,h,g,z,transient=False):
    obs=np.ascontiguousarray(obs,dtype=float)
    q=np.array((0,h,g+z,g-z),np.int32)
    r=np.array((0,h,g,g),np.int32) if transient else q
    assert np.max(np.abs(q))<=8 and np.max(np.abs(r))<=8
    aim=np.empty_like(obs)
    native().cp_trajectory(obs,cat,obs.size//obs.shape[-1],obs.shape[-1],sd,q,r,aim)
    return aim
def valid(v,kind):
    h,g,z=v
    if max(abs(h),abs(g+z),abs(g-z))>8: return False
    if kind=="blind": return z==0
    if kind=="reverse": return z<=0
    return z>=0 and (kind!="straddle" or abs(g)<=z)
def search(obj,seeds,kind):
    best=max((v for v in seeds if valid(v,kind)),key=obj)
    axes=((1,0,0),(0,1,0)) if kind=="blind" else ((1,0,0),(0,1,0),(0,0,1),(0,1,1),(0,1,-1))
    for step in (4,2,1):
        while True:
            options=[best]
            for axis in axes:
                for s in (-step,step):
                    v=tuple(a+s*b for a,b in zip(best,axis))
                    if valid(v,kind): options.append(v)
            new=max(options,key=obj)
            if obj(new)<=obj(best)+1e-8: break
            best=new
    return best

def subject(i,data,stage):
    obs,pad,width=np.moveaxis(data[i],-1,0)
    cat=category(obs,pad,width)
    beams=np.ascontiguousarray(obs[:,:-1])
    folders=ARCHIVE[i]["folds"]
    arms=FIX if stage=="literal" else NAMES
    held={k:np.empty((15,99)) for k in arms}
    rec=[None]*5
    for sd in sorted(set(f["orthodox_sd"] for f in folders)):
        @lru_cache(None)
        def target(v,immediate):
            return trajectory(beams,cat,sd,*v,transient=immediate and v[-1]!=0)
        for f,fold in enumerate(folders):
            if sd!=fold["orthodox_sd"]: continue
            tr,te=c.fold_masks(f)
            assert fold["test_blocks"]==np.flatnonzero(te).tolist()
            score=c.paper_scorer(obs,pad,fold["decoder"])
            @lru_cache(None)
            def value(v,immediate=False):
                ll=score(target(v,immediate))
                penalty=2*np.log(2)**2*np.dot(v,v)/16.
                return float(ll[tr].sum()-penalty)
            settings={"neutral":ZERO,"literal":(0,0,4),"literal_reverse":(0,0,-4)}
            if stage!="literal":
                blind=search(value,[ZERO,(0,-4,0),(0,4,0)],"blind")
                for k,s in (("user",1),("reverse",-1)):
                    settings[k]=search(value,[blind,ZERO,(0,0,4*s),(blind[0],0,4*s)],k)
                settings["blind"]=blind
                settings["free"]=max([settings["user"],settings["reverse"]],key=value)
                settings["straddle"]=search(value,[ZERO,(0,0,4),settings["user"]],"straddle")
                obj=lambda v:value(v,True)
                settings["immediate"]=search(obj,[blind,ZERO,settings["user"],(0,0,4)],"user")
                settings["immediate_yoked"]=settings["user"]
            rec[f]={}
            for k,v in settings.items():
                imm=k.startswith("immediate")
                ll=score(target(v,imm))
                held[k][te]=ll[te]
                rec[f][k]=dict(h=v[0]/4,g=v[1]/4,z=v[2]/4,over_beta=2**((v[1]+v[2])/4),under_beta=2**((v[1]-v[2])/4),unclassified_beta=2**(v[0]/4),train_penalized=value(v,imm))
                if k=="neutral":
                    assert abs(ll[tr].sum()-fold["models"]["fixed_orthodox"]["train_ll"])<1e-6
            value.cache_clear()
        target.cache_clear()
    for k in arms:
        assert np.isfinite(held[k]).all()
    np.savez_compressed(WORK/f"{stage}-{i}.npz",**held)
    (WORK/f"{stage}-{i}.json").write_text(json.dumps(rec))
    print(stage,i+1,flush=True)

def collect(ids,data,stage):
    names=FIX if stage=="literal" else NAMES
    held={k:np.stack([np.load(WORK/f"{stage}-{i}.npz")[k] for i in range(30)]) for k in names}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in held.values())
    cats=category(data[:,:,:,0],data[:,:,:,1],data[:,:,:,2])
    assert not np.any(cats[:,:,:2]>=2)
    records=[json.loads((WORK/f"{stage}-{i}.json").read_text()) for i in range(30)]
    pairs=[("literal","neutral"),("literal_reverse","neutral"),("literal","literal_reverse")]
    if stage!="literal":
        pairs += [("user","blind"),("reverse","blind"),("user","reverse"),("free","blind"),("straddle","blind"),("blind","neutral"),("user","neutral"),("user","immediate"),("user","immediate_yoked")]
    contrasts={}
    for a,b in pairs:
        diff=(held[a]-held[b]).mean(axis=(1,2))
        s=paired(diff)
        s.update(ties=int((abs(diff)<1e-12).sum()),improved=int((diff>1e-12).sum()),worse=int((diff < -1e-12).sum()),participant_differences=diff.tolist())
        contrasts[a+"_over_"+b]=s
    out=dict(n=44550,ids=ids,means={k:float(-v.mean()) for k,v in held.items()},scores_unit="nats per next paddle location, density per degree",contrasts=contrasts,folds=records,counts=np.bincount(cats.flatten(),minlength=4).tolist())
    if stage!="literal":
        for key in FITS:
            folds=[f[key] for p in records for f in p]
            out.setdefault("fitted",{})[key]=dict(median={k:float(np.median([f[k] for f in folds])) for k in ("h","g","z","over_beta","under_beta","unclassified_beta")},strict_straddle=sum(f["over_beta"]>1 and f["under_beta"]<1 for f in folds),nonzero_sign=sum(f["z"]!=0 for f in folds),any_boundary=sum(any(v in (.25,4) for v in (f["over_beta"],f["under_beta"],f["unclassified_beta"])) for f in folds))
    np.savez_compressed(HERE/(stage+"_heldout.npz"),ids=ids,**held)
    (HERE/(stage+"_results.json")).write_text(json.dumps(out,indent=2)+"\n")
    print(out["means"])
    for k,v in contrasts.items(): print(k,v["mean"],v["ci95"],v["improved"],flush=True)

if __name__=="__main__":
    stage=sys.argv[1]
    ids,data,_=load("change-point-env")
    assert ids==[a["id"] for a in ARCHIVE]
    for i in range(30): subject(i,data,stage)
    collect(ids,data,stage)
