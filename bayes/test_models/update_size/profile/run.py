"""Joint training-only response optimization and observer-SD profiling."""
from pathlib import Path
from functools import lru_cache
import json
import ctypes
import os
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor

HERE=Path(__file__).resolve().parent
WORK=HERE/".work";WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent))
import common as c
sys.path.insert(0,str(HERE.parent/"fixed"))
import evaluate as fixed
import numpy as np
from scipy.special import i0e
from scipy.stats import t as student

ARMS=("archive","neutral","blind","user","reverse","free")
ZERO=(0,0,0)
@lru_cache(None)
def optimizer():
    lib=WORK/"response.dylib";src=HERE/"response.cpp"
    if not lib.exists() or max(v.stat().st_mtime for v in (src,c.BAYES/"core/response.hpp"))>lib.stat().st_mtime:
        subprocess.run([*c.engine.COMPILE,"-I",str(c.BAYES/"core"),str(src),"-o",str(lib)],
            env=dict(os.environ,TMPDIR=str(WORK),CLANG_MODULE_CACHE_PATH=str(WORK/"clang")),check=True)
    fn=ctypes.CDLL(str(lib)).refit
    a=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[a,a,a,ctypes.c_int,a];fn.restype=ctypes.c_double
    return fn

@lru_cache(None)
def initial():
    return json.loads((HERE.parent/"fixed/results.json").read_text())["subjects"]

def search(f,grid,starts,arm):
    # Profile SD at each start, then alternate local lattice ascent and complete SD search.
    def sd_best(q):
        return max(grid,key=lambda sd:f(sd,q)[0])
    candidates=[]
    for seed in dict.fromkeys(starts):
        if not fixed.allowed(seed,arm):
            continue
        sd=sd_best(seed);q=seed
        for _ in range(5):
            next_q=fixed.optimize([q],arm,lambda v:f(sd,v)[0])
            next_sd=sd_best(next_q)
            if (sd,q)==(next_sd,next_q):
                break
            q,sd=next_q,next_sd
        candidates.append((sd,q))
    return max(candidates,key=lambda item:f(*item)[0])

def person(s):
    data,archive=c.inputs()
    obs,pad=data.obs[s],data.paddle[s]
    kind=fixed.categories(c.features(obs,pad,data.width[s]))
    vals={a:np.empty((15,99)) for a in ARMS}
    records=[]
    for f,old in enumerate(archive[s]["folds"]):
        train,test=c.fold_masks(f)
        assert list(np.flatnonzero(test))==old["test_blocks"]
        sd0=old["noise_sd"];origparams=old["params"]
        sdgrid=tuple(dict.fromkeys((sd0,.8*sd0,1.25*sd0,8.,17.,30.)))
        obs0=obs[train];pad0=pad[train];kind0=kind[train]
        err=np.ascontiguousarray(abs(c.circ(obs0[:,:-1],pad0[:,:-1])).ravel())
        move=c.circ(pad0[:,1:],pad0[:,:-1])
        stay=np.ascontiguousarray((3283.*(np.cos(np.deg2rad(move))-1.)-np.log(360.*i0e(3283.))).ravel())
        @lru_cache(None)
        def objective(sd,q):
            tar=fixed.targets(obs0,kind0,sd,q,False)
            ce=np.ascontiguousarray(np.cos(np.deg2rad(c.circ(pad0[:,1:],tar))).ravel())
            pars=np.empty(3)
            raw=optimizer()(err,stay,ce,len(err),pars)
            baseline=c.paper_score(obs0,pad0,tar,origparams).sum()
            if baseline>raw+1e-8:
                raw=baseline;pars=np.array([origparams[k] for k in c.engine.PARAM_NAMES])
            penalty=2*(np.log(2)*.25)**2*sum(w*w for w in q)
            return float(raw-penalty),float(raw),pars.tolist()
        a=initial()[s]["folds"][f]["models"]
        qblind=tuple(a["rival"]["q"]);qpos=tuple(a["candidate"]["q"]);qneg=tuple(a["reverse"]["q"])
        blind=search(objective,sdgrid,[ZERO,qblind],"rival")
        pos=search(objective,sdgrid,[blind[1],qpos,(blind[1][0],0,4)],"candidate")
        neg=search(objective,sdgrid,[blind[1],qneg,(blind[1][0],0,-4)],"reverse")
        free=max([pos,neg],key=lambda z:objective(*z)[0])
        neutral=(max(sdgrid,key=lambda v:objective(v,ZERO)[0]),ZERO)
        selected=dict(archive=(sd0,ZERO),neutral=neutral,blind=blind,user=pos,reverse=neg,free=free)
        fits={}
        for arm,(sd,q) in selected.items():
            obj,ll,theta=objective(sd,q)
            if arm=="archive":
                theta=[origparams[k] for k in c.engine.PARAM_NAMES]
                obj=ll=old["train_log_likelihood"]
            tar=fixed.targets(obs[test],kind[test],sd,q,False)
            held=c.paper_score(obs[test],pad[test],tar,theta)
            vals[arm][test]=held
            fits[arm]=dict(sd=sd,q=q,exponents=fixed.exponents(q).tolist(),params=theta,
                           train_ll=ll,objective=obj,loss=float(-held.mean()))
        assert abs(fits["archive"]["loss"]-old["heldout_log_loss"])<1e-8
        assert fits["blind"]["objective"]>=fits["neutral"]["objective"]-1e-6
        assert min(fits[z]["objective"] for z in ("user","reverse"))>=fits["blind"]["objective"]-1e-6
        records.append(dict(fold=f,test_blocks=old["test_blocks"],sd_grid=sdgrid,models=fits,
                            n_evaluated=objective.cache_info().currsize))
    (WORK/f"person-{s}.json").write_text(json.dumps(dict(subject=data.ids[s],folds=records),allow_nan=False))
    np.savez_compressed(WORK/f"person-{s}.npz",kind=kind,**vals)

def paired(d,mask=None):
    if mask is None:mask=np.ones_like(d,dtype=bool)
    n=mask.sum((1,2));x=(d*mask).sum((1,2))[n>0]/n[n>0]
    mu=float(x.mean());sem=float(x.std(ddof=1)/np.sqrt(len(x)));hw=student.ppf(.975,len(x)-1)*sem
    return dict(mean=mu,ci95=[mu-hw,mu+hw],p=float(2*student.sf(abs(mu/sem),len(x)-1)) if sem else 1.,
                counts=[int((x>1e-9).sum()),int((abs(x)<=1e-9).sum()),int((x< -1e-9).sum())],trials=int(n.sum()),participant_gains=x.tolist())

def collect():
    people=[json.loads((WORK/f"person-{i}.json").read_text()) for i in range(30)]
    vals={k:np.stack([np.load(WORK/f"person-{s}.npz")[k] for s in range(30)]) for k in ("kind",*ARMS)}
    d=vals["user"]-vals["blind"]
    contrasts={a+"_over_"+b:paired(vals[a]-vals[b]) for a,b in (("user","blind"),("reverse","blind"),("free","blind"),("user","reverse"),("user","neutral"),("user","archive"),("neutral","archive"))}
    out=dict(subjects=people,means={a:float(-vals[a].mean()) for a in ARMS},contrasts=contrasts,
       subsets={k:paired(d,mask) for k,mask in (("over",vals["kind"]==2),("under",vals["kind"]==3),("tagged",vals["kind"]>=2),("untagged",vals["kind"]<2))})
    (HERE/"results.json").write_text(json.dumps(out,allow_nan=False,indent=1)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=[p["subject"] for p in people],**vals)
    print(out["means"],contrasts["user_over_blind"])

if __name__=="__main__":
    import argparse
    pa=argparse.ArgumentParser();pa.add_argument("--workers",type=int,default=3);pa.add_argument("--resume",action="store_true");args=pa.parse_args()
    optimizer();c.native();c.inputs()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(person,[i for i in range(30) if not args.resume or not (WORK/f"person-{i}.npz").exists()]))
    collect()
