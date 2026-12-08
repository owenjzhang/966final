"""Fit a reward trace on the moving component's circular aim."""
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
BAYES = HERE.parents[2]
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("TMPDIR","TEMP","TMP","CLANG_MODULE_CACHE_PATH","XDG_CACHE_HOME"):
    os.environ[key] = str(WORK)
tempfile.tempdir = str(WORK)
sys.dont_write_bytecode = True
sys.path.insert(0, str(BAYES))
import numpy as np
from scipy.stats import t as student
from core import engine
engine.BUILD_DIR = WORK

MODELS = ("null", "signed", "blind")
DIAGNOSTICS = ("binary_fixed", "counterfactual_fixed")
FOLDS = [(np.where(np.arange(15)%5 != f)[0], np.where(np.arange(15)%5 == f)[0]) for f in range(5)]
SD_GRID = (2.,4.,8.,16.,32.,60.)
GAIN_GRID = (0.,.25,.5,1.,2.,3.)

def save_json(path, obj):
    path.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n")

@lru_cache(None)
def native():
    dest = WORK / "trace.dylib"
    files = [HERE / "trace.cpp", *[BAYES/"core"/s for s in engine.SOURCES]]
    if not dest.exists() or any(f.stat().st_mtime > dest.stat().st_mtime for f in files):
        subprocess.run([*engine.COMPILE,"-I",str(BAYES/"core"),str(files[0]),"-o",str(dest)],check=True)
    lib = ctypes.CDLL(str(dest))
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = ctypes.c_int
    lib.ordinary_ideals.argtypes=[a,i,i,a,a]
    lib.ordinary_ideals.restype=None
    lib.fit_on_training.argtypes=[a,a,a,i,i,a]
    lib.fit_on_training.restype=ctypes.c_double
    return lib

def ideals(obs, sd):
    aim=np.empty_like(obs)
    native().ordinary_ideals(obs,*obs.shape,np.array(engine.constant_noise(sd)),aim)
    return aim

@lru_cache(None)
def age_weights(n):
    age=np.arange(n)[:,None]-np.arange(n)[None,:]
    weights=np.where(age>=0,2.**(-age/2),0.)
    return weights/weights.sum(axis=1,keepdims=True)

def payout(obs,center,width):
    hit=np.abs(engine.circ_diff(obs,center))<width/2
    return np.where(hit,np.where(width<90,1.,.5),-1.)

def kernel(aim,centers):
    d=engine.circ_diff(centers[:,None,:],aim[:,:,None])
    return d*np.exp(-.5*(d/30)**2)*age_weights(aim.shape[1])

def trace_fields(aim,obs,paddle,width,diagnostics=False):
    k=kernel(aim,paddle)
    ps=payout(obs,paddle,width)
    fields=dict(signed=(k*ps[:,None,:]).sum(axis=2),blind=k.sum(axis=2))
    if diagnostics:
        fields["binary_fixed"]=(k*np.sign(ps[:,None,:])).sum(axis=2)
        field=np.zeros_like(aim)
        for offset in [-30.,30.]:
            center=(paddle+offset)%360
            field+=.5*(kernel(aim,center)*payout(obs,center,width)[:,None,:]).sum(axis=2)
        fields["counterfactual_fixed"]=field
    return fields

def all_logp(obs,paddle,aim,params):
    return np.stack([engine.block_log_likelihood(o,p,a,params) for o,p,a in zip(obs,paddle,aim)])

def fit_subject(s,data,archive):
    obs,paddle,width=data.obs[s],data.paddle[s],data.width[s]
    archived=archive["subjects"][s]
    assert data.ids[s]==archived["subject"]
    @lru_cache(None)
    def features(sd):
        a=ideals(obs,sd)
        return a,trace_fields(a,obs,paddle,width)
    fold_rows=[]
    lp={arm:np.empty((15,99)) for arm in (*MODELS,*DIAGNOSTICS)}
    archive_error=0.
    for f,(train,test) in enumerate(FOLDS):
        previous=archived["folds"][f]
        assert list(test)==previous["test_blocks"]
        seed=previous["noise_sd"]
        baseparams=[previous["params"][n] for n in engine.PARAM_NAMES]
        init=previous["train_log_likelihood"]
        score=all_logp(obs,paddle,features(seed)[0],baseparams)
        archive_error=max(archive_error,abs(score[train].sum()-init),
                          abs(-score[test].mean()-previous["heldout_log_loss"]))
        assert archive_error<1e-7
        lp["null"][test]=score[test]
        row={"fold":f,"test_blocks":test.tolist(),"null":dict(previous)}
        train_obs,train_paddle=obs[train],paddle[train]
        @lru_cache(None)
        def profile(arm,sd,gain):
            a,fields=features(sd)
            params=np.empty(3)
            aim=a+gain*fields[arm]
            ll=native().fit_on_training(train_obs,train_paddle,aim[train],*train_obs.shape,params)
            return (float(ll),float(sd),float(gain),params.tolist())

        for arm in ("signed","blind"):
            best=(init,seed,0.,baseparams)
            def search(sds,gains):
                nonlocal best
                for sd in sorted(set(sds)):
                    for gain in sorted(set(gains)):
                        candidate=profile(arm,sd,gain)
                        if candidate[0]>best[0]+1e-8:
                            best=candidate
            search([*SD_GRID,seed],GAIN_GRID)
            for log_step,delta in ((.25,.25),(.125,.125)):
                _,sd,g,_=best
                search([float(np.clip(sd*2**(k*log_step),2.,60.)) for k in (-1,0,1)],
                       [float(np.clip(g+k*delta,0.,3.)) for k in (-1,0,1)])
            ll,sd,gain,params=best
            a,fields=features(sd)
            score=all_logp(obs,paddle,a+gain*fields[arm],params)
            np.testing.assert_allclose(score[train].sum(),ll,atol=3e-7,rtol=0)
            lp[arm][test]=score[test]
            row[arm]=dict(noise_sd=sd,gain=gain,params=dict(zip(engine.PARAM_NAMES,params)),
                          train_log_likelihood=ll,heldout_log_loss=float(-score[test].mean()))
            if arm=="signed":
                diag=trace_fields(a[test],obs[test],paddle[test],width[test],True)
                for name in DIAGNOSTICS:
                    lp[name][test]=all_logp(obs[test],paddle[test],a[test]+gain*diag[name],params)
                    row[name]={"heldout_log_loss":float(-lp[name][test].mean())}
        fold_rows.append(row)
    assert all(np.isfinite(x).all() for x in lp.values())
    return dict(subject=data.ids[s],folds=fold_rows,loss={k:float(-x.mean()) for k,x in lp.items()},
                max_archive_discrepancy=float(archive_error)),lp

def paired(x):
    x=np.array(x)
    mean=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(len(x)))
    d=float(student.ppf(.975,len(x)-1)*se)
    return dict(mean=mean,se=se,ci95=[mean-d,mean+d],better=int((x>1e-10).sum()),
                tied=int((np.abs(x)<=1e-10).sum()),n=len(x),
                p=float(2*student.sf(abs(mean/se),len(x)-1)) if se else None)

def main():
    data=engine.load_data()
    archive=json.loads((BAYES/"models"/"constant_noise"/"results.json").read_text())
    rows=[]
    stacked={}
    for s in range(len(data.ids)):
        row,lp=fit_subject(s,data,archive)
        rows.append(row)
        for name,x in lp.items():
            stacked.setdefault(name,[]).append(x)
        print("Finished participant",s+1,flush=True)
    scores={k:np.stack(v) for k,v in stacked.items()}
    half=data.width[:,:,:-1]/2
    edge=np.abs(engine.circ_diff(data.obs[:,:,:-1],data.paddle[:,:,:-1]))-half
    masks={"all":np.ones_like(edge,bool),"narrow":half<45,"wide":half>45,
           "inside_5":(edge>=-5)&(edge<0),"outside_5":(edge>=0)&(edge<=5)}
    pairs=[("signed","null"),("signed","blind"),("blind","null"),("signed","binary_fixed"),("signed","counterfactual_fixed")]
    analyses={}
    for name,mask in masks.items():
        n=mask.sum(axis=(1,2))
        inc=n>0
        analyses[name]={"responses":int(n.sum())}
        for better,ref in pairs:
            delta=scores[better]-scores[ref]
            analyses[name][better+"_over_"+ref]=paired((delta*mask).sum(axis=(1,2))[inc]/n[inc])
    report=dict(n_responses=scores["null"].size,mean_loss={k:float(-v.mean()) for k,v in scores.items()},
                contrasts=analyses,subjects=rows)
    save_json(HERE/"results.json",report)
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**scores)
    print(json.dumps(report["mean_loss"]),flush=True)

if __name__=="__main__":
    main()
