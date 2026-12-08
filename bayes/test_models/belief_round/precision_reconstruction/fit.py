"""Cross-validated posterior reconstruction using the precision of an observed own action."""
from pathlib import Path
import sys
import os
import tempfile
import importlib.util
import ctypes
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

HERE=Path(__file__).resolve().parent
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
BAYES=HERE.parents[2]
VISIBLE=BAYES/"test_models/visible_target"
sys.dont_write_bytecode=True
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
spec=importlib.util.spec_from_file_location("rich_action_decoder",VISIBLE/"evaluate.py")
rich=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rich)
rich.WORK=WORK
rich.engine.BUILD_DIR=WORK
for k in ("TMPDIR","TMP","TEMP","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","JOBLIB_TEMP_FOLDER","MPLCONFIGDIR"):
    os.environ[k]=str(WORK)
tempfile.tempdir=str(WORK)
import numpy as np
from scipy.special import expit,logsumexp
from scipy.stats import t as student,ttest_1samp

ARMS=("exact","strong_action","precise_current","precise_durable","flat_durable","reverse_durable")
M=(0.,-.25,.25,-.5,.5)
BETAS=(0.,.5,1.,2.)
circ=rich.engine.circ_diff

def write(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False,indent=1)+"\n")

@lru_cache(None)
def archive():
    parent=json.loads((VISIBLE/"followup_results.json").read_text())["subjects"]
    anchor=json.loads((VISIBLE/"persistent_gain/anchor/fits.json").read_text())
    with np.load(VISIBLE/"persistent_gain/anchor/heldout.npz") as z:
        assert [p["subject"] for p in parent]==list(z["subjects"])
        return parent,anchor,z["paddle_persistent"]

@lru_cache(None)
def native():
    lib=WORK/"observer.dylib"
    src=HERE/"observer.cpp"
    if not lib.exists() or max(p.stat().st_mtime for p in [src,*[BAYES/"core"/x for x in ("learner.hpp","fft360.hpp","response.hpp")]])>lib.stat().st_mtime:
        subprocess.run([*rich.engine.COMPILE,"-fno-access-control","-I",str(BAYES/"core"),str(src),"-o",str(lib)],check=True)
    obj=ctypes.CDLL(str(lib))
    a=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    obj.observe.argtypes=[a,a,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,a]
    obj.observe.restype=ctypes.c_int
    obj.score.argtypes=[a,a,ctypes.c_int,a,ctypes.c_double,a]
    obj.score.restype=None
    return obj

def targets(beam,cue,sd,beta,durable):
    val=np.empty(beam.shape,dtype=float)
    rc=native().observe(np.ascontiguousarray(beam),np.ascontiguousarray(cue),len(beam),beam.shape[-1],sd,beta,int(durable),val)
    if rc:
        raise ValueError(f"Undefined observer at {rc}")
    return val

def logs(rows,shift,x,gain):
    val=np.empty(shift.shape)
    native().score(np.ascontiguousarray(rows),np.ascontiguousarray(shift),shift.size,np.ascontiguousarray(x),gain,val)
    return val

@lru_cache(None)
def recent():
    return rich.inputs()[1].recent_fraction(rich.tolerance.MEMORY)-rich.rule.NEUTRAL_FRACTION

def prepare(s,f,rows,x,hidden):
    _,trials,_,_,_=rich.inputs()
    y=rows[...,0]
    comp=rich.distribution(rows,x,8)
    centers=np.stack([np.broadcast_to(mu,y.shape) for _,mu,_ in comp],axis=-1)
    kap=np.stack([np.broadcast_to(k,y.shape) for _,_,k in comp],axis=-1)
    emissions=rich.vm_log(y[:,:,None],centers,kap)
    eta=rows[...,1:6]@x[:5]
    pi,rho,delta=(hidden[k] for k in ("pi","rho","delta"))
    p0=expit(np.clip(eta-pi*delta,-rich.rule.LOGIT_CLIP,rich.rule.LOGIT_CLIP))
    p1=expit(np.clip(eta+(1-pi)*delta,-rich.rule.LOGIT_CLIP,rich.rule.LOGIT_CLIP))
    wide=expit(x[11])
    joint=np.empty_like(emissions)
    post=np.empty_like(emissions)
    logw=np.empty_like(emissions)
    prior=np.full(len(y),pi,dtype=float)
    for t in range(y.shape[1]):
        w=np.stack([(1-prior)*(1-p0[:,t])+prior*(1-p1[:,t]),(1-prior)*p0[:,t]*(1-wide),
                    (1-prior)*p0[:,t]*wide,prior*p1[:,t]],axis=-1)
        with np.errstate(divide="ignore"):
            logw[:,t]=np.log(w)
        joint[:,t]=logw[:,t]+emissions[:,t]
        z=logsumexp(joint[:,t],axis=-1)
        post[:,t]=np.exp(joint[:,t]-z[:,None])
        # Inside a stay, both latent states remain possible.
        state1=post[:,t,3]+post[:,t,0]*prior*(1-p1[:,t])/w[:,0]
        prior=(1-rho)*pi+rho*state1
    weights=kap/(kap+np.sqrt(kap[:,:,1]*kap[:,:,2])[:,:,None])
    residual=circ(y[:,:,None],centers)
    move=post.copy()
    move[:,:,0]=0.
    flat=(move*residual).sum(axis=-1)
    precise=(move*weights*residual).sum(axis=-1)
    reverse=flat-precise
    def delay(v):
        return np.column_stack((np.zeros(len(v)),v[:,:-1]))
    cues={k:delay(v) for k,v in (("precise",precise),("flat",flat),("reverse",reverse))}
    packed=np.concatenate((y[:,:,None],trials.half[s,:,:,None],recent()[s,:,:,None],logw),axis=-1)
    return packed,cues,post,delay((move*weights).sum(axis=-1)),logsumexp(joint,axis=-1)

def paired(d):
    mean=float(d.mean()); sem=float(d.std(ddof=1)/np.sqrt(len(d)))
    hw=student.ppf(.975,len(d)-1)*sem
    return dict(mean=mean,ci95=[float(mean-hw),float(mean+hw)],p=float(ttest_1samp(d,0).pvalue) if sem>0 else 1.,
                better=int((d>1e-9).sum()),ties=int((abs(d)<=1e-9).sum()),worse=int((d< -1e-9).sum()),subjects=d.tolist())

def subject(s):
    data=rich.inputs()[0]
    folds,anchors,archll=archive()
    beam,pad=data.obs[s,:,:-1],data.paddle[s,:,:-1]
    static={}
    vals={k+"_"+a:np.empty((15,99)) for k in ("ll","target") for a in ARMS}
    for k in ("precise_cue","flat_cue","precision_mass","prior_stay_mass","matched_lag_separation"):
        vals[k]=np.empty((15,99))
    er=0.
    records=[]
    for f,rec in enumerate(folds[s]["folds"]):
        test=np.arange(15)%5==f
        anc=anchors[s*5+f]
        assert list(np.flatnonzero(test))==rec["test_blocks"]==anc["test_blocks"] and data.ids[s]==anc["subject"]
        hidden=anc["models"]["paddle"]
        x=np.array(rec["theta"])
        x[15]=hidden["gain"]
        orig=rec["noise_sd"]
        if orig not in static:
            static[orig]=rich.features(s,orig)[0]
        rows=static[orig]
        packed,cues,post,pm,orthll=prepare(s,f,rows,x,hidden)
        vals["precise_cue"][test]=cues["precise"][test]
        vals["flat_cue"][test]=cues["flat"][test]
        vals["precision_mass"][test]=pm[test]
        vals["prior_stay_mass"][test]=np.column_stack((np.ones(len(pad)),post[:,:-1,0]))[test]
        parent_target=rows[...,11]
        ref=logs(packed,parent_target,x,x[15])
        er=max(er,np.max(abs(ref-orthll)),np.max(abs(ref[test]-archll[s,test])))
        assert er<1e-7,er
        best={}
        besttarget={}
        def consider(arms,sd,beta,m,tar,stable):
            sr=logs(packed,tar,x,x[15])
            ll=float(sr[~test].sum())
            for arm in arms:
                if arm not in best or ll>best[arm]["train_ll"]+1e-8:
                    best[arm]=dict(sd=sd,beta=beta,m=m,train_ll=ll,heldout_loss=float(-sr[test].mean()))
                    vals["ll_"+arm][test]=sr[test]
                    vals["target_"+arm][test]=tar[test]
                    besttarget[arm]=stable
        for sd in dict.fromkeys((orig,8.,17.,30.)):
            zerocue=np.zeros_like(beam)
            base=parent_target.copy() if sd==orig else circ(targets(beam,zerocue,sd,0,True),pad)
            base[:,0]=parent_target[:,0]
            for m in M:
                tar=circ(base+m*cues["precise"],0.)
                members=ARMS if sd==orig and m==0 else ARMS[1:]
                consider(members,sd,0.,m,tar,base)
            for a,kind,durable in (("precise_current","precise",False),("precise_durable","precise",True),
                                   ("flat_durable","flat",True),("reverse_durable","reverse",True)):
                for b in BETAS[1:]:
                    tgt=circ(targets(beam,cues[kind],sd,b,durable),pad)
                    tgt[:,0]=parent_target[:,0]
                    for m in M:
                        consider([a],sd,b,m,circ(tgt+m*cues["precise"],0.),tgt)
        d=best["precise_durable"]
        current=circ(targets(beam,cues["precise"],d["sd"],d["beta"],False),pad)
        current[:,0]=parent_target[:,0]
        vals["matched_lag_separation"][test]=abs(circ(current,besttarget["precise_durable"]))[test]
        assert abs(best["exact"]["heldout_loss"]+ref[test].mean())<1e-10
        for a in ARMS[1:]:
            assert best[a]["train_ll"]>=best["strong_action"]["train_ll"]-1e-7
            assert np.max(abs(vals["ll_"+a][test,0]-vals["ll_exact"][test,0]))<1e-10
        records.append(dict(fold=f,test_blocks=rec["test_blocks"],models=best))
    write(WORK/f"person-{s}.json",dict(subject=data.ids[s],max_archive_error=float(er),folds=records))
    np.savez_compressed(WORK/f"person-{s}.npz",**vals)

def collect():
    people=[json.loads((WORK/f"person-{s}.json").read_text()) for s in range(30)]
    vals={}
    for s in range(30):
        with np.load(WORK/f"person-{s}.npz") as z:
            for k in z.files:
                vals.setdefault(k,[]).append(z[k])
    vals={k:np.stack(v) for k,v in vals.items()}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    pairs=[("precise_durable","precise_current"),("precise_durable","strong_action"),("precise_durable","flat_durable"),
           ("precise_durable","reverse_durable"),("precise_current","strong_action")]
    pairs += [(a,"exact") for a in ARMS[1:]]
    out=dict(means={a:float(-vals["ll_"+a].mean()) for a in ARMS},
             contrasts={a+"_over_"+b:paired((vals["ll_"+a]-vals["ll_"+b]).mean((1,2))) for a,b in pairs},subjects=people)
    write(HERE/"results.json",out)
    np.savez_compressed(HERE/"heldout.npz",subjects=[s["subject"] for s in people],**vals)
    print(out["means"],out["contrasts"]["precise_durable_over_precise_current"])
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);p.add_argument("--resume",action="store_true")
    args=p.parse_args();native();rich.inputs();rich.engine.library()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(subject,[s for s in range(30) if not args.resume or not (WORK/f"person-{s}.npz").exists()]))
    collect()
