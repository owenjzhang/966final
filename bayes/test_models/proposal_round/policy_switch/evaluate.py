"""Fit three two-state filters at matched sensory noise settings and folds."""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
for name in ("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","MPLCONFIGDIR"):
    os.environ[name] = str(WORK)
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
import ctypes
import json
import subprocess
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, i0e, logit
from scipy.stats import t as student_t
sys.path.insert(0,str(BAYES))
from core import engine
engine.BUILD_DIR = WORK
ARCHIVE = BAYES / "models/constant_noise/results.json"
ARMS = ("authors","blind","memoryless","full")
KEYS = ["log_sigma_resp","p_stay_lapse","log_kappa","local_gain","local_move_multiplier","intercept",
        "surprise","relative_position","loss_shift","persistence"]
FOLD = np.arange(15)%5

def native():
    lib = WORK/"switch.dylib"
    src = HERE/"model.cpp"
    if not lib.exists() or lib.stat().st_mtime < max(p.stat().st_mtime for p in (src,*((BAYES/"core").glob("*.hpp")))):
        subprocess.run([*engine.COMPILE,"-fno-access-control","-I",str(BAYES/"core"),"-o",str(lib),str(src)],check=True)
    result=ctypes.CDLL(str(lib))
    arr=np.ctypeslib.ndpointer(dtype=float,flags="C_CONTIGUOUS")
    integer=ctypes.c_int
    result.history.argtypes=[arr,integer,integer,ctypes.c_double,arr,arr]
    result.history.restype=None
    result.evaluate.argtypes=[arr,integer,integer,arr,arr,arr]
    result.evaluate.restype=ctypes.c_double
    result.to_kappa.argtypes=[ctypes.c_double]
    result.to_kappa.restype=ctypes.c_double
    return result

def features(lib,obs,pad,width,loss,sd):
    ideal=np.empty_like(obs)
    surprise=np.empty_like(obs)
    lib.history(obs,*obs.shape,sd,ideal,surprise)
    trunc=lambda x:x[:,:-1]
    diff=engine.circ_diff
    miss=abs(diff(trunc(obs),trunc(pad)))
    response=np.deg2rad(diff(pad[:,1:],trunc(pad)))
    amp=np.deg2rad(diff(trunc(ideal),trunc(pad)))
    stay=3283*(np.cos(response)-1)-np.log(360*i0e(3283))
    return np.stack((miss,stay,response,amp,np.clip(trunc(surprise)-4,-2,4),
                     np.minimum(2,miss/(trunc(width)*.5)),trunc(loss),np.cos(response-amp)-1),axis=-1)

def score(lib,rows,x):
    out=np.empty((*rows.shape[:2],5))
    grad=np.empty(10)
    ll=lib.evaluate(rows,*rows.shape[:2],np.asarray(x,dtype=float),grad,out)
    return ll,grad,out

def fit(lib,rows,bounds,x):
    def objective(x):
        ll,g,_=score(lib,rows,x)
        return -ll/rows.shape[0]/rows.shape[1],-g/rows.shape[0]/rows.shape[1]
    x=np.clip(x,*np.array(bounds).T)
    result=minimize(objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
                    options=dict(ftol=2e-9,gtol=1e-5,maxiter=85,maxls=30))
    xx=result.x if result.fun < objective(x)[0] else x
    return score(lib,rows,xx)[0],xx

def diagnostics(rows,out,x):
    # Counterfactual tracking probability now, when previous loss is tagged a catch.
    w,post,q,log_bayes_factor=np.moveaxis(out[:,:,1:],-1,0)
    prev_post=np.column_stack((np.zeros(len(rows)),post[:,:-1]))
    raw_gate=logit(np.clip((q-1e-10)/(1-2e-10),1e-15,1-1e-15))
    q_cf=1e-10+(1-2e-10)*expit(raw_gate-x[8]*rows[:,:,6])
    w_cf=(1-x[9])*q_cf+x[9]*prev_post
    w_cf[:,0]=q_cf[:,0]
    post_cf=expit(logit(w_cf)+log_bayes_factor)
    d=np.zeros_like(w)
    d[:,1:]=x[9]*(post[:,:-1]-post_cf[:,:-1])
    return d

def run_subject(lib,data,idx,arch):
    obs,pad,width,loss=data.obs[idx],data.paddle[idx],data.width[idx],1-data.hit[idx]
    cache={}
    def rows(sd):
        if sd not in cache: cache[sd]=features(lib,obs,pad,width,loss,sd)
        return cache[sd]
    logs={arm:np.empty((15,99)) for arm in (*ARMS,"carryover","p_tracking")}
    logs["near_edge"]=abs(abs(engine.circ_diff(obs[:,:-1],pad[:,:-1]))-width[:,:-1]/2)<=5
    logs["catch_after_loss"]=np.zeros((15,99),bool)
    logs["catch_after_loss"][:,1:]=(loss[:,1:-1]==0)&(loss[:,:-2]==1)
    report=[]
    base_bounds=[(0,np.log(60)),(.0001,.59),tuple(np.log([lib.to_kappa(40),lib.to_kappa(.5)])),
                 (0.,1.),(.03,1.),(-6.,6.),(-4.,4.),(-4.,4.),(0.,6.),(0.,.98)]
    for f,old in enumerate(arch["folds"]):
        test=FOLD==f
        assert old["test_blocks"]==np.flatnonzero(test).tolist()
        sd0=old["noise_sd"]
        p=old["params"]
        null=np.array([np.log(p["sigma_resp"]),p["p_stay_lapse"],np.log(lib.to_kappa(p["move_sd_deg"])),
                        1.,1.,0.,0.,0.,0.,0.])
        baseline=(old["train_log_likelihood"],sd0,null)
        best={a:baseline for a in ARMS}
        for sd in sorted(set([sd0,max(2,sd0*.5),min(60,sd0*1.5)])):
            train=np.ascontiguousarray(rows(sd)[~test])
            fits={}
            for arm in ("blind","memoryless","full"):
                bounds=base_bounds.copy()
                if arm=="blind": bounds[8]=(0.,0.)
                if arm=="memoryless": bounds[9]=(0.,0.)
                start=null.copy()
                start[3:]=[.35,.45,-.3,.15,.4,.6,.5]
                starts=[start] if arm!="full" else [fits["blind"][1],fits["memoryless"][1]]
                best_ll,x=max((fit(lib,train,bounds,s) for s in starts),key=lambda pair:pair[0])
                fits[arm]=(best_ll,x)
                if best_ll>best[arm][0]: best[arm]=(best_ll,sd,x)
        rec={}
        for a,(ll,sd,x) in best.items():
            train,_,_=score(lib,rows(sd)[~test],x)
            assert abs(train-ll)<2e-6,(idx,f,a,train-ll)
            pred=rows(sd)[test]
            _,_,out=score(lib,pred,x)
            logs[a][test]=out[:,:,0]
            nll=-out[:,:,0].mean()
            rec[a]=dict(noise_sd=sd,x=x.tolist(),train_log_likelihood=train,heldout_log_loss=nll)
            if a=="authors": assert abs(nll-old["heldout_log_loss"])<2e-9
            if a=="full":
                logs["p_tracking"][test]=out[:,:,1]
                logs["carryover"][test]=diagnostics(pred,out,x)
        assert best["full"][0]>=max(best[a][0] for a in ("blind","memoryless"))-1e-5
        report.append(dict(test_blocks=old["test_blocks"],models=rec))
    np.savez_compressed(WORK/f"{idx}.npz",**logs)
    (WORK/f"{idx}.json").write_text(json.dumps(dict(subject=arch["subject"],folds=report,
            losses={a:-logs[a].mean() for a in ARMS}),allow_nan=False))

def compare(values):
    se=np.std(values,ddof=1)/np.sqrt(len(values))
    mean=float(np.mean(values))
    delta=student_t.ppf(.975,len(values)-1)*se
    return dict(mean=mean,se=se,ci95=[mean-delta,mean+delta],positive=int(np.sum(values>1e-10)),
                negative=int(np.sum(values< -1e-10)))

def combine(d):
    people=[json.loads((WORK/f"{i}.json").read_text()) for i in range(len(d.ids))]
    source=[np.load(WORK/f"{i}.npz") for i in range(len(d.ids))]
    log={k:np.stack([s[k] for s in source]) for k in source[0].files}
    for s in source:s.close()
    np.savez_compressed(HERE/"heldout.npz",subjects=d.ids,**log)
    assert all(arr.shape==(30,15,99) and np.isfinite(arr).all() for arr in log.values())
    summary=dict(n_responses=log["authors"].size,
                 losses={a:-log[a].mean() for a in ARMS},gains={})
    for a,b in (("full","authors"),("full","blind"),("full","memoryless"),("blind","authors"),("memoryless","authors")):
        summary["gains"][f"{a}_over_{b}"]=compare((log[a]-log[b]).mean(axis=(1,2)))
    summary["subgroups"]={}
    for k in ("catch_after_loss","near_edge"):
        mask=log[k]
        means=lambda arr:(arr*mask).sum(axis=(1,2))/mask.sum(axis=(1,2))
        summary["subgroups"][k]=dict(n=int(mask.sum()),full_over_blind=compare(means(log["full"]-log["blind"])),
                                     full_over_memoryless=compare(means(log["full"]-log["memoryless"])),
                                     previous_loss_carryover=compare(means(log["carryover"])))
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,x_keys=KEYS,subjects=people),indent=1,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=1),flush=True)

if __name__=="__main__":
    lib=native()
    d=engine.load_data()
    archived=json.loads(ARCHIVE.read_text())["subjects"]
    for i,arch in enumerate(archived):
        assert d.ids[i]==arch["subject"]
        if "--resume" in sys.argv and (WORK/f"{i}.json").exists():continue
        run_subject(lib,d,i,arch)
        print(f"Finished participant {i+1}",flush=True)
    combine(d)
