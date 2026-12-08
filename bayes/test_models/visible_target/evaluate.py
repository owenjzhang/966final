"""Fit the preregistered response targets, using normalized densities per degree."""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for key in ("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","JOBLIB_TEMP_FOLDER","MPLCONFIGDIR"):
    os.environ[key] = str(WORK)
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse
import ctypes
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import erf, expit, i0e, i1e, logit, logsumexp
from scipy.stats import t as student_t
BAYES = HERE.parents[1]
sys.path.insert(0, str(BAYES))
from core import engine, rule
engine.BUILD_DIR = WORK
TOL = BAYES / "models/tolerance_zone"
import importlib.util
def read_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
tolerance=read_module("tolerance",TOL/"evaluate.py")
ARMS = ("refit","beam","analog","lag","ideal_target","edge","scaled_beam","smooth")
SCORES = ("a2",*ARMS,"paper","paper_beam","paper_ideal")
BLOCK = np.arange(15)%5
SCALE=np.array([4,4,3,3,4,.35,.45,.6,2,1,1,2,.6,2,1,.3])
@cache
def inputs():
    data=engine.load_data()
    trials=rule.Trials(data)
    base=tolerance.build(data)
    archive=json.loads((TOL/"variants.json").read_text())
    assert archive["subjects"]==data.ids
    a2=archive["variants"]["A2_hidden_belief_with_edge"]
    paper=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    assert [s["subject"] for s in paper]==data.ids
    return data,trials,base,a2,paper

@cache
def native():
    lib=ctypes.CDLL(str(WORK/"score.dylib"))
    ar=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn=lib.evaluate
    fn.argtypes=[ar,ctypes.c_int,ar,ctypes.c_int,ar,ar]
    fn.restype=ctypes.c_double
    return fn

def build():
    engine.library()
    path=WORK/"score.dylib"
    src=HERE/"score.cpp"
    if not path.exists() or path.stat().st_mtime < max(src.stat().st_mtime,(BAYES/"core/response.hpp").stat().st_mtime):
        subprocess.run([*engine.COMPILE,"-I",str(BAYES/"core"),"-o",str(path),str(src)],check=True)

def score(rows,x,arm):
    rows=np.ascontiguousarray(rows.reshape(-1,14)); grad=np.empty(16); logs=np.empty(len(rows))
    total=native()(rows,len(rows),np.ascontiguousarray(x),arm,grad,logs)
    return total,grad,logs

def features(s,sd):
    data,trials,base,_,_=inputs()
    obs,paddle=data.obs[s],data.paddle[s,:,:-1]
    loc=np.array([engine.ideal_locations(o,h,engine.constant_noise(sd)) for o,h in zip(obs,data.hit[s])])
    ideal=engine.circ_diff(loc[:,:-1],paddle)
    prior=np.zeros_like(ideal); prior[:,1:]=engine.circ_diff(loc[:,:-2],paddle[:,1:])
    surprise=np.abs(engine.circ_diff(trials.error[s],prior))/30
    # Uniform starting belief has no privileged direction before the first feedback.
    surprise[:,0]=0
    lag=trials.error[s].copy(); lag[:,1:]=engine.circ_diff(obs[:,:-2],paddle[:,1:])
    inside=np.clip(ideal,-trials.half[s],trials.half[s])
    state=trials.recent_fraction(tolerance.MEMORY)[s]-rule.NEUTRAL_FRACTION
    edge=np.sign(trials.error[s])*np.maximum(trials.size[s]-trials.half[s],0)
    parts=[trials.move[s],*base.gate[s].transpose(2,0,1),inside,ideal-inside,state*inside,
           trials.error[s],lag,ideal,edge,surprise]
    return np.stack(parts,axis=-1),prior,loc

def distribution(rows,x,arm):
    p=expit(np.clip(rows[...,1:6]@x[:5],-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
    intended=rows[...,6:9]@x[5:8]
    if arm==7 and x[13]>-25:
        g=expit(x[13]+x[14]*rows[...,13])
        intended+=g*engine.circ_diff(rows[...,9],intended)
    mu=np.sign(intended)*np.hypot(intended,np.exp(x[8]))
    var=np.exp(2*(x[9]+x[12]*np.log1p(abs(mu)/15)))
    wide=expit(x[11]); w=expit(x[13]) if arm in (1,2,3,4,5,6,8) and x[13]>-25 else 0.
    target={2:mu,3:rows[...,10],4:rows[...,11],5:rows[...,12],6:x[15]*rows[...,9],8:x[15]*rows[...,11]}.get(arm,rows[...,9])
    return [(1-p,0.,3283.),(p*(1-w)*(1-wide),mu,3283/(1+var)),
            (p*(1-w)*wide,mu,3283/(1+var*np.exp(2*x[10]))),(p*w,target,3283/(1+np.exp(2*x[14])))]

def bounds(arm):
    base=inputs()[2]
    common=rule._bounds(base)
    if arm==0: return common+[(0,0)]*3
    if arm==7: return common+[(-14,10),(-6,6),(0,0)]
    return common+[(-15,8),(np.log(.01),np.log(100)),((0,1.8) if arm in (6,8) else (1,1))]

def objective(rows,x,arm):
    ll,grad,_=score(rows,x,arm)
    penalty=np.zeros(16);penalty[:8]=rule.PENALTY*x[:8]
    return (-ll+.5*penalty@x)/len(rows),(-grad+penalty)/len(rows)

def fit(rows,seed,arm,refit=None):
    rows=rows.reshape(-1,14)
    # Exact nesting and the archived A2 solution are eligible at every fit.
    previous=seed.copy() if refit is None else refit.copy()
    previous[13:]=[-30,0,1]
    best=(objective(rows,previous,arm)[0],previous,"nested")
    starts=[(0,0,1)] if arm==0 else ([(-2,1,0),(-.5,-.5,0)] if arm==7 else
                                            [(logit(.12),np.log(3),1),(logit(.35),np.log(12),.75 if arm in (6,8) else 1)])
    box=np.asarray(bounds(arm))/SCALE[:,None]
    for a,b,c in starts:
        x=previous.copy();x[13:]=[a,b,c]
        def fun(u):
            value,grad=objective(rows,u*SCALE,arm)
            return value,grad*SCALE
        result=minimize(fun,x/SCALE,jac=True,bounds=box,method="L-BFGS-B",
                        options=dict(maxiter=210,ftol=3e-11,gtol=1e-6,maxls=36))
        if result.status==1:
            result=minimize(fun,result.x,jac=True,bounds=box,method="L-BFGS-B",
                            options=dict(maxiter=400,ftol=3e-11,gtol=1e-6,maxls=36))
        if result.fun < best[0]:
            best=(result.fun,result.x*SCALE,str(result.message))
    return best

def vm_log(y,mu,k):
    return k*(np.cos(np.deg2rad(y-mu))-1)-np.log(360*i0e(k))

def paper_fit(s,f,train,test):
    data,trials,base,a2,paper=inputs()
    fold=paper[s]["folds"][f]; p=fold["params"]; sd=fold["noise_sd"]
    r,_,loc=features(s,sd); k=brentq(lambda k:i1e(k)/i0e(k)-np.exp(-.5*np.deg2rad(p["move_sd_deg"])**2),.001,20000)
    z=p["sigma_resp"]*np.sqrt(2)
    pm=(1-p["p_stay_lapse"])*erf(abs(r[...,9])/z)/erf(180/z)
    lm=np.full_like(pm,-np.inf);np.log(pm,out=lm,where=pm>0)
    stay=np.log1p(-pm)+vm_log(r[...,0],0,3283)
    analog=vm_log(r[...,0],r[...,11],k)
    original=np.stack([engine.block_log_likelihood(o,y,b,[p["sigma_resp"],p["p_stay_lapse"],p["move_sd_deg"]])
                       for o,y,b in zip(data.obs[s],data.paddle[s],loc)])
    baseline=np.logaddexp(stay,lm+analog)
    assert np.max(np.abs(baseline-original))<2e-8
    logs={"paper":original[test]}
    fitted={}
    for name,col in (("paper_beam",9),("paper_ideal",11)):
        def parts(x,mask):
            w=expit(x[0]) if x[0]>-25 else 0.
            ex=vm_log(r[mask,:,0],r[mask,:,col],3283/(1+np.exp(2*x[1])))
            return np.logaddexp(stay[mask],lm[mask]+np.logaddexp(np.log1p(-w)+analog[mask],(np.log(w) if w else -np.inf)+ex))
        best=(-baseline[train].mean(),[-30,0])
        for x0 in ((-2,np.log(3)),(-1,np.log(12))):
            opt=minimize(lambda x:-parts(x,train).mean(),x0,method="L-BFGS-B",bounds=[(-15,8),(np.log(.01),np.log(100))],
                         options=dict(ftol=1e-12))
            if opt.fun<best[0]:best=(opt.fun,opt.x.tolist())
        fitted[name]={"extra_theta":best[1],"train_nll":best[0]}
        logs[name]=parts(best[1],test)
    return logs,fitted

def subject(s):
    data,trials,base,a2,paper=inputs()
    folds=[]; saved={}
    def save(name,test,values):
        if name not in saved:saved[name]=np.empty((15,99))
        saved[name][test]=np.broadcast_to(values,(3,99))
    for f in range(5):
        test=BLOCK==f;train=~test
        sd=float(a2["chosen"][s][f].split()[-1])
        rows,prior,_=features(s,sd)
        th=rule.inner(base,a2["params"][s][f]);seed=np.r_[th,[-30,0,1]]
        rec={"test_blocks":np.flatnonzero(test).tolist(),"noise_sd":sd,"models":{}}
        for key,v in (("prior",prior),("ideal",rows[...,11]),("beam_error",rows[...,9]),("move",rows[...,0])):
            save(key,test,v[test])
        null=score(rows[test],seed,0)[2].reshape(3,99)
        save("a2",test,null)
        save("a2_anchor",test,distribution(rows[test],seed,0)[1][1])
        refit=None
        for arm,name in enumerate(ARMS):
            value,x,status=fit(rows[train],seed,arm,refit)
            if arm==0:refit=x
            ll=score(rows[test],x,arm)[2].reshape(3,99)
            save(name,test,ll)
            rec["models"][name]={"theta":x.tolist(),"train_penalized_nll":value,"heldout_nll":-ll.mean(),"status":status}
            if name=="beam":
                save("beam_anchor",test,distribution(rows[test],x,arm)[1][1])
        extra,pfit=paper_fit(s,f,train,test)
        for name,v in extra.items():
            save(name,test,v)
            rec["models"][name]={**pfit.get(name,{}),"heldout_nll":-v.mean()}
        folds.append(rec)
    assert abs(-saved["a2"].mean()-a2["losses"][s])<1e-9
    assert abs(-saved["paper"].mean()-paper[s]["heldout_log_loss"])<1e-9
    np.savez_compressed(WORK/f"subject-{s}.npz",**saved)
    (WORK/f"subject-{s}.json").write_text(json.dumps({"subject":data.ids[s],"folds":folds}))
    print(f"completed {s+1:02d}/30 ({data.ids[s]})",flush=True)

def paired(d):
    d=np.asarray(d); lo,hi=student_t.interval(.95,len(d)-1,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(len(d)))
    return dict(mean=float(d.mean()),ci95=[float(lo),float(hi)],positive=int((d>0).sum()),negative=int((d<0).sum()))

def collect():
    data,*_=inputs()
    subjects=[json.loads((WORK/f"subject-{s}.json").read_text()) for s in range(30)]
    logs={}
    for s in range(30):
        with np.load(WORK/f"subject-{s}.npz") as arr:
            for key in arr:logs.setdefault(key,[]).append(arr[key])
    logs={key:np.array(v) for key,v in logs.items()}
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**logs)
    losses={k:-logs[k].mean() for k in SCORES}
    compares={k:paired((logs["beam"]-logs[k]).mean(axis=(1,2))) for k in SCORES if k!="beam"}
    pcomp={k:paired((logs["paper_beam"]-logs[k]).mean(axis=(1,2))) for k in ("paper","paper_ideal")}
    (HERE/"results.json").write_text(json.dumps(dict(losses=losses,gain_beam=compares,gain_paper_beam=pcomp,subjects=subjects),indent=1))
    print(losses,flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    build();inputs()
    jobs=[s for s in range(30) if not (args.resume and (WORK/f"subject-{s}.json").exists())]
    with ProcessPoolExecutor(args.jobs) as pool:list(pool.map(subject,jobs))
    collect()
