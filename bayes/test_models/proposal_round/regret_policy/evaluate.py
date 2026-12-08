"""Fit the minimum-correction policy and matched controls in block folds."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for key in ("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","MPLCONFIGDIR"):
    os.environ[key] = str(WORK)
for key in ("VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.optimize import minimize, approx_fprime
from scipy.special import i0e
from scipy.stats import t

BAYES = HERE.parents[2]
sys.path.insert(0,str(BAYES))
from core import engine, reference
engine.BUILD_DIR = WORK
ARMS = ("null","underreach","fixed","jump","rounded","repair")
FOLD = np.arange(15)%5
BOUNDS = [(0,np.log(60)),(.0001,.59),(np.log(reference.kappa_from_sd(40)),np.log(reference.kappa_from_sd(.5))),(0,1),(0,1)]
D2R = np.pi/180

def native():
    lib = WORK/"regret.dylib"
    sources = [HERE/"scoring.cpp", BAYES/"core/response.hpp"]
    if not lib.exists() or lib.stat().st_mtime < max(x.stat().st_mtime for x in sources):
        subprocess.run([*engine.COMPILE,"-I",str(BAYES/"core"),str(sources[0]),"-o",str(lib)],check=True)
    engine.library()
    fn = ctypes.CDLL(str(lib)).score
    ar = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn.argtypes = [ar,ctypes.c_int,ar,ar,ar]
    fn.restype = ctypes.c_double
    return fn

def evaluate(fn,rows,x):
    g = np.empty(5)
    terms = np.empty(len(rows))
    ll = fn(rows,len(rows),np.ascontiguousarray(x,dtype=float),g,terms)
    return ll,g,terms

def fit(fn,rows,start,arm):
    bounds = BOUNDS.copy()
    if arm=="underreach": bounds[4]=(0,0)
    def obj(x):
        ll,g,_ = evaluate(fn,rows,x)
        return -ll/len(rows),-g/len(rows)
    result=minimize(obj,start,bounds=bounds,jac=True,method="L-BFGS-B",
                    options=dict(ftol=2e-11,gtol=1e-6,maxiter=150,maxls=40))
    initial=evaluate(fn,rows,start)[0]
    return (-result.fun*len(rows),result.x) if -result.fun*len(rows)>=initial else (initial,start)

def excess(e,h):
    return np.sign(e)*np.maximum(abs(e)-h,0)

def calc_ideal(obs,loc,sd):
    ideal = np.array([engine.ideal_locations(block,np.zeros(len(block),np.uint8),engine.constant_noise(sd)) for block in obs])
    return engine.circ_diff(ideal[:,:-1],loc[:,:-1])

def rows_for(e,actual,ideal,correction):
    stay=3283*(np.cos(D2R*actual)-1)-np.log(360*i0e(3283))
    return np.stack((abs(e),stay,D2R*actual,D2R*ideal,D2R*correction),axis=-1)

def subject(fn,data,i,arch):
    obs,loc,width=data.obs[i],data.paddle[i],data.width[i]
    e=engine.circ_diff(obs[:,:-1],loc[:,:-1])
    actual=engine.circ_diff(loc[:,1:],loc[:,:-1])
    half=width[:,:-1]/2
    terms={arm:np.zeros((15,99)) for arm in ARMS}
    record=[]
    ideals={}
    for fold,old in enumerate(arch["folds"]):
        held=FOLD==fold
        assert np.flatnonzero(held).tolist()==old["test_blocks"]
        sd0=old["noise_sd"]
        anchor=float(half[~held].mean())
        inputs={"null":e*0,"underreach":e*0,"fixed":excess(e,anchor),"jump":np.sign(e)*30*(abs(e)>half),"repair":excess(e,half),
                "rounded":np.sign(e)*10*(np.logaddexp(0,(abs(e)-half)/10)-np.logaddexp(0,-half/10))}
        p=old["params"]
        x0=np.array([np.log(p["sigma_resp"]),p["p_stay_lapse"],np.log(reference.kappa_from_sd(p["move_sd_deg"])),1.,0.])
        best={"null":(old["train_log_likelihood"],sd0,x0)}
        for sd in dict.fromkeys([sd0,float(np.clip(.65*sd0,2,60)),float(np.clip(1.5*sd0,2,60)),8.,20.,40.]):
            if sd not in ideals: ideals[sd]=calc_ideal(obs,loc,sd)
            for arm in ARMS[1:]:
                rows=rows_for(e,actual,ideals[sd],inputs[arm])[~held].reshape(-1,5)
                if arm=="underreach":
                    ll,x=fit(fn,rows,x0,arm)
                    parent=x
                else:
                    ll,x=fit(fn,rows,parent,arm)
                    if x[4]<.0001:
                        alt=parent.copy()
                        alt[3:]=(.6,.3)
                        other,new=fit(fn,rows,alt,arm)
                        if other>ll: ll,x=other,new
                if arm not in best or ll>best[arm][0]: best[arm]=(ll,sd,x)
        rec=dict(fold=fold,test_blocks=old["test_blocks"],fixed_half_width=anchor,models={})
        for arm,(ll,sd,x) in best.items():
            rows=rows_for(e,actual,ideals[sd],inputs[arm])
            train=evaluate(fn,rows[~held].reshape(-1,5),x)[0]
            assert abs(train-ll)<.00001
            values=evaluate(fn,rows[held].reshape(-1,5),x)[2]
            if arm=="null": assert abs(-values.mean()-old["heldout_log_loss"])<1e-9
            terms[arm][held]=values.reshape(3,99)
            rec["models"][arm]=dict(noise_sd=sd,sigma_resp=np.exp(x[0]),p_stay_lapse=x[1],move_sd_deg=reference.sd_from_kappa(np.exp(x[2])),bayes_gain=x[3],repair_gain=x[4],train_ll=train,heldout_loss=-values.mean())
        record.append(rec)
    marginal=abs(e)-half
    return dict(subject=arch["subject"],loss={arm:float(-arr.mean()) for arm,arr in terms.items()},folds=record),dict(**terms,margin=marginal,half_width=half)

def paired(gain):
    se=gain.std(ddof=1)/np.sqrt(len(gain))
    return dict(gain=float(gain.mean()),se=float(se),ci=(gain.mean()+t.ppf([.025,.975],len(gain)-1)*se).tolist(),improved=int((gain>1e-8).sum()))

def main():
    fn=native()
    # Synthetic geometrical and derivative checks.
    np.testing.assert_allclose(excess(np.array([-37,-30,0,29,30,31,39]),30),[-7,0,0,0,0,1,9])
    assert excess(engine.circ_diff(25,350),30)==5
    obs=np.array([[355.,10.,179.,82.]])
    other=obs.copy()
    other[0,2:]=[66,1]
    loc=np.ones_like(obs)*355
    assert np.max(abs(calc_ideal(obs,loc,20)[:,:2]-calc_ideal(other,loc,20)[:,:2]))<1e-10
    test=rows_for(np.array([32.,48.,-20.]),np.array([10.,6.,-12.]),np.array([8.,9.,-6.]),np.array([2.,18.,0.]))
    sample=np.array([2.5,.15,3.,.8,.4])
    analytic=evaluate(fn,test,sample)[1]
    numeric=approx_fprime(sample,lambda x:evaluate(fn,test,x)[0],1e-7)
    np.testing.assert_allclose(analytic,numeric,atol=1e-5)
    data=engine.load_data()
    base=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    assert data.ids==[s["subject"] for s in base]
    records=[]
    trial=[]
    for i,s in enumerate(base):
        r,logs=subject(fn,data,i,s)
        records.append(r)
        trial.append(logs)
        print(i+1,flush=True)
    arrays={k:np.stack([s[k] for s in trial]) for k in trial[0]}
    assert all(x.shape==(30,15,99) and np.isfinite(x).all() for x in arrays.values())
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**arrays)
    losses={a:-arrays[a].mean(axis=(1,2)) for a in ARMS}
    summary=dict(loss={a:v.mean() for a,v in losses.items()},gains={a:paired(losses[a]-losses["repair"]) for a in ARMS[:-1]})
    for tag,mask in {"catch":arrays["margin"]<=0,"miss":arrays["margin"]>0,"inside5":(arrays["margin"]>=-5)&(arrays["margin"]<=0),"outside5":(arrays["margin"]>0)&(arrays["margin"]<=5)}.items():
        delta=arrays["repair"]-arrays["fixed"]
        n=mask.sum(axis=(1,2))
        summary[tag]=dict(count=int(mask.sum()),repair_over_fixed=paired((delta*mask).sum(axis=(1,2))[n>0]/n[n>0]))
    assert abs(summary["loss"]["null"]-3.48538373699)<1e-9
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=records),allow_nan=False,indent=1)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
