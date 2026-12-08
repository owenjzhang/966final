"""Fit partial Bayesian corrections while preserving the authors' observer and movement gate."""
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
BAYES = HERE.parents[2]
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for k in ("TMPDIR","TMP","TEMP","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH"):
    os.environ[k] = str(WORK)
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k] = "1"
tempfile.tempdir = str(WORK)
sys.path.insert(0,str(BAYES))
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import erf, i0e, i1e, expit, logit
from scipy.stats import t as student
from core import engine
engine.BUILD_DIR = WORK

ARMS = ("authors","single","unit_two_widths","one_gain_two_widths","two_gains_shared_width","two_gains_two_widths")
# Equal indices tie coordinates; negative entries are fixed at the seed.
FREE = {"single":(0,0,1,1,-1), "unit_two_widths":(-1,-1,0,1,2),
        "one_gain_two_widths":(0,0,1,2,3), "two_gains_shared_width":(0,1,2,2,3),
        "two_gains_two_widths":(0,1,2,3,4)}
BOX = [(0.,2.)]*2+[(np.log(.01),np.log(300.))]*2+[(-15.,15.)]

def save_json(path, obj):
    path.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n")

@lru_cache(None)
def native():
    src=HERE/"gain.cpp"
    dll=WORK/"gain.dylib"
    if not dll.exists() or dll.stat().st_mtime < max(src.stat().st_mtime,(BAYES/"core/response.hpp").stat().st_mtime):
        subprocess.run([*engine.COMPILE,"-I",str(BAYES/"core"),str(src),"-o",str(dll)],check=True)
    fn=ctypes.CDLL(str(dll)).evaluate_gain
    arr=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[arr,ctypes.c_int,arr,arr,arr]
    fn.restype=ctypes.c_double
    return fn

def score(rows,x):
    rows=np.ascontiguousarray(rows.reshape(-1,4))
    grad=np.empty(5)
    vals=np.empty(len(rows))
    total=native()(rows,len(rows),np.ascontiguousarray(x,float),grad,vals)
    return total,grad,vals

def vm(y,k):
    return k*(np.cos(np.deg2rad(y))-1.)-np.log(360.*i0e(k))

def features(obs,paddle,aim,params):
    moved=engine.circ_diff(paddle[:,1:],paddle[:,:-1])
    delta=engine.circ_diff(aim[:,:-1],paddle[:,:-1])
    err=abs(engine.circ_diff(obs[:,:-1],paddle[:,:-1]))
    scale=params["sigma_resp"]*np.sqrt(2.)
    pm=(1.-params["p_stay_lapse"])*erf(err/scale)/erf(180./scale)
    logm=np.full_like(pm,-np.inf)
    np.log(pm,out=logm,where=pm>0)
    return np.stack([moved,delta,logm,np.log1p(-pm)+vm(moved,3283.)],axis=-1)

def initial(params):
    circular_sd=np.deg2rad(params["move_sd_deg"])
    k=brentq(lambda a:i1e(a)/i0e(a)-np.exp(-.5*circular_sd**2),.001,20000.)
    w=np.log(3283./k-1.)/2
    assert BOX[2][0]<=w<=BOX[2][1]
    return np.array([1.,1.,w,w,-30.])

def make(g0,g1,w0,w1,weight):
    return np.array([g0,g1,np.log(w0),np.log(w1),logit(weight)])

def optimize(rows,arm,starts,eligible):
    idx=np.array(FREE[arm])
    first=[np.flatnonzero(idx==i)[0] for i in range(idx.max()+1)]
    bounds=[BOX[j] for j in first]
    best=max([(score(rows,x)[0],x) for x in eligible],key=lambda v:v[0])
    for seed in starts:
        def expand(u):
            x=seed.copy()
            x[idx>=0]=u[idx[idx>=0]]
            return x
        def obj(u):
            ll,grad,_=score(rows,expand(u))
            reduced=np.bincount(idx[idx>=0],weights=grad[idx>=0],minlength=len(u))
            return -ll/len(rows),-reduced/len(rows)
        opt=minimize(obj,np.clip(seed[first],*np.asarray(bounds).T),method="L-BFGS-B",jac=True,
                     bounds=bounds,options=dict(maxiter=150,gtol=4e-8,ftol=2e-12,maxls=35))
        candidate=expand(opt.x)
        ll=-opt.fun*len(rows)
        if ll>best[0]:
            best=ll,candidate
    return best[1]

def with_split(x):
    y=x.copy()
    y[4]=0.
    y[2:4]+=np.array([-.6,.6])
    return y

def fit_models(rows,base):
    fits={"authors":base}
    lean=base.copy()
    lean[:2]=.5
    fits["single"]=optimize(rows,"single",[base,lean],[base])
    unit_starts=[with_split(base), make(1,1,3,25,.4),make(1,1,12,65,.15)]
    unit=fits["unit_two_widths"]=optimize(rows,"unit_two_widths",unit_starts,[base])
    single=fits["single"]
    seeded=unit.copy()
    seeded[:2]=single[0]
    fits["one_gain_two_widths"]=optimize(rows,"one_gain_two_widths",
        [unit,seeded,with_split(single),make(.5,.5,4,35,.25)],[single,unit])
    equal=[make(g,h,w,w,p) for g,h,w,p in ((.25,1.,9.,.5),(.7,1.35,15,.25),
                                              (.05,.75,6,.7),(.4,1.65,18,.15))]
    fits["two_gains_shared_width"]=optimize(rows,"two_gains_shared_width",equal,[single])
    common=fits["one_gain_two_widths"]
    starts=[common.copy(),fits["two_gains_shared_width"]]
    for diff in (.18,-.18,.45,-.45):
        z=common.copy()
        z[:2]=np.clip(common[0]+np.array([-diff,diff]),0.,2.)
        starts.append(z)
    starts.extend([make(.25,1.,4.,25,.4),make(.25,1.,25.,4.,.6),make(.8,1.5,6.,22.,.25)])
    fits["two_gains_two_widths"]=optimize(rows,"two_gains_two_widths",starts,
        [common,fits["two_gains_shared_width"]])
    return fits

def parameters(x):
    w=expit(x[4]) if x[4]>=-25 else 0.
    entries=[(x[0],np.exp(x[2]),1-w),(x[1],np.exp(x[3]),w)]
    return [dict(gain=g,extra_scale_deg=s,move_share=p) for g,s,p in sorted(entries)]

@lru_cache(None)
def inputs():
    archive=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    data=engine.load_data()
    assert data.ids==[s["subject"] for s in archive]
    return data,archive

def subject(s):
    data,archive=inputs()
    obs,paddle=data.obs[s],data.paddle[s]
    saved={arm:np.empty((15,99)) for arm in ARMS}
    folds=[]
    aims={}
    null_error=0.
    for f,old in enumerate(archive[s]["folds"]):
        test=np.arange(15)%5==f
        assert np.flatnonzero(test).tolist()==old["test_blocks"]
        sd=old["noise_sd"]
        if sd not in aims:
            aims[sd]=np.stack([engine.ideal_locations(o,h,engine.constant_noise(sd)) for o,h in zip(obs,data.hit[s])])
        params=old["params"]
        rows=features(obs,paddle,aims[sd],params)
        train=np.ascontiguousarray(rows[~test].reshape(-1,4))
        fit=fit_models(train,initial(params))
        original=np.stack([engine.block_log_likelihood(o,p,a,[params[k] for k in engine.PARAM_NAMES])
                           for o,p,a in zip(obs,paddle,aims[sd])])
        null_error=max(null_error,float(np.max(abs(original-score(rows,fit["authors"])[2].reshape(15,99)))))
        assert null_error<1e-8 and abs(original[~test].sum()-old["train_log_likelihood"])<1e-7
        fold={"fold":f,"test_blocks":old["test_blocks"],"noise_sd":sd,"models":{}}
        for arm,x in fit.items():
            ll,_,held=score(rows[test],x)
            saved[arm][test]=held.reshape(3,99)
            fold["models"][arm]={"theta":x.tolist(),"components":parameters(x),"train_ll":score(train,x)[0],
                                 "heldout_loss":-ll/held.size}
        folds.append(fold)
    summary={"subject":data.ids[s],"folds":folds,"losses":{arm:float(-v.mean()) for arm,v in saved.items()},
             "max_author_abs_error":null_error}
    save_json(WORK/f"subject-{s}.json",summary)
    np.savez_compressed(WORK/f"subject-{s}.npz",**saved)
    print(f"Completed participant {s+1}/30",flush=True)

def paired(d):
    mean=float(d.mean())
    width=float(student.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
    return {"gain":mean,"ci95":[mean-width,mean+width],"better":int((d>1e-10).sum()),
            "tied":int((abs(d)<=1e-10).sum()),"worse":int((d< -1e-10).sum())}

def collect():
    data,_=inputs()
    rec=[json.loads((WORK/f"subject-{s}.json").read_text()) for s in range(len(data.ids))]
    vals={a:[] for a in ARMS}
    for s in range(len(data.ids)):
        with np.load(WORK/f"subject-{s}.npz") as arc:
            for a in ARMS:
                vals[a].append(arc[a])
    vals={a:np.stack(v) for a,v in vals.items()}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    pairs=[(a,"authors") for a in ARMS[1:]]+[(ARMS[-1],a) for a in ARMS[1:-1]]+[(ARMS[3],ARMS[2]),(ARMS[3],ARMS[1])]
    contrasts={f"{a}_over_{b}":paired((vals[a]-vals[b]).mean(axis=(1,2))) for a,b in pairs}
    components=np.array([[[[p[k] for k in ("gain","extra_scale_deg","move_share")]
                          for p in f["models"][ARMS[-1]]["components"]] for f in r["folds"]] for r in rec])
    gaps=components[:,:,1,0]-components[:,:,0,0]
    enough=np.min(components[:,:,:,2],axis=2)>=.10
    keep=(np.median(gaps,axis=1)>=.20)&(enough.sum(axis=1)>=3)
    summary={"attribution_threshold_met":int(keep.sum()),"of_participants":len(keep),
             "meeting_threshold_subjects":[s for s,q in zip(data.ids,keep) if q],
             "cooccurring_threshold_in_3_folds":int(np.sum(((gaps>=.2)&enough).sum(axis=1)>=3)),
             "median_subject_median_fold_components":np.median(np.median(components,axis=1),axis=0).tolist()}
    one_gain={}
    for arm in ("single","one_gain_two_widths"):
        g=np.array([np.median([f["models"][arm]["theta"][0] for f in r["folds"]]) for r in rec])
        one_gain[arm]={"participant_medians":g.tolist(),"min":float(g.min()),"max":float(g.max()),
                       "quartiles":np.quantile(g,[.25,.5,.75]).tolist(),"below_unit":int((g<1.).sum()),
                       "below_0.90":int((g<.90).sum()),"below_0.75":int((g<.75).sum())}
    out={"n_responses":vals["authors"].size,"subjects":rec,"gain_support":summary,"single_gains":one_gain,
         "mean_losses":{a:float(-v.mean()) for a,v in vals.items()},"contrasts":contrasts}
    save_json(HERE/"results.json",out)
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**vals)
    print(json.dumps({k:v for k,v in out.items() if k!="subjects"},indent=1))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    engine.library()
    native()
    inputs()
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(subject,range(len(inputs()[0].ids))))
    collect()
