"""Fit failure-gated and frequency-matched surprise-gated broad movement components."""
import sys
sys.dont_write_bytecode = True
import importlib.util
import os
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / "movement_precision"
WORK = HERE.parents[5] / "codex" / "966-final-bayes" / "explore_after_loss"
WORK.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("precision", PRIOR / "evaluate.py")
prec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prec)
prec.engine.BUILD_DIR = prec.WORK = WORK
prec.LIB = WORK / "precision.dylib"
for key in ("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","JOBLIB_TEMP_FOLDER","MPLCONFIGDIR"):
    os.environ[key] = str(WORK)
import numpy as np
from scipy.special import erf
from scipy.optimize import minimize

engine = prec.engine
FOLDS = prec.FOLDS
ARMS = ("null","amplitude","miss","surprise")

def beam_surprise(obs, sd):
    """Positive-sum prediction on the authors' 360-state circular source grid."""
    angle = np.arange(360)
    dist = engine.circ_diff(angle[:,None], angle[None,:])
    drift = np.exp(-.5*(dist/15)**2)
    drift /= drift.sum(axis=1, keepdims=True)
    prior = np.full((len(obs),360),1/360)
    surprise = np.empty(obs.shape)
    for t in range(obs.shape[1]):
        err = engine.circ_diff(obs[:,t,None],angle)
        kernel = np.exp(-.5*(err/sd)**2)
        joint = prior*kernel
        z = joint.sum(axis=1)
        surprise[:,t] = -np.log(z/(np.sqrt(2*np.pi)*sd*erf(180/(np.sqrt(2)*sd))))
        prior = np.einsum("bi,ij->bj",joint/z[:,None],drift)
        assert np.isfinite(prior).all() and np.max(abs(prior.sum(axis=1)-1))<1e-12
    surprise[:,0] = np.log(360)
    return surprise

def encode(p):
    return np.array([np.log(p["sigma_resp"]),p["p_stay_lapse"],np.log(p["s0_deg"]),
                     (p["k"]/.2)**2,p["wide_share"],np.log(p["wide_sd_ratio"]),0.])

def shares(x):
    return (x[4],x[4]+(.95-x[4])*x[6])

def likelihood(fn, groups, x, strict=False):
    total = 0.
    gradient = np.zeros(7)
    scores = []
    for flag,rows in enumerate(groups):
        y=x[:6].copy()
        y[4]=shares(x)[flag]
        ll, grad, vals = prec.score(fn,rows,y,True,strict)
        total += ll
        gradient[:6] += grad
        if flag:
            gradient[4] -= grad[4]*x[6]
            gradient[6] += grad[4]*(.95-x[4])
        scores.append(vals)
    return total,gradient,scores

def grouped(rows, event):
    return [np.ascontiguousarray(rows[event==i]) for i in (0,1)]

def fit(fn, rows, event, start):
    groups=grouped(rows,event)
    n=event.size
    def obj(x):
        ll,g,_=likelihood(fn,groups,x)
        return -ll/n,-g/n
    seed=start.copy()
    seed[4]=.12
    seed[5]=np.log(3)
    seed[6]=.3
    candidates=[(obj(start)[0],start)]
    for x in (start,seed):
        r=minimize(obj,x,method="L-BFGS-B",jac=True,bounds=[*prec.RANGE,(0,1)],
                   options=dict(maxiter=180,ftol=1e-12,gtol=2e-7,maxls=40))
        candidates.append((r.fun,r.x))
    return min(candidates,key=lambda c:c[0])[1]

def evaluate(fn,rows,event,x):
    out=np.empty(event.shape)
    for i,vals in enumerate(likelihood(fn,grouped(rows,event),x,True)[2]):
        out[event==i]=vals
    return out

def main():
    prec.build()
    fn=prec.scorer()
    data=engine.load_data()
    old=json.loads((PRIOR/"results.json").read_text())["subjects"]
    orig=np.load(PRIOR/"heldout.npz")
    assert list(orig["subjects"])==data.ids==[s["subject"] for s in old]
    shape=data.obs[:,:,:-1].shape
    fields=(*ARMS,"high_surprise","oriented_residual","moved","edge","miss_event","main_width")
    arrays={k:np.zeros(shape) for k in fields}
    arrays["null"][:]=orig["constant"]
    out=[]
    for i,pid in enumerate(data.ids):
        folds=[]
        obs,pad=data.obs[i],data.paddle[i]
        miss=data.hit[i,:,:-1]==0
        edge=abs(engine.circ_diff(obs[:,:-1],pad[:,:-1]))-data.width[i,:,:-1]/2
        arrays["edge"][i]=edge
        arrays["miss_event"][i]=miss
        assert np.array_equal(edge>=0,miss)
        arrays["moved"][i]=abs(engine.circ_diff(pad[:,1:],pad[:,:-1]))>3
        for f,prev in enumerate(old[i]["folds"]):
            t=FOLDS==f
            archive=prev["signal_mix"]
            assert np.array_equal(archive["test_blocks"],np.flatnonzero(t))
            sd=archive["noise_sd"]
            start=encode(archive["params"])
            rows,ideal=prec.make_rows(obs,pad,sd)
            surprise=beam_surprise(obs[:,:-1],sd)
            threshold=np.quantile(surprise[~t],1-miss[~t].mean())
            high=surprise>threshold
            arrays["high_surprise"][i,t]=high[t]
            deg=engine.circ_diff(pad[:,1:],ideal[:,:-1])
            arrays["oriented_residual"][i,t]=deg[t]*np.sign(engine.circ_diff(pad[:,:-1],ideal[:,:-1])[t])
            record={"noise_sd":sd,"test_blocks":np.flatnonzero(t).tolist(),"threshold":threshold,"null":prev["constant"]}
            for arm,event in (("amplitude",miss),("miss",miss),("surprise",high)):
                x=start if arm=="amplitude" else fit(fn,rows[~t],event[~t],start)
                train=likelihood(fn,grouped(rows[~t],event[~t]),x,True)[0]
                assert train>=archive["train_log_likelihood"]-.0001
                vals=evaluate(fn,rows[t],event[t],x)
                arrays[arm][i,t]=vals
                if arm=="amplitude":
                    assert np.max(abs(vals-orig["signal_mix"][i,t]))<1e-8
                    arrays["main_width"][i,t]=np.sqrt(np.exp(2*x[2])+.04*x[3]*rows[t,:,3])
                params=prec.public_params(x)
                params["high_wide_share"]=shares(x)[1]
                record[arm]=dict(params=params,train_log_likelihood=train,heldout_nll=-vals.mean())
            folds.append(record)
        out.append(dict(subject=pid,folds=folds,loss={k:-arrays[k][i].mean() for k in ARMS}))
        print(i+1,flush=True)
    assert all(np.isfinite(v).all() for v in arrays.values())
    assert abs(-arrays["null"].mean()-3.48538373699)<1e-10
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**arrays)
    loss={k:-arrays[k].mean(axis=(1,2)) for k in ARMS}
    gains={a+"_over_"+b:prec.paired(loss[b]-loss[a]) for a,b in (("miss","surprise"),("miss","amplitude"),("miss","null"),("surprise","amplitude"))}
    summary=dict(loss={k:v.mean() for k,v in loss.items()},gain=gains)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=out),allow_nan=False,indent=1)+"\n")
    print(summary)

if __name__=="__main__":
    main()
