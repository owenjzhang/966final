"""Fold-trained counterfactual repair models for next location and width."""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
sys.dont_write_bytecode = True
for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import json
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import i0e, i1e, erf, expit, log_expit, logit
from scipy.stats import ttest_1samp
sys.path.insert(0, str(BAYES))
from core import engine
engine.BUILD_DIR = HERE / ".work"
FOLDS = np.arange(15) % 5
ARMS = ("geometry","rival","primary")

def kappa(sd):
    target = np.exp(-np.deg2rad(sd)**2/2)
    return brentq(lambda k: i1e(k)/i0e(k)-target, .001, 1e5)

def predictors(error, wide, previous):
    half = np.where(wide, 60., 30.)
    miss = (error >= half).astype(float)
    relative = error / half
    common = [np.ones_like(error), wide, miss, wide*miss, (1-miss)*relative,
              miss*np.clip(relative-1,0,3),previous]
    center = miss*np.where(wide,15.,20.)
    possible = miss*(~wide)
    rescue = possible*15*(error<60)
    smooth = possible*15*expit((60-error)/6)
    def columns(extra):
        return np.stack(common+extra,axis=-1)
    loc = dict(geometry=columns([]), primary=columns([(center-rescue)/20]),
               rival=columns([(center-smooth)/20]))
    width = dict(geometry=columns([]), primary=columns([rescue/15]),rival=columns([smooth/15]))
    return loc, width

def arrays_at(rows, mask):
    return tuple(a[mask].reshape(-1) for a in rows)

def loc_ll(param, X, rows):
    offset, stay, cosine = rows
    beta, k = param[:-1], np.exp(param[-1])
    z = offset + np.einsum("ij,j->i", X, beta)
    move = log_expit(z) + k*cosine-np.log(360*i0e(k))
    ll = np.logaddexp(move, log_expit(-z)+stay)
    responsibility = np.exp(move-ll)
    grad = np.r_[np.einsum("ij,i->j", X, responsibility-expit(z)), np.sum(responsibility*(cosine + 1-i1e(k)/i0e(k)))*k]
    return ll, grad

def width_ll(param, X, rows):
    y, = rows
    z = np.einsum("ij,j->i", X, param)
    direction = 2*y-1
    return log_expit(direction*z), np.einsum("ij,i->j", X, y-expit(z))

def fit(fn, X, rows, init, sign):
    ncol = X.shape[1]
    def obj(p):
        ll, grad = fn(p, X, rows)
        grad[:ncol] -= p[:ncol]
        return -ll.sum()+.5*np.sum(p[:ncol]**2), -grad
    bounds = [(-20,20)]*ncol
    if sign:
        bounds[-1]=(0,20)
    if fn == loc_ll:
        bounds += [(np.log(kappa(40)),np.log(kappa(.5)))]
    sol = minimize(obj,init,jac=True,method="L-BFGS-B",bounds=bounds,
                   options=dict(ftol=1e-12,gtol=1e-6,maxiter=400,maxls=50))
    assert sol.success,sol.message
    return sol.x

def paired(diff):
    return dict(gain=float(diff.mean()),se=float(diff.std(ddof=1)/np.sqrt(diff.size)),
                participants=int(diff.size),positive=int((diff>1e-9).sum()),
                p=float(ttest_1samp(diff,0).pvalue))

def main():
    data = engine.load_data()
    archived = json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    cache = np.load(BAYES.parent/"scratch/claude/lab/cache/exact_constant_noise.npz")
    assert cache["ideal_vs_engine_max_diff"]==0
    ideals, noise = cache["ideal"],cache["noise_sd"]
    shape = data.obs.shape[:2]+(99,)
    logs = {a:np.full(shape,np.nan) for a in ("null",*ARMS,*["width_"+a for a in ARMS])}
    error = abs(engine.circ_diff(data.obs[:,:,:-1],data.paddle[:,:,:-1]))
    wide = data.width[:,:,:-1]>90
    next_wide = (data.width[:,:,1:]>90).astype(float)
    previous = engine.moved_last_time(data)[:,:,:99]
    subjects = []
    for i, old in enumerate(archived):
        assert data.ids[i] == old["subject"]
        designs = predictors(error[i],wide[i],previous[i])
        now,nxt = data.paddle[i,:,:-1],data.paddle[i,:,1:]
        stay = 3283*(np.cos(np.deg2rad(nxt-now)) - 1)-np.log(360*i0e(3283))
        folds = []
        for f, archive in enumerate(old["folds"]):
            test = FOLDS == f
            assert np.flatnonzero(test).tolist()==archive["test_blocks"] and abs(archive["noise_sd"]-noise[i,f])<1e-9
            par=archive["params"]
            sig, lapse = par["sigma_resp"],par["p_stay_lapse"]
            offset = logit((1-lapse)*erf(error[i]/(np.sqrt(2)*sig))/erf(180/(np.sqrt(2)*sig)))
            cosine = np.cos(np.deg2rad(nxt-ideals[i,f,:,:-1]))-1
            loc_data = (offset,stay,cosine)
            lk = np.log(kappa(par["move_sd_deg"]))
            z = designs[0]["geometry"][test].reshape(-1,7)
            ll = loc_ll(np.r_[np.zeros(7),lk],z,arrays_at(loc_data,test))[0]
            logs["null"][i,test]=ll.reshape(3,99)
            assert abs(-ll.mean()-archive["heldout_log_loss"]) < 1e-9
            record = dict(blocks=archive["test_blocks"],noise_sd=noise[i,f],null=par)
            for ds,fn,rows,prefix in ((designs[0],loc_ll,loc_data,""),(designs[1],width_ll,(next_wide[i],),"width_")):
                for a in ARMS:
                    X=ds[a]
                    init = np.zeros(X.shape[-1])
                    if a!="geometry":
                        init[:-1]=record[prefix+"geometry"]["parameters"][:7]
                    if fn==loc_ll:
                        init = np.r_[init,lk if a=="geometry" else record["geometry"]["parameters"][-1]]
                    p=fit(fn,X[~test].reshape(-1,X.shape[-1]),arrays_at(rows,~test),init,a!="geometry")
                    ll=fn(p,X[test].reshape(-1,X.shape[-1]),arrays_at(rows,test))[0]
                    logs[prefix+a][i,test]=ll.reshape(3,99)
                    record[prefix+a]=dict(parameters=p.tolist(),heldout_loss=-ll.mean())
            record["null_loss"]=archive["heldout_log_loss"]
            folds.append(record)
        subjects.append(dict(subject=old["subject"],folds=folds,loss={a:-v[i].mean() for a,v in logs.items()}))
    assert all(np.isfinite(v).all() for v in logs.values())
    assert abs(-logs["null"].mean()-3.48538373699)<1e-10
    narrow_edge=(~wide)&(abs(error-60)<=8)
    def diff(a,b,mask):
        count=mask.sum(axis=(1,2))
        keep=count>0
        return paired(((logs[a]-logs[b])*mask).sum(axis=(1,2))[keep]/count[keep])
    summary={}
    for name, mask in (("all", np.ones(shape,bool)), ("near",narrow_edge)):
        summary[name]={a+"_over_"+b:diff(a,b,mask) for a,b in [
            ("primary","null"),("primary","rival"),("primary","geometry"),("rival","null"),
            ("width_primary","width_rival"),("width_primary","width_geometry")]}
    summary["means"]={a:-v.mean() for a,v in logs.items()}
    moved=abs(engine.circ_diff(data.paddle[:,:,1:],data.paddle[:,:,:-1]))>1e-9
    summary["edge"]={}
    for side,m in (("inside",narrow_edge&(error<60)),("outside",narrow_edge&(error>=60))):
        summary["edge"][side]=dict(count=int(m.sum()),subjects=int(m.any(axis=(1,2)).sum()),
                                  widened=next_wide[m].mean(),relocated=moved[m].mean())
    np.savez_compressed(HERE/"heldout.npz",**logs,error=error,wide=wide,subjects=data.ids)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=subjects),allow_nan=False,indent=1))
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
