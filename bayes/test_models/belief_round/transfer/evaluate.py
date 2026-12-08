"""Transfer training-only location evidence weights into binary width predictions."""
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
for key in ("TMPDIR", "CLANG_MODULE_CACHE_PATH"):
    os.environ[key] = str(WORK)
sys.path.insert(0, str(BAYES))

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t, ttest_1samp
from core import engine
engine.BUILD_DIR = WORK


@lru_cache(None)
def library():
    src = HERE / "readout.cpp"
    lib = WORK / "readout.dylib"
    if not lib.exists() or any(p.stat().st_mtime > lib.stat().st_mtime
                               for p in (src, *engine.HERE.glob("*.hpp"))):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(engine.HERE),
                        str(src), "-o", str(lib)], check=True)
    native = ctypes.CDLL(str(lib))
    arr = lambda dtype: np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
    native.transfer_contrasts.argtypes = [arr(float), arr(np.uint8), ctypes.c_int, ctypes.c_int,
                                         ctypes.c_double, ctypes.c_double, arr(float)]
    native.transfer_contrasts.restype = ctypes.c_int
    return native


def contrasts(obs, hit, sd, beta):
    out = np.empty((*obs.shape, 3))
    err = library().transfer_contrasts(np.ascontiguousarray(obs), np.ascontiguousarray(hit),
                                       *obs.shape, sd, beta, out)
    if err:
        raise ArithmeticError(f"undefined belief {err}")
    return out[:, :-1, :]


def lag(value):
    return np.concatenate([np.zeros_like(value[:, :1]), value[:, :-1]], axis=1)


def trace(value):
    state = np.zeros_like(value)
    # Normalized EW mean from previous observations only.
    mass = 0.0
    total = np.zeros(len(value))
    for j in range(1, value.shape[1]):
        total = 0.5 * total + value[:, j-1]
        mass = 0.5 * mass + 1
        state[:, j] = total / mass
    return state


def features(obs, paddle, width, hit):
    wide = np.asarray(width > 90, float)
    prev = lag(wide)
    miss = np.asarray(1 - hit, float)
    abs_err = abs(engine.circ_diff(obs, paddle))/30
    edge = np.maximum(abs_err-width/60, 0)
    moved = engine.circ_diff(paddle, lag(paddle))/30
    beam_change = abs(engine.circ_diff(obs, lag(obs)))/30
    moved[:, 0] = beam_change[:, 0] = 0
    trial = np.broadcast_to(np.arange(obs.shape[1]), obs.shape)
    switched = (wide != prev) & (trial > 0)
    return np.stack([np.ones_like(wide), wide, prev, switched, miss, lag(miss),
                     wide*miss, lag(wide*miss), moved, abs(moved), abs_err, lag(abs_err),
                     edge, lag(edge), beam_change, lag(beam_change), trace(miss), trace(abs_err),
                     trial == 0, trial < 5], axis=-1)[:, :-1]


def centered(arr, train):
    return arr-arr[train].mean()


def fit(x, y, offset):
    x = np.ascontiguousarray(x.reshape(-1,x.shape[-1]))
    y = y.ravel()
    offset = offset.ravel()
    penalty = np.ones(x.shape[1])
    penalty[0] = 1e-5
    def objective(theta):
        logits = np.einsum('ij,j->i', x, theta) + offset
        loss = np.logaddexp(0, logits)-y*logits
        return loss.sum()+0.5*np.dot(penalty*theta,theta), np.einsum('ij,i->j', x, expit(logits)-y)+penalty*theta
    result = minimize(objective,np.zeros(x.shape[-1]),method="L-BFGS-B",jac=True,
                      options={"ftol":1e-13, "gtol":1e-7, "maxiter":1000})
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


NAMES = ["neutral", "immediate", "persistent", "swapped"]


def summary(gain):
    sem = gain.std(ddof=1)/np.sqrt(len(gain))
    mean = gain.mean()
    return dict(mean=mean, sem=sem, ci95=(mean + np.array([-1,1])*t.ppf(.975,len(gain)-1)*sem).tolist(),
                p=float(ttest_1samp(gain,0).pvalue), positive=int((gain>1e-12).sum()),
                negative=int((gain < -1e-12).sum()))


def main():
    data = engine.load_data()
    archive = json.loads((BAYES/"models/evidence_mult/results.json").read_text())["subjects"]
    assert [a["subject"] for a in archive] == data.ids == sorted(data.ids)
    y = np.asarray(data.width[:,:,1:] > 90,float)
    np.testing.assert_allclose(data.width, np.where(data.width > 90, 120, 60))
    assert 0 < y.sum() < y.size
    logits = np.full((*y.shape,4),np.nan)
    payoff = np.full_like(logits,np.nan)
    theta = []
    pars = np.empty((len(data.ids), 5, 3))
    for s, (obs,paddle,width,hit) in enumerate(zip(data.obs,data.paddle,data.width,data.hit)):
        x = features(obs,paddle,width,hit)
        fitted = []
        for f in range(5):
            train = np.arange(len(obs))%5 != f
            a = archive[s]["folds"][f]
            other = archive[(s+1)%len(archive)]["folds"][f]
            assert a["test_blocks"] == other["test_blocks"] == np.where(~train)[0].tolist()
            sd, beta, donor = a["noise_sd"], a["miss_evidence_mult"], other["miss_evidence_mult"]
            pars[s,f] = sd,beta,donor
            n,i,p = np.moveaxis(contrasts(obs,hit,sd,beta), -1, 0)
            _,di,dp = np.moveaxis(contrasts(obs,hit,sd,donor), -1, 0)
            base = centered(i,train)/5
            params = fit(x[train],y[s,train],base[train])
            fitted.append(params)
            offsets = np.stack([centered(n-i,train), np.zeros_like(i),
                                centered(p-i,train), centered(dp-di,train)], axis=-1)/5
            logits[s,~train] = (np.einsum('bti,i->bt', x[~train], params) + base[~train])[...,None]+offsets[~train]
            payoff[s,~train] = np.stack([n,i,p,dp-di],axis=-1)[~train]
        theta.append(fitted)
    loss = np.logaddexp(0,logits)-y[...,None]*logits
    assert np.all(np.isfinite(loss))
    scores = loss.mean(axis=(1,2))
    gains = {name:summary(scores[:,a]-scores[:,b]) for name,a,b in [
        ("persistent_vs_immediate",1,2),("own_vs_swapped",3,2),("immediate_vs_neutral",0,1),
        ("swapped_vs_immediate",1,3)]}
    delta = logits[...,2]-logits[...,1]
    derivative = ((y-expit(logits[...,1]))*delta).mean(axis=(1,2))
    out = dict(n_subjects=len(data.ids), n_widths=y.size, means=dict(zip(NAMES,scores.mean(axis=0))),
               gains=gains, scale_free_direction=summary(derivative),
               mean_abs_lagged_logit=float(abs(delta).mean()),
               peak_abs_lagged_logit=float(abs(delta).max()),
               mean_abs_immediate_logit=float(abs(logits[...,1]-logits[...,0]).mean()))
    np.savez_compressed(HERE/"heldout.npz", subjects=data.ids,names=NAMES,y=y,logits=logits,
                        loss=loss,payoff=payoff,theta=theta,location_params=pars)
    (HERE/"results.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out,indent=1))

if __name__ == "__main__":
    main()
