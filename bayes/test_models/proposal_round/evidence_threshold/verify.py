"""Reconstruct saved trial scores with an explicit sum and independent densities."""
import json
from functools import lru_cache
from pathlib import Path
import evaluate
import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e, erf

HERE = Path(__file__).resolve().parent


def delta(a,b):
    return (a-b+180.)%360.-180.


@lru_cache(None)
def concentration(sd):
    ratio=np.exp(-.5*np.radians(sd)**2)
    return brentq(lambda k:i1e(k)/i0e(k)-ratio, .00001, 100000.)


def log_vm(x,mu,k):
    # A density per degree, using a sine identity to retain narrow-peak precision.
    return -2*k*np.sin(np.radians(delta(x,mu))/2)**2-np.log(360*i0e(k))


def explicit(obs,paddle):
    errors=delta(obs,paddle)
    signed=np.zeros_like(errors)
    sizes=signed.copy()
    duration=signed.copy()
    for t in range(1,len(errors)):
        for lag in range(1,t+1):
            if abs(delta(paddle[t-lag],paddle[t-lag+1]))>1e-9:
                break
            signed[t]+=errors[t-lag]/2.**lag
            sizes[t]+=abs(errors[t-lag])/2.**lag
            duration[t]+=1./2.**lag
    return errors,signed,sizes,duration


def verify():
    r=json.loads((HERE/"results.json").read_text())
    data=evaluate.engine.load_data()
    archive=json.loads((evaluate.BAYES/"models/constant_noise/results.json").read_text())
    trial_checks=0
    maximum=fold_maximum=gate_maximum=0.
    with np.load(HERE/"heldout.npz") as held:
        assert list(held["subjects"])==data.ids
        # Load once as indexing the npz file otherwise decompresses it on each call.
        arrays={k:held[k] for k in held.files}
    cond=np.zeros(100,np.uint8)
    for s,row in enumerate(r["subjects"]):
        assert row["subject"]==data.ids[s]
        for f,fold in enumerate(row["folds"]):
            assert fold["test_blocks"]==list(range(f,15,5))
            losses={arm:[] for arm in evaluate.ARMS}
            for b in fold["test_blocks"]:
                obs,p=data.obs[s,b],data.paddle[s,b]
                err,history,mag,duration=explicit(obs,p)
                targets={}
                for arm in evaluate.ARMS:
                    fit=fold[arm]
                    if arm in ("ordinary","frozen_zero"):
                        cue=abs(err)
                    elif arm=="signed":
                        cue=abs(err+fit["weight"]*history)
                    elif arm=="unsigned":
                        cue=abs(err)+fit["weight"]*mag
                    else:
                        cue=abs(err)*np.exp2(fit["weight"]*duration)
                    sig,lapse,sd=[fit["params"][key] for key in evaluate.engine.PARAM_NAMES]
                    prob=(1-lapse)*erf(np.minimum(cue[:-1],180.)/(sig*np.sqrt(2)))/erf(180./(sig*np.sqrt(2)))
                    if fit["noise_sd"] not in targets:
                        targets[fit["noise_sd"]]=evaluate.engine.ideal_locations(obs,cond,evaluate.engine.constant_noise(fit["noise_sd"]))
                    aim=targets[fit["noise_sd"]][:-1]
                    with np.errstate(divide="ignore"):
                        ll=np.logaddexp(np.log1p(-prob)+log_vm(p[1:],p[:-1],3283.),
                                        np.log(prob)+log_vm(p[1:],aim,concentration(sd)))
                    maximum=max(maximum,float(np.max(abs(ll-arrays[arm][s,b]))))
                    gate_maximum=max(gate_maximum,float(np.max(abs(prob-arrays["gate_"+arm][s,b]))))
                    losses[arm].append(-ll.mean())
                    trial_checks+=len(ll)
            for arm in evaluate.ARMS:
                fold_maximum=max(fold_maximum,abs(np.mean(losses[arm])-fold[arm]["heldout_log_loss"]))
            fold_maximum=max(fold_maximum,abs(np.mean(losses["ordinary"])-archive["subjects"][s]["folds"][f]["heldout_log_loss"]))
    assert maximum<1e-8 and gate_maximum<1e-12 and fold_maximum<1e-10
    out=dict(scores_reconstructed=trial_checks,max_abs_per_response_log_density=float(maximum),
             max_abs_move_probability=gate_maximum,max_abs_fold_loss=float(fold_maximum),**evaluate.checks())
    (HERE/"checks.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    verify()
