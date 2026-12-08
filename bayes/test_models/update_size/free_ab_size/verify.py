"""Independent signed geometry, exact target and original motor-score replay for every held-out prediction."""
import json
import sys
from pathlib import Path
import numpy as np
from evaluate import ARMS,HERE,expand,c


def wrap(y):return (y+180)%360-180


def independent_inputs(data):
    p=data.paddle;obs=data.obs
    d=wrap(p[:,:,1:-1]-p[:,:,:-2]);u=wrap(obs[:,:,1:-1]-p[:,:,:-2])
    gap=wrap(obs[:,:,1:-1]-p[:,:,1:-1]);half=data.width[:,:,1:-1]/2
    e=np.zeros_like(p[:,:,:-1]);m=e.copy()
    valid=(u*d>0)&(abs(d)>1e-9)&(abs(u)>1e-9)&(abs(u)<180-1e-9)&(abs(d)<180-1e-9)
    valid &= (abs(abs(d)-abs(u))>1e-9)&(abs(gap)>=half)
    e[:,:,2:]=np.where(valid,np.sign(abs(d)-abs(u)),0)[:,:,:-1]
    m[:,:,2:]=np.where(valid,np.maximum(0,abs(gap)-half),0)[:,:,:-1]
    return e,m


def check(individual):
    dr=HERE/"individual" if individual else HERE
    data,arc=c.inputs()
    records=json.loads((dr/"results.json").read_text())
    held=np.load(dr/"heldout.npz")
    sign,m=independent_inputs(data)
    assert np.array_equal(sign,held["sign"])
    assert abs(m-held["size_degrees"]).max()<1e-8
    f=m/(30.+m)
    maxll=0.; train_gap=[];weak=[];audit=[]
    for s in range(len(data.ids)):
        for fold in range(5):
            doc=(records["subjects"][s]["folds"] if individual else records["folds"])[fold]
            _,test=c.fold_masks(fold)
            fits=doc["fits"]
            train_gap.append(fits["size"]["exact_loglik"]-max(fits[k]["exact_loglik"] for k in ARMS[:-1]))
            if "weak_class_default" in fits["size"]:
                weak.append(dict(subject=data.ids[s],fold=fold,**fits["size"]["weak_class_default"]))
            if individual:audit.append(fits["size"]["audit_extra_gain"])
            params=arc[s]["folds"][fold]["params"]
            for arm in ARMS:
                over,under=(fits[arm]["params"][k] for k in ("over","under"))
                power=np.where(sign[s,test]>0,over["intercept_power"]*np.exp(over["slope_log"]*f[s,test]),
                               np.where(sign[s,test]<0,under["intercept_power"]*np.exp(under["slope_log"]*f[s,test]),1))
                target=c.trajectory(data.obs[s,test],arc[s]["folds"][fold]["noise_sd"],power)
                for i,block in enumerate(np.flatnonzero(test)):
                    ll=c.engine.block_log_likelihood(data.obs[s,block],data.paddle[s,block],np.r_[target[i],target[i,-1]],
                                                     [params[k] for k in c.engine.PARAM_NAMES])
                    maxll=max(maxll,float(abs(held[arm][s,block]-ll).max()))
    assert maxll<1e-6 and min(train_gap)>-1e-7
    out=dict(max_trial_replay_error=maxll,smallest_exact_nested_train_gain=min(train_gap),
             heldout_trials=int(m.size),weak_class_default=weak)
    if individual:out["multistart_gain_quantiles_0_50_90_100"]=np.quantile(audit,[0,.5,.9,1]).tolist()
    (dr/"checks.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(out)

if __name__=="__main__":
    for individual in (False,True):check(individual)
