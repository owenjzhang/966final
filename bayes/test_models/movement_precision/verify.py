"""Independent SciPy checks of held-out densities, normalization, and parameter recovery."""
import sys
sys.dont_write_bytecode = True
from evaluate import (HERE, WORK, ARMS, FOLDS, ARCHIVE, build, engine, fit_response,
                      make_rows, public_params, score, scorer)
import json
import numpy as np
from scipy.special import erf, i0e, i1e, logsumexp
from scipy.stats import vonmises


def concentration(sd):
    # Vector inversion by bisection; only scaled SciPy special functions are used.
    s = np.deg2rad(np.asarray(sd))
    r = np.exp(-.5*s*s)
    hi = np.maximum(1, 2/s**2)
    lo = np.zeros_like(s)
    for _ in range(58):
        mid = (lo+hi)/2
        small = i1e(mid)/i0e(mid) < r
        lo = np.where(small,mid,lo)
        hi = np.where(small,hi,mid)
    return (lo+hi)/2


def independent(obs,paddle,ideal,p,shift=0):
    prev,actual=paddle[:,:-1],paddle[:,1:]
    amplitude=np.abs(engine.circ_diff(ideal[:,:-1],prev))
    sd=np.hypot(p["s0_deg"],p["k"]*np.roll(amplitude,shift,axis=1))
    miss=np.abs(engine.circ_diff(obs[:,:-1],prev))
    z=p["sigma_resp"]*np.sqrt(2.)
    move=(1-p["p_stay_lapse"])*erf(miss/z)/erf(180/z)
    radians=np.pi/180.
    logmove=np.full_like(move,-np.inf)
    np.log(move,out=logmove,where=move>0)
    terms=[np.log1p(-move)+vonmises.logpdf((actual-prev)*radians,3283)]
    for weight,factor in ((1-p["wide_share"],1),(p["wide_share"],p["wide_sd_ratio"])):
        if weight>0:
            terms.append(logmove+np.log(weight)+vonmises.logpdf((actual-ideal[:,:-1])*radians,concentration(sd*factor)))
    return logsumexp(terms,axis=0)+np.log(radians)


def all_scores():
    data=engine.load_data()
    with np.load(HERE/"heldout.npz") as logs:
        assert list(logs["subjects"])==data.ids
        results=json.loads((HERE/"results.json").read_text())
        archived=json.loads(ARCHIVE.read_text())["subjects"]
        assert len(results["subjects"])==30
        max_diff,group_diff,nested_diff,original_diff,rotation_diff=0.,0.,0.,0.,0.
        for i,s in enumerate(results["subjects"]):
            obs=data.obs[i]; paddle=data.paddle[i]
            for fold,rec in enumerate(s["folds"]):
                test=FOLDS==fold
                for a in ARMS:
                    r=rec[a]
                    p=r["params"]
                    cond=np.zeros(100,dtype=np.uint8); sd=r["noise_sd"]
                    ideal=np.stack([engine.ideal_locations(b,cond,engine.constant_noise(sd)) for b in obs[test]])
                    ll=independent(obs[test],paddle[test],ideal,p)
                    max_diff=max(max_diff,float(abs(ll-logs[a][i,test]).max()))
                    group_diff=max(group_diff,abs(ll.mean()+r["heldout_nll"]))
                    if a=="constant":
                        old=archived[i]["folds"][fold]
                        original=np.stack([engine.block_log_likelihood(b,y,h,[p["sigma_resp"],p["p_stay_lapse"],p["s0_deg"]])
                                           for b,y,h in zip(obs[test],paddle[test],ideal)])
                        nested_diff=max(nested_diff,float(abs(original-ll).max()))
                        original_diff=max(original_diff,abs(old["heldout_log_loss"]+ll.mean()))
                    if a=="signal_mix":
                        rotated=np.mean([independent(obs[test],paddle[test],ideal,p,k) for k in (33,66)],axis=0)
                        rotation_diff=max(rotation_diff,float(abs(rotated-logs["rotated"][i,test]).max()))
    out=dict(independent_trial_log_density_max_error=max_diff,independent_fold_nll_max_error=group_diff,
             baseline_core_max_trial_difference=nested_diff,baseline_archive_max_fold_difference=original_diff,
             rotated_max_trial_difference=rotation_diff)
    assert max(out.values())<1e-8,out
    return out


def numerical(fn):
    grid = np.arange(-180,180,.05)
    totals=[]
    for a in (0,5,37,90,179):
        for k in (0,.5):
            sd=.5
            rows=np.column_stack([np.full(len(grid),24.),vonmises.logpdf(np.deg2rad(grid),3283)+np.log(np.pi/180),
                                  np.cos(np.deg2rad(grid-a))-1,np.full(len(grid),a*a)])
            for frac in (0,.5,.95):
                x=np.array([np.log(8),.07,np.log(sd),(k/.2)**2,frac,np.log(8)])
                vals=score(fn,rows,x,True,True)[2]
                totals.append(np.exp(vals).sum()*.05)
    data=engine.load_data(1)
    rows=make_rows(data.obs[0,:3],data.paddle[0,:3],14)[0].reshape(-1,4)
    x=np.array([np.log(7),.13,np.log(9),.7,.2,np.log(4)])
    _,grad,_=score(fn,rows,x,True)
    step=np.eye(6)*1e-5
    numerical=np.array([(score(fn,rows,x+d,True)[0]-score(fn,rows,x-d,True)[0])/(2e-5) for d in step])
    normerr=float(np.max(abs(np.array(totals)-1)))
    graderr=float(np.max(abs((grad-numerical)/np.maximum(1,abs(grad)))))
    assert normerr<1e-9 and graderr<1e-5,(normerr,graderr)
    return dict(max_normalization_error=normerr,max_relative_gradient_error=graderr)


def synthetic(fn,slope,seed):
    n=16000
    rng=np.random.default_rng(seed)
    amp=rng.uniform(0,90,n)
    miss=rng.uniform(0,100,n)
    move=rng.uniform(size=n)<.9*erf(miss/(7*np.sqrt(2)))/erf(180/(7*np.sqrt(2)))
    wide=rng.random(n)<.12
    sd=np.hypot(5,slope*amp)*np.where(wide,3.5,1.)
    actual=np.rad2deg(rng.vonmises(np.deg2rad(amp),concentration(sd)))
    actual[~move]=np.rad2deg(rng.vonmises(0,3283,(~move).sum()))
    stay=vonmises.logpdf(np.deg2rad(actual),3283)+np.log(np.pi/180)
    rows=np.stack([miss,stay,np.cos(np.deg2rad(actual-amp))-1,amp**2],axis=1)
    x=np.array([np.log(8),.08,np.log(6),1.,.1,np.log(3)])
    lc,xc=fit_response(fn,rows[:n//2],x,"constant_mix")
    ls,xs=fit_response(fn,rows[:n//2],x,"signal_mix")
    p=public_params(xs)
    gain=(score(fn,rows[n//2:],xs,True,True)[0]-score(fn,rows[n//2:],xc,True,True)[0])/(n//2)
    assert abs(p["k"]-slope)<.035 and (gain>.04 if slope else abs(gain)<.004)
    return dict(true_k=slope,fitted=p,gain_over_constant_mix=gain,n_train=n//2,n_test=n//2)


if __name__=="__main__":
    build()
    fn=scorer()
    out=dict(real_data=all_scores(),numerics=numerical(fn),
             synthetic_signal=synthetic(fn,.30,92923),synthetic_constant=synthetic(fn,0.,81052))
    (HERE/"checks.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(json.dumps(out,indent=1))
