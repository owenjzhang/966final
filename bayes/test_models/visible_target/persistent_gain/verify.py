"""Check short-path enumeration and held-out calibration of the fitted filters."""
import sys
sys.dont_write_bytecode = True
import itertools
import json
from pathlib import Path
from evaluate import HERE, ROOT, parent, KINDS, components, filter_blocks, paired, write_json, CLIP
import numpy as np
from scipy.special import expit
from scipy.stats import vonmises


def short_enumeration(rows, pi, rho, delta):
    """Enumerate all paths; sum their (scaled) joint densities over trials."""
    total = 0.
    for states in itertools.product(range(2),repeat=len(rows)):
        prob = pi if states[0] else 1-pi
        for t,(state,row) in enumerate(zip(states,rows)):
            if t:
                transition = rho*states[t-1]+(1-rho)*pi
                prob *= transition if state else 1-transition
            _,stay,ordinary,extra,eta = row
            move = expit(np.clip(eta+(state-pi)*delta,-CLIP,CLIP))
            prob *= (1-move)*stay+move*(extra if state else ordinary)
        total += prob
    return np.log(total)+rows[:,0].sum()


def arc(center, mu, concentration):
    """Probability in the ±3-degree arc about center, allowing wraparound."""
    z = parent.engine.circ_diff(center,mu)
    return np.clip(vonmises.cdf(np.deg2rad(z+3),concentration)-
                   vonmises.cdf(np.deg2rad(z-3),concentration),0,1)


def main():
    archive = json.loads((ROOT/"results.json").read_text())["subjects"]
    fits = json.loads((HERE/"fits.json").read_text())
    held = np.load(HERE/"heldout.npz")
    check = {k:{} for k in ("moving","near_gain_target_separated")}
    enumeration_error = 0.
    for s,person in enumerate(archive):
        cache = {}
        for f,rec in enumerate(person["folds"]):
            fold = fits[5*s+f]
            assert fold["subject"]==person["subject"] and fold["fold"]==f
            test = parent.BLOCK==f
            sd = rec["noise_sd"]
            if sd not in cache:
                cache[sd] = parent.features(s,sd)[0]
            rows = cache[sd][test]
            y = rows[...,0]
            for kind,typ in KINDS.items():
                theta = np.array(rec["models"][kind]["theta"])
                base = theta[13] if theta[13]>-25 else -np.inf
                pack,_,_,mu,extra = components(rows,theta,kind)
                parts = parent.distribution(rows,theta,typ)
                eta = pack[...,4]
                wide = expit(theta[11])
                for arm in ("iid_split","persistent_split"):
                    name = kind+"_"+arm
                    item = fold["models"][name]
                    pi,rho,delta = (item[k] for k in ("pi","rho","delta"))
                    x = np.array([item["logit_adjustment"],rho,delta])
                    _,_,ll,q = filter_blocks(pack,base,x)
                    np.testing.assert_allclose(ll, held[name][s,test],atol=1e-8,rtol=0)
                    if f==0 and s<3:
                        enum = short_enumeration(pack[0,:6],pi,rho,delta)
                        enumeration_error = max(enumeration_error,abs(enum-ll[0,:6].sum()))
                    p0 = expit(np.clip(eta-pi*delta,-CLIP,CLIP))
                    p1 = expit(np.clip(eta+(1-pi)*delta,-CLIP,CLIP))
                    m0,m1 = (1-q)*p0,q*p1
                    for key in check:
                        if key=="moving":
                            center = 0.
                            mask = np.ones(y.shape,bool)
                            obs = (abs(y)>3)
                        elif kind=="scaled_beam":
                            center = extra
                            mask = (abs(parent.engine.circ_diff(center,mu))>10)&(abs(center)>10)&(pi>0)
                            obs = abs(parent.engine.circ_diff(y,center))<=3
                        else:
                            continue
                        contributions = [(1-m0-m1)*arc(center,0.,3283.),
                            m0*((1-wide)*arc(center,mu,parts[1][2])+wide*arc(center,mu,parts[2][2])),
                            m1*arc(center,extra,parts[3][2])]
                        pred = np.sum(contributions,axis=0)
                        if key=="moving":
                            pred = 1-pred
                        assert np.all((pred>=-1e-10)&(pred<=1+1e-10))
                        result = check[key].setdefault(name,np.zeros((len(archive),3)))
                        result[s] += [mask.sum(),obs[mask].sum(),pred[mask].sum()]
    assert enumeration_error<1e-9
    out = {}
    for key,arms in check.items():
        out[key] = {}
        for name,aggregate in arms.items():
            n,obs,pred = aggregate.sum(axis=0)
            keep = aggregate[:,0]>0
            gap = (aggregate[keep,2]-aggregate[keep,1])/aggregate[keep,0]
            out[key][name] = dict(responses=int(n),events=int(obs),observed_rate=obs/n,predicted_rate=pred/n,
                                   by_person_prediction_minus_observed=paired(gap))
    write_json("checks.json",dict(max_six_trial_enumeration_error=enumeration_error,calibration=out))


if __name__=="__main__":
    main()
