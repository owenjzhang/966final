"""Independent, direct-grid observer test plus reconstruction of sensitivity likelihoods."""
import evaluate as m
import transient as tr
import json
import numpy as np
from scipy.special import expit, logsumexp
from core import reference

def direct():
    x=np.array([356.,5.2,351.,28.,72.,210.,198.,262.])
    a=np.array([333.,324.,15.,30.,42.,3.,250.,206.])
    G=np.arange(360.)
    drift=np.exp(-.5*(m.e.engine.circ_diff(G[:,None],G)/15.)**2)
    drift/=drift.sum(axis=0)
    reward=reference._expected_reward_table((17.,))
    worst=0.
    for persist in (False,True):
        for r in m.R:
            prior=np.full(360,1./360)
            origin=0.
            preds=[]
            for t,beam in enumerate(x):
                center=np.rad2deg(np.angle(np.sum(prior*np.exp(1j*np.deg2rad(G+origin)))))
                yaw=r*m.e.engine.circ_diff(a[t], center) if t else 0
                shift=origin+yaw
                lik=np.exp(-.5*(m.e.engine.circ_diff(beam,G+shift)/17.)**2)
                updated=prior*lik
                with np.errstate(all="ignore"):
                    proposed=drift @ (updated/updated.sum())
                    utilities=proposed @ reward
                assert np.isfinite(utilities).all() and np.isclose(proposed.sum(),1.)
                preds.append((reference.base.LOC_GRID[np.argmax(utilities)//2]+shift)%360)
                if persist:
                    prior,origin=proposed,shift
                else:
                    ll=np.exp(-.5*(m.e.engine.circ_diff(beam,G)/17.)**2)
                    posterior=prior*ll
                    with np.errstate(all="ignore"):
                        prior=drift @ (posterior/posterior.sum())
            fn=m.aims if persist else tr.targets
            actual=fn(x,a,17.,r)
            worst=max(worst,float(np.max(abs(m.e.engine.circ_diff(actual,preds)))))
    assert worst<1e-7,worst
    return worst

def independent(rows,p,start):
    x=np.array(p["theta"])
    w=expit(x[4]) if x[4]>-25 else 0.
    terms=[rows[:,:,3]]
    for j,v in enumerate((1-w,w)):
        if v==0:
            continue
        g=np.full(rows[:,:,0].shape,x[j])
        if start:
            g[:,0]=1
        terms.append(rows[:,:,2]+np.log(v)+m.e.vm(rows[:,:,0]-g*rows[:,:,1],3283./(1+np.exp(2*x[2+j]))))
    return logsumexp(np.stack(terms),axis=0)

def main():
    data,arc=m.e.inputs()
    direct_err=direct()
    errors={}
    for name in ("block_start","transient","refined"):
        rec=json.loads((m.HERE/(name+"_results.json")).read_text())["subjects"]
        vals=np.load(m.HERE/(name+"_heldout.npz"))
        assert [s["subject"] for s in rec]==data.ids==list(vals["subjects"])
        start=name=="block_start"
        biggest=0.
        for i,s in enumerate(rec):
            for f,fold in enumerate(s["folds"]):
                b=[f,f+5,f+10]
                for k,p in (fold.items() if name!="transient" else [("ll",fold)]):
                    obs,pad=data.obs[i,b],data.paddle[i,b]
                    tar=(tr.targets if name=="transient" else m.aims)(obs,pad,p["sd"],p["r"])
                    rows=m.e.features(obs,pad,tar,arc[i]["folds"][f]["params"])
                    ll=independent(rows,p,start)
                    biggest=max(biggest,float(np.max(abs(ll-vals[k][i,b]))))
                    assert np.isfinite(ll).all()
        assert biggest<1e-8
        errors[name]=biggest
    out=dict(max_direct_observer_degrees=direct_err,maximum_independent_log_density_error=errors)
    m.e.save_json(m.HERE/"sensitivity_checks.json",out)
    print(out)
if __name__=="__main__":
    main()
