"""Audit timing, core fold identities, an independent density calculation, and lag recovery."""
import evaluate as e
import numpy as np
from scipy.special import i0e, logsumexp

def main():
    d=e.engine.load_data()
    trials=e.rule.Trials(d)
    gate=e.tolerance.gate(trials)[0]
    state=e.lag(trials.recent_fraction(e.tolerance.MEMORY)[0],1,e.rule.NEUTRAL_FRACTION)-e.rule.NEUTRAL_FRACTION
    archive=e.json.loads((e.BAYES/"test_models/visible_target/results.json").read_text())["subjects"]
    out=e.json.loads((e.HERE/"results.json").read_text())
    saved=np.load(e.HERE/"heldout.npz")
    assert np.array_equal(saved["subjects"],d.ids)
    # Change feedback t-1 while leaving observed paddles fixed; base gate/state at t must not change.
    from copy import copy
    t=35
    pulse=copy(d)
    pulse.obs=d.obs.copy()
    pulse.obs[0,0,t-1]+=4.
    altered=e.rule.Trials(pulse)
    assert np.array_equal(e.tolerance.gate(altered)[0][0,0,t],gate[0,0,t])
    np.testing.assert_allclose(altered.recent_fraction(e.tolerance.MEMORY)[0,0,t-1],
                               trials.recent_fraction(e.tolerance.MEMORY)[0,0,t-1])
    assert pulse.obs[0,0,t]==d.obs[0,0,t]
    checks={}
    maxerr=0.
    maxgrad=0.
    for b in range(15):
        f=b%5
        report=out["subjects"][0]["folds"][f]["signed"]
        th=np.array(archive[0]["folds"][f]["models"]["beam"]["theta"])
        sd=report["sd"]
        beam=trials.error[0,b:b+1]
        move=trials.move[0,b:b+1]
        raw=d.obs[0,b:b+1,:-1]
        ideal=e.engine.ideal_locations(d.obs[0,b],d.hit[0,b],e.engine.constant_noise(sd))
        old=np.zeros(99);old[1:]=e.circ(raw[0,:-1],raw[0,1:])
        ancient=np.zeros(99);ancient[2:]=e.circ(ideal[:-3],raw[0,2:])
        mot1=np.r_[0.,move[0,:-1]]
        mot2=np.r_[0.,0.,move[0,:-2]]
        assert np.allclose(saved["old"][0,b],old)
        x=np.stack((beam[0],ancient,mot1,mot2,old),axis=-1)
        par=np.array(report["theta"])
        den,c,k,m=e.baseline(th,gate[0,b:b+1],state[b:b+1],beam,move,trials.half[0,b:b+1])
        c=c[0];m=m[0];k=k[0]
        c[:,1:3]+=np.einsum("ij,j->i",x,par)[:,None]
        with np.errstate(divide="ignore"):
            logp=logsumexp(np.log(m)+k*(np.cos((move[0,:,None]-c)*e.RAD)-1)-np.log(360*i0e(k)),axis=1)
        maxerr=max(maxerr,float(abs(logp-saved["signed"][0,b]).max()))
        g=e.score(par,x,den[0],True)[1]
        for j in range(5):
            h=np.zeros(5);h[j]=1e-6
            est=-(e.score(par+h,x,den[0]).mean()-e.score(par-h,x,den[0]).mean())/(2e-6)
            maxgrad=max(maxgrad,float(abs(g[j]-est)))
    assert maxerr<1e-10 and maxgrad<1e-6,(maxerr,maxgrad)
    # Independent tilts of a normalized single-moving-component von Mises branch.
    rng=np.random.default_rng(783)
    n=6000
    x=rng.normal(0,20,(n,5))
    truth=np.array([.1,.14,.05,-.08,-.25])
    k=90.
    y=np.einsum("ij,j->i",x,truth)*e.RAD+rng.vonmises(0,k,n)
    den=np.stack((np.full(n,-np.inf),np.full(n,-np.log(360*i0e(k))),np.full(n,-np.inf),
                  np.full(n,k),np.full(n,k),y),axis=-1)
    _,recovered=e.fit(x,den,[(-1.5,1.5)]*5,[np.zeros(5)])
    assert np.max(abs(recovered-truth))<.015
    checks=dict(verified_subject_order=True,causal_gate_and_history_under_old_beam_perturbation=True,
                maximum_heldout_replay_error=maxerr,maximum_gradient_error=maxgrad,
                synthetic_true=truth.tolist(),synthetic_recovered=recovered.tolist(),finite_trials=int(saved["signed"].size))
    (e.HERE/"checks.json").write_text(e.json.dumps(checks,indent=1)+"\n")
    print(checks)
if __name__=="__main__":
    main()
