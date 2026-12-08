"""Independent numerical checks for locality, chronology, normalization and detectability."""
import json
import numpy as np
from evaluate import HERE, ordinary, evaluate, fit, features, local
from scipy.special import i0e


def main():
    rng = np.random.default_rng(9192)
    # Fixed-state replay with nondegenerate copies, both ordinary move components and a stay.
    theta = np.array([1.,.2,.1,.5,-.2,.65,.9,.1,1.,1.4,.8,-.7,.5,-1.7,1.1,.85])
    turns = np.arange(-180.,180.,.05)
    n = len(turns)
    cols = np.tile([30.,8.,0.],(n,1))
    gate = np.tile([1.,.95,0.,0.,.3],(n,1))
    body, mu = ordinary(theta,turns,cols,gate,np.full(n,38.))
    mass = np.exp(evaluate(np.array([6.]),np.ones((n,1)),body)).sum()*.05
    assert abs(mass-1)<1e-10

    # A later move cannot change the covariates for predicting itself.
    arrays = [rng.normal(0,40,(3,99)),rng.choice([30.,60.],(3,99)),rng.normal(0,20,(3,99)),
              rng.normal(0,20,(3,99))]
    before = features(*arrays)[0]["step"]
    changed = [v.copy() for v in arrays]
    for i,x in enumerate(changed):
        x[:,20 if i==2 else 21:] = x[:,20 if i==2 else 21:][:,::-1]
    after = features(*changed)[0]["step"]
    assert np.array_equal(before[:,:21],after[:,:21])
    assert np.all(before[:,0,-1]==0)
    test_r = np.array([.749999,.999999,1.,1.250001])
    x = local(30*test_r,np.full(4,30.),1.)[-1]
    assert abs(x[2]-x[1]-1)<1e-5 and x[0]==x[-1]==0

    # A bona fide sharp edge should win against the smooth local ramp.
    # Independent trials with known von Mises noise isolate the edge-fitting code.
    n = 50000
    r = rng.uniform(.75,1.25,n)
    half = rng.choice([30.,60.],n)
    error = half*r*rng.choice([-1.,1.],n)
    w,ramp,step = local(error,half,1.)
    full = np.stack([w,ramp,step],axis=-1)
    kappa = 3283/26
    controls = {}
    for delta in (0.,6.):
        mu = np.sum(full * np.array([1.,2.,delta]),axis=-1)
        draws = np.rad2deg(rng.vonmises(np.deg2rad(mu),kappa))
        # Use a single normalized VM as a nested version of the mixture.
        den = np.stack((draws,np.full(n,kappa),np.full(n,kappa),np.full(n,-np.inf),
                        np.full(n,-np.log(360*i0e(kappa))),np.full(n,-np.inf)),axis=-1)
        split = n//2
        null,_ = fit(full[:split,:-1],den[:split],np.zeros(2))
        fit_step,_ = fit(full[:split],den[:split],np.r_[null,0.])
        gain = (evaluate(fit_step,full[split:],den[split:]) -
                evaluate(null,full[split:,:-1],den[split:])).mean()
        assert abs(fit_step[-1]-delta)<.7
        if delta:
            assert gain>.002
        controls[str(delta)] = dict(fitted_jump=fit_step[-1],gain=gain)
    checks = dict(numerical_integral=mass,prefix_invariant=True,block_reset_verified=True,
                  simulated_jump_recovery=controls)
    (HERE/"checks.json").write_text(json.dumps(checks,indent=1)+"\n")
    print(checks)


if __name__=="__main__":
    main()
