"""Check the native reward readout, trial timing, saved fits, and paired outcome."""
from evaluate import HERE, centered, contrasts, engine, expit, features, json, np
from scipy.special import ndtr

def dense(obs, hit, sd, beta):
    grid = np.arange(360)
    kernel = np.exp(-.5*(engine.circ_diff(grid[:,None], grid)/15)**2)
    kernel /= kernel.sum(axis=0)
    rel = engine.circ_diff(np.arange(0,360,2)[None,:], grid[:,None])
    widths = np.array([60.,120.])
    lo = rel[:,:,None]-widths/2
    hi = rel[:,:,None]+widths/2
    cdf = lambda z: ndtr(z/sd)
    probability = np.where(lo < -180, cdf(hi)-cdf(-180)+cdf(180)-cdf(lo+360),
                           np.where(hi > 180, cdf(hi-360)-cdf(-180)+cdf(180)-cdf(lo),
                                    cdf(hi)-cdf(lo)))
    reward = np.array([20,15])*probability-10
    def step(state, emission):
        posterior = state*emission
        return np.einsum("ij,j->i",kernel,posterior/posterior.sum())
    def value(state):
        u = np.einsum("g,gaw->aw",state,reward).max(axis=0)
        return u[1]-u[0]
    neutral = weighted = np.ones(360)/360
    out = []
    for beam, caught in zip(obs,hit):
        ordin = np.exp(-.5*(engine.circ_diff(grid,beam)/sd)**2)
        emission = ordin if caught else ordin**beta
        instant = step(neutral,emission)
        weighted = step(weighted,emission)
        neutral = step(neutral,ordin)
        out.append([value(state) for state in (neutral,instant,weighted)])
    return np.array(out)

def main():
    data = engine.load_data()
    d=np.load(HERE/"heldout.npz")
    obs=np.array([[350.,2.,17.,40.,322.,180.,30.,64.]])
    hit=np.array([[1,0,1,0,0,0,1,0]], dtype=np.uint8)
    discrepancies=[]
    for beta in (0.25,1.,3.2):
        forecast=contrasts(obs,hit,16.,beta)[0]
        expected=dense(obs[0],hit[0],16.,beta)[:-1]
        np.testing.assert_allclose(forecast,expected,atol=1e-7,rtol=1e-10)
        discrepancies.append(np.max(np.abs(forecast-expected)))
        # Swapping first hit on a shared neutral prior cannot produce earlier memory.
        np.testing.assert_allclose(forecast[:2,1],forecast[:2,2],atol=1e-11)
        if beta==1:
            np.testing.assert_allclose(forecast[:,0],forecast[:,2],atol=0)
    original=contrasts(obs,hit,16.,3)
    altered=obs.copy()
    altered[:,4:]+=100
    np.testing.assert_array_equal(original[:,:4],contrasts(altered,hit,16.,3)[:,:4])

    np.testing.assert_array_equal(d["y"], np.isclose(data.width[:,:,1:],120).astype(float))
    assert d["y"].shape==(30,15,99)
    np.testing.assert_allclose(d["loss"], np.logaddexp(0, (1-2*d["y"][...,None])*d["logits"]),
                               atol=1e-14,rtol=1e-12)
    scores=d["loss"].mean(axis=(1,2))
    result=json.loads((HERE/"results.json").read_text())
    assert abs(result["gains"]["persistent_vs_immediate"]["mean"] - (scores[:,1]-scores[:,2]).mean())<1e-14
    maxgrad=0
    maxerr=0
    for s in range(len(data.ids)):
        obs,hit=data.obs[s],data.hit[s]
        x=features(obs,data.paddle[s],data.width[s],hit)
        for f in range(5):
            tr=np.arange(15)%5 != f
            sd,beta,donor = d["location_params"][s,f]
            n,i,p=np.moveaxis(contrasts(obs,hit,sd,beta), -1, 0)
            _,di,dp=np.moveaxis(contrasts(obs,hit,sd,donor), -1, 0)
            theta=d["theta"][s,f]
            nuisance=np.einsum("bti,i->bt",x,theta)
            base=nuisance + centered(i,tr)/5
            residual=expit(base[tr])-d["y"][s,tr]
            ridge=theta.copy()
            ridge[0]*=1e-5
            gradient=np.einsum("bti,bt->i",x[tr],residual)+ridge
            maxgrad=max(maxgrad,np.max(abs(gradient)))
            rebuilt=np.stack([base+centered(n-i,tr)/5,base,base+centered(p-i,tr)/5,
                              base+centered(dp-di,tr)/5],axis=-1)
            maxerr=max(maxerr,np.max(abs(rebuilt[~tr]-d["logits"][s,~tr])))
    assert maxgrad<.005 and maxerr<1e-12
    checks=dict(dense_max_abs_error=max(discrepancies),predictor_replay_max_abs_error=maxerr,
                training_max_gradient_component=maxgrad,wide_choices=int(d["y"].sum()),
                narrow_choices=int(d["y"].size-d["y"].sum()),timing_checks="pass")
    (HERE/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks)
if __name__=="__main__":
    main()
