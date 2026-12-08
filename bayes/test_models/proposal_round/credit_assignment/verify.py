"""Synthetic recovery, causal feature checks and held-out replay."""
from evaluate import (np, json, HERE, BAYES, engine, predictors, FOLDS, kappa, loc_ll,
                      width_ll, fit, expit, logit, erf, i0e, arrays_at)

def synthetic():
    rng = np.random.default_rng(743)
    e = np.array([29.,30.,59.9,60.,60.1,65.])
    narrow = np.zeros(len(e),bool)
    loc, width = predictors(e,narrow,np.zeros_like(e))
    assert np.array_equal(loc["primary"][:,-1],[0,.25,.25,1,1,1])
    assert np.array_equal(width["primary"][:,-1],[0,1,1,0,0,0])
    assert np.array_equal(predictors(e,~narrow,np.zeros_like(e))[0]["primary"][:,-1],[0,0,0,.75,.75,.75])
    # The same participant, unchanged earned reward and a one-degree error difference.
    err = rng.choice([59.5,60.5],5000)
    X = predictors(err,np.zeros(len(err),bool),np.zeros_like(err))[0]["primary"]
    X = X[:,[0,-1]]
    do_move = rng.random(len(err)) < expit(-1.2+2*X[:,-1])
    moved = np.rad2deg(rng.vonmises(np.deg2rad(32),kappa(5),len(err)))
    stayed = np.rad2deg(rng.vonmises(0,3283,len(err)))
    actual = np.where(do_move,moved,stayed)
    stay = 3283*(np.cos(np.deg2rad(actual))-1)-np.log(360*i0e(3283))
    rows=(np.zeros(len(err)),stay,np.cos(np.deg2rad(actual-32))-1)
    p=fit(loc_ll,X,rows,np.array([0,0,np.log(kappa(8))]),True)
    assert abs(p[1]-2)<.3
    return p[1]

def replay():
    d=engine.load_data()
    src=json.loads((HERE/"results.json").read_text())["subjects"]
    saved=np.load(HERE/"heldout.npz")
    vals=np.load(BAYES.parent/"scratch/claude/lab/cache/exact_constant_noise.npz")
    max_diff=0.
    prev = engine.moved_last_time(d)
    assert np.all(prev[:,:,0]==0)
    assert np.array_equal(prev[:,:,1:].astype(bool),abs(engine.circ_diff(d.paddle[:,:,1:],d.paddle[:,:,:-1]))>1e-9)
    for i, subject in enumerate(src):
        assert saved["subjects"][i]==d.ids[i]==subject["subject"]
        seen=np.zeros(15,int)
        for f, rec in enumerate(subject["folds"]):
            ix=FOLDS==f
            assert rec["blocks"]==np.flatnonzero(ix).tolist()
            seen[ix]+=1
            e=abs(engine.circ_diff(d.obs[i,ix,:-1],d.paddle[i,ix,:-1]))
            wide=d.width[i,ix,:-1]>90
            loc, wid = predictors(e,wide,prev[i,ix,:-1])
            # Apart from participant history, perturbing future trials cannot alter rows before t.
            for t in (0,48,98):
                changed=e.copy()
                changed[:,t+1:]=142
                assert np.array_equal(predictors(changed,wide,prev[i,ix,:-1])[0]["primary"][:,:t+1],loc["primary"][:,:t+1])
            pp=rec["null"]
            offset=logit((1-pp["p_stay_lapse"])*erf(e/(np.sqrt(2)*pp["sigma_resp"]))/erf(180/(np.sqrt(2)*pp["sigma_resp"])))
            actual=d.paddle[i,ix,1:]
            stay=3283*(np.cos(np.deg2rad(actual-d.paddle[i,ix,:-1]))-1)-np.log(360*i0e(3283))
            cos=np.cos(np.deg2rad(actual-vals["ideal"][i,f,ix,:-1]))-1
            rows=tuple(a.ravel() for a in (offset,stay,cos))
            for a in ("primary","rival","geometry"):
                X=loc[a]
                l=loc_ll(np.array(rec[a]["parameters"]),X.reshape(-1,X.shape[-1]),rows)[0].reshape(3,99)
                w="width_"+a
                X=wid[a]
                y=(d.width[i,ix,1:]>90).astype(float).ravel()
                wl=width_ll(np.array(rec[w]["parameters"]),X.reshape(-1,X.shape[-1]),(y,))[0].reshape(3,99)
                max_diff=max(max_diff,float(abs(l-saved[a][i,ix]).max()),float(abs(wl-saved[w][i,ix]).max()))
        assert np.all(seen==1)
    assert max_diff<1e-9
    return max_diff

if __name__=="__main__":
    result=dict(simulated_credit_coefficient=2.,recovered=float(synthetic()),max_trial_replay_error=replay())
    print(result)
    (HERE/"checks.json").write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")
