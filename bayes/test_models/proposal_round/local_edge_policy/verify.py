"""Independent held-out score reconstruction, chronology and synthetic gate recovery."""
from evaluate import *


def direct(arm, design, obs, paddle, ideal, params):
    actual = paddle[:,1:]
    if arm=="original":
        sig,lapse,sd=params
        err=np.abs(engine.circ_diff(obs[:,:-1],paddle[:,:-1]))
        pm=(1-lapse)*erf(err/(sig*np.sqrt(2)))/erf(180/(sig*np.sqrt(2)))
    else:
        pm=.0001+.9998*expit(design[:,:-1]@params[:-1])
    def log_deg(k,center):
        return -2*k*np.sin(np.deg2rad(actual-center)/2.)**2-np.log(360*i0e(k))
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log(pm)+log_deg(kappa(params[-1]),ideal[:,:-1]),
                            np.log1p(-pm)+log_deg(3283.,paddle[:,:-1]))


def synth(effect):
    rng=np.random.default_rng(23)
    n=16000
    rr=rng.uniform(0,2,(n,2))
    history=rng.integers(0,2,(n,2))
    design=columns(rr,history)
    paddle=np.zeros((n,2))
    ideal=np.full((n,2),48.)
    obs=30.*rr
    truth=np.array([-.35,1.0,.4,.35,-.25,.4,effect])
    z=np.einsum('ij,j->i',design[:,0],truth)
    assert np.isfinite(z).all()
    move=rng.random(n)<(.0001+.9998*expit(z))
    paddle[:,1]=np.where(move,48.,0.)+np.rad2deg(rng.vonmises(0,np.where(move,kappa(6.),3283.)))
    train=np.arange(n)%2==0
    vals={}
    for k in (6,7):
        dd=design[:,:,:k]
        _,param=engine.fit_columns(obs[train],paddle[train],ideal[train],dd[train],np.r_[np.zeros(k),8.])
        vals[k]=(param,direct("alt",dd[~train],obs[~train],paddle[~train],ideal[~train],param).mean())
    gain=vals[7][1]-vals[6][1]
    assert abs(vals[7][0][-2]-effect)<.45
    return dict(true_jump=effect,fitted_jump=vals[7][0][-2],gain=gain)


def main():
    data=engine.load_data()
    rows=json.loads((HERE/"results.json").read_text())["subjects"]
    archived=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    assert data.ids==[s["subject"] for s in rows]
    saved=np.load(HERE/"heldout.npz")
    rr=engine.relative_error(data)
    prev=engine.moved_last_time(data)
    assert np.array_equal((rr<1), data.hit.astype(bool))
    assert np.all(prev[:,:,0]==0)
    # Alter every observation and every action after t: prior error/history and aim at t must agree.
    idx,t0=0,22
    obs=data.obs[idx].copy()
    paddle=data.paddle[idx].copy()
    width=data.width[idx].copy()
    obs[:,t0+1:] = np.mod(obs[:,t0+1:]+73,360)
    paddle[:,t0+1:] = np.mod(paddle[:,t0+1:]+37,360)
    width[:,t0+1:] = 180-width[:,t0+1:]
    changed=engine.Data(["X"],obs[None],paddle[None],width[None],np.zeros((1,*obs.shape)))
    before=columns(rr[idx],prev[idx])
    after=columns(engine.relative_error(changed)[0],engine.moved_last_time(changed)[0])
    assert np.array_equal(before[:,:t0+1],after[:,:t0+1])
    assert np.allclose(aims(data.obs[idx],12.)[:,:t0+1],aims(obs,12.)[:,:t0+1],atol=1e-12,rtol=0)
    worst_trial=worst_archive=worst_train=0.
    for idx,r in enumerate(rows):
        obs,paddle=data.obs[idx],data.paddle[idx]
        design=columns(rr[idx],prev[idx])
        get_aim=lru_cache(None)(lambda sd:aims(obs,sd))
        for f,fold in enumerate(r["folds"]):
            test=FOLD==f
            assert fold["test_blocks"]==np.flatnonzero(test).tolist()
            for arm in ARMS:
                fit=fold[arm]
                p=np.array(list(fit["params"].values()))
                x=design[:,:,:len(p)-1]
                ll=direct(arm,x,obs,paddle,get_aim(fit["noise_sd"]),p)
                worst_trial=max(worst_trial,float(np.max(abs(ll[test]-saved[f"{arm}_ll"][idx,test]))))
                worst_train=max(worst_train,abs(ll[~test].sum()-fit["train_ll"]))
                if arm=="original":
                    worst_archive=max(worst_archive,abs(-ll[test].mean()-archived[idx]["folds"][f]["heldout_log_loss"]))
                assert abs(-ll[test].mean()-fit["loss"])<1e-9, (idx,f,arm,-ll[test].mean(),fit["loss"])
            assert fold["jump"]["train_ll"]+1e-6>=fold["continuous"]["train_ll"]>=fold["geometry"]["train_ll"]-1e-6
    assert worst_trial<1e-8 and worst_archive<1e-10 and worst_train<1e-5
    synth_jump,synth_smooth=synth(1.8),synth(0.)
    assert synth_jump["gain"]>.002 and abs(synth_smooth["gain"])<.002
    at_edge=columns(np.array([1-1e-8,1,1+1e-8]),np.zeros(3))
    assert np.max(np.abs(np.diff(at_edge[:,:-1],axis=0)))<1e-6
    assert np.array_equal(at_edge[:,-1],np.array([0,1,1]))
    checks=dict(max_trial_discrepancy=worst_trial,max_train_total_discrepancy=worst_train,
                max_original_archive_fold_discrepancy=worst_archive,
                original_mean=-saved["original_ll"].mean(),synthetic_jump=synth_jump,synthetic_continuous=synth_smooth,
                scored_trials=int(saved["original_ll"].size),prospective_input_check=True,nested_training_check=True)
    assert abs(checks["original_mean"]-3.48538373699)<1e-10
    (HERE/"checks.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    main()
