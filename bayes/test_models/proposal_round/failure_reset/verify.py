"""Verify reset recursion, forecast chronology, scoring units and fold records."""
from evaluate import ARMS, FOLDS, HERE, MODELS, build, engine, history, json, np
from core import reference


def mechanism():
    means = np.arange(360.)
    step = np.exp(-.5*(engine.circ_diff(means[:,None],means)/15)**2)
    step /= step.sum(axis=0)
    x = np.array([359.12,2.83,0.42,55.17,58.36,62.85,332.21,126.43])
    p = np.array([0.5,355.1,5.,2.71,61.23,64.11,323.6,169.5])
    w = np.array([60.,120.,60.,60.,120.,60.,60.,120.])
    tested = 0
    max_loc = max_reset = 0.
    for sd in (8.,20.,45.):
        reward = reference._expected_reward_table((sd,))
        for arm in ARMS:
            for transient in (False,True):
                for amp in (0.,.08,.8):
                    loc, mass = (v[0] for v in history(x[None],p[None],w[None],sd,amp,arm,transient))
                    prior = np.ones(360)/360
                    for i, (obs, action, width) in enumerate(zip(x,p,w)):
                        e = abs(engine.circ_diff(obs,action))
                        gate = {"loss": e>=width/2, "angular":e*e/(e*e+2025), "independent":1}[arm]
                        h = amp*gate
                        like = np.exp(-.5*(engine.circ_diff(obs,means)/sd)**2)
                        fresh = h*like/360
                        normal = prior*like
                        unnorm = (1-h)*normal+fresh
                        target = fresh.sum()/unnorm.sum()
                        post = unnorm/unnorm.sum()
                        with np.errstate(all="ignore"):
                            for_aim = step @ post
                            candidate = np.argmax(for_aim @ reward)//2/10.
                            prior = step @ (normal/normal.sum()) if transient else for_aim
                        max_loc = max(max_loc, abs(float(engine.circ_diff(candidate,loc[i]))))
                        max_reset = max(max_reset, abs(float(mass[i]-target)))
                        tested += 1
    assert max_loc<.10001 and max_reset<1e-9,(max_loc,max_reset)
    # Widen only the paddle on the first miss. The very same four beams precede the first split.
    wide = w.copy()
    wide[3] = 120
    def aims(width,arm,trans=False):
        return history(x[None],p[None],width[None],20.,.8,arm,trans)[0][0]
    loss_n,loss_w = aims(w,"loss"), aims(wide,"loss")
    assert np.array_equal(loss_n[:3],loss_w[:3])
    assert abs(engine.circ_diff(loss_n[3],loss_w[3]))>1
    assert abs(engine.circ_diff(loss_n[4],loss_w[4]))>1
    trans_n,trans_w = aims(w,"loss",True), aims(wide,"loss",True)
    assert np.array_equal(trans_n[4:],trans_w[4:])
    assert np.array_equal(aims(w,"angular"),aims(wide,"angular"))
    xp, pp, wp = (a.copy() for a in (x,p,w))
    xp[5:]=(xp[5:]+75)%360
    pp[5:]=(pp[5:]+125)%360
    wp[5:]=180.-wp[5:]
    for arm in ARMS:
        alt = history(xp[None],pp[None],wp[None],20,.8,arm)[0][0]
        assert np.array_equal(alt[:5],aims(w,arm)[:5])
    return dict(independent_filter_trials=tested,max_aim_difference_degrees=max_loc,
                max_posterior_reset_difference=max_reset,
                same_beams_narrow_primary_aims=loss_n[3:6].tolist(),same_beams_wide_primary_aims=loss_w[3:6].tolist(),
                same_beams_narrow_transient_aims=trans_n[3:6].tolist(),same_beams_wide_transient_aims=trans_w[3:6].tolist(),
                future_input_perturbation_checked=True)


def rescore():
    r = json.loads((HERE/"results.json").read_text())
    d = engine.load_data()
    max_err = max_train_err = max_bound = 0.
    n = 0
    with np.load(HERE/"heldout.npz") as saved:
        assert d.ids==saved["subjects"].tolist()
        for s, rec in enumerate(r["subjects"]):
            x,p,w = (a[s] for a in (d.obs,d.paddle,d.width))
            assert d.ids[s]==rec["subject"]
            for f, fold in enumerate(rec["folds"]):
                test = fold["test_blocks"]
                assert test==np.flatnonzero(FOLDS==f).tolist()
                assert all(fold[k]["train_log_likelihood"]>=fold["null"]["train_log_likelihood"]-1e-6 for k in ARMS)
                for k in MODELS:
                    conf = fold[k]
                    theta = [conf["params"][name] for name in engine.PARAM_NAMES]
                    loc = history(x,p,w,conf["sd"],conf["amplitude"],k if k in ARMS else "loss",k=="transient")[0]
                    lp = np.stack([reference.location_log_likelihood(a,b,c,theta) for a,b,c in zip(x,p,loc)])
                    assert np.isfinite(lp).all()
                    if k!="transient":
                        max_train_err = max(max_train_err, abs(float(lp[FOLDS!=f].sum())-conf["train_log_likelihood"]))
                    else:
                        assert all(conf[q]==fold["loss"][q] for q in ("sd","amplitude","params"))
                    max_err = max(max_err,float(abs(saved[k][s,test]-lp[test]).max()))
                    max_bound = max(max_bound,abs(float(lp[test].mean())+conf["heldout_nll"]))
                    n += lp[test].size
                    if k=="null":
                        for b in test:
                            expected = engine.ideal_locations(x[b],d.hit[s,b],engine.constant_noise(conf["sd"]))
                            np.testing.assert_array_equal(expected,loc[b])
            for k in MODELS:
                assert abs(rec["heldout_nll"][k]+saved[k][s].mean())<1e-10
    assert max_err<1e-6 and max_train_err<1e-4 and max_bound<1e-8,(max_err,max_train_err,max_bound)
    return dict(rescored_heldout_densities=n,max_trial_logp_error=max_err,max_fold_mean_error=max_bound,
                max_training_loglik_error=max_train_err, zero_hazard_identical_to_core_heldout_aims=45000)


if __name__=="__main__":
    build()
    checks = dict(mechanism=mechanism(), scores=rescore())
    (HERE/"checks.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n")
    print(json.dumps(checks,indent=2))
