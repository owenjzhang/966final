"""Test every one-step history against the core, chronology, amplitude and scores."""
from evaluate import HERE, WORK, ARMS, build, distort, history, engine, json, np


def main():
    build()
    obs = np.array([[359., 29., 10., 330., 19., 0., 7., 32.]])
    paddle = np.zeros_like(obs)
    width = np.full_like(obs, 60.)
    encoded = distort(obs, paddle, width, 6)
    assert np.allclose(encoded[0,1:4], [23.4, 10., 324.])
    assert np.array_equal(distort(obs,paddle,width,0), obs)
    def core(x):
        return engine.ideal_locations(x, np.zeros(x.size,np.uint8), engine.constant_noise(17))
    durable = history(obs,encoded,17,False)[0]
    transient = history(obs,encoded,17,True)[0]
    baseline = core(obs[0])
    assert np.allclose(durable, core(encoded[0]))
    manual = []
    for t in range(obs.size):
        x = obs[0,:t+1].copy()
        x[-1] = encoded[0,t]
        manual.append(core(x)[-1])
        assert durable[t] == history(obs[:,:t+1],encoded[:,:t+1],17,False)[0,-1]
    assert np.array_equal(manual, transient)
    assert transient[2] == baseline[2] and durable[2] != baseline[2]
    data = engine.load_data()
    result = json.loads((HERE/"results.json").read_text())
    pack = np.load(HERE/"heldout.npz")
    maxerr = 0.
    max_trial_error = 0.
    for i,row in enumerate(result["subjects"]):
        for f in row["folds"]:
            for mode in (*ARMS,"transient_common"):
                rec = f["models"][mode]
                test = f["test_blocks"]
                stored = pack[mode][i,test]
                x, y, w = (a[i,test] for a in (data.obs,data.paddle,data.width))
                z = distort(x,y,w,rec["amplitude"],mode == "smooth")
                aims = history(x,z,rec["noise_sd"],mode.startswith("transient"))
                params = [rec["response_params"][p] for p in engine.PARAM_NAMES]
                rebuilt = np.stack([engine.block_log_likelihood(xb,yb,ab,params)
                                    for xb,yb,ab in zip(x,y,aims)])
                max_trial_error = max(max_trial_error,float(abs(rebuilt-stored).max()))
                assert max_trial_error < 1e-9
                maxerr = max(maxerr,abs(rec["heldout_nll"] + stored.mean()))
                assert abs(rec["heldout_nll"] + stored.mean()) < 1e-12
        obs = data.obs[i,:1]
        encoded = distort(obs,data.paddle[i,:1],data.width[i,:1],6)
        unit = history(obs,encoded,17,True)[0]
        for t in (0,1,17,34,83,98):
            x = obs[0,:t+1].copy()
            x[-1] = encoded[0,t]
            assert unit[t] == core(x)[-1]
    # Reconstruct a complete fold's training fit and trial likelihood independently.
    rec = result["subjects"][0]["folds"][0]["models"]["encoding"]
    obs, paddle, width = (a[0] for a in (data.obs,data.paddle,data.width))
    encoded = distort(obs,paddle,width,rec["amplitude"])
    pars = [rec["response_params"][p] for p in engine.PARAM_NAMES]
    ll = np.array([engine.block_log_likelihood(x,y,engine.ideal_locations(
        z,np.zeros(z.size,np.uint8),engine.constant_noise(rec["noise_sd"])),pars)
        for x,y,z in zip(obs,paddle,encoded)])
    train = np.arange(15)%5!=0
    assert abs(ll[train].sum()-rec["train_log_likelihood"])<1e-5
    assert np.max(abs(ll[~train]-pack["encoding"][0,~train]))<1e-9
    out=dict(synthetic_encoded=encoded_example(),synthetic_after_new_evidence={
        "baseline_deg":baseline[2],"durable_deg":durable[2],"transient_deg":transient[2]},
        heldout_fold_mean_max_error=maxerr, heldout_trial_max_error=max_trial_error, independent_train_loglik_error=abs(ll[train].sum()-rec["train_log_likelihood"]),
        exact_prefixes_checked=8+180)
    (HERE/"checks.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(out)


def encoded_example():
    x=np.array([[29.,31.]])
    return distort(x,np.zeros_like(x),np.full_like(x,60),6).tolist()[0]


if __name__ == "__main__":
    main()
