from evaluate import HERE, engine, history, compress, build, np, json

def core(x, sd):
    return engine.ideal_locations(x,np.zeros(len(x),np.uint8),engine.constant_noise(sd))

def main():
    build()
    x=np.array([[10., 28., 55., 340., 7.]])
    p=np.zeros_like(x)
    w=np.full_like(x,60)
    z=compress(x,p,w,.5)
    synthetic_encoded = z[0].tolist()
    assert np.allclose(z,[[5.,14.,40.,350.,3.5]])
    assert np.array_equal(compress(x,p,w,1.),x)
    assert np.allclose(compress(x,p,w,0.),[[0.,0.,25.,0.,0.]])
    durable=history(x,z,17.,False)[0]
    transient=history(x,z,17.,True)[0]
    assert np.array_equal(durable,core(z[0],17.))
    for t in range(x.size):
        prefix=x[0,:t+1].copy()
        prefix[-1]=z[0,t]
        assert transient[t]==core(prefix,17.)[-1]
    assert transient[0]==durable[0] and abs(transient[1]-durable[1])>1.
    data=engine.load_data()
    results=json.loads((HERE/"results.json").read_text())
    pack=np.load(HERE/"heldout.npz")
    err=0.
    train_error=0.
    for i,row in enumerate(results["subjects"]):
        for f in row["folds"]:
            test=f["test_blocks"]
            x,p,w=(a[i,test] for a in (data.obs,data.paddle,data.width))
            for mode, rec in f["models"].items():
                z=compress(x,p,w,rec["alpha"])
                sd=rec["noise_sd"]
                pars=[rec["response_params"][k] for k in engine.PARAM_NAMES]
                aims=history(x,z,sd,mode.startswith("transient"))
                for j in range(len(test)):
                    if mode=="previous_only":
                        for t in range(x.shape[1]-1):
                            prefix=x[j,:t+1].copy()
                            prefix[max(0,t-1):]=z[j,max(0,t-1):t+1]
                            aims[j,t]=core(prefix,sd)[-1]
                    elif mode.startswith("transient"):
                        for t in (0,9,53,98):
                            prefix=x[j,:t+1].copy()
                            prefix[-1]=z[j,t]
                            assert core(prefix,sd)[-1]==aims[j,t]
                    else:
                        assert np.array_equal(aims[j],core(z[j],sd))
                    logp=engine.block_log_likelihood(x[j],p[j],aims[j],pars)
                    err=max(err,float(np.max(abs(logp-pack[mode][i,test[j]]))))
                if i==0 and mode in ("durable","transient","archived"):
                    train=np.flatnonzero(np.arange(15)%5!=f["fold"])
                    xx,pp,ww=(a[i,train] for a in (data.obs,data.paddle,data.width))
                    zz=compress(xx,pp,ww,rec["alpha"])
                    ideals=history(xx,zz,sd,mode=="transient")
                    ll=sum(engine.block_log_likelihood(b,c,h,pars).sum() for b,c,h in zip(xx,pp,ideals))
                    train_error=max(train_error,float(abs(ll-rec["train_log_likelihood"])))
    assert err<1e-9 and train_error<1e-6
    out=dict(synthetic_encoded=synthetic_encoded,synthetic_durable=durable.tolist(),synthetic_transient=transient.tolist(),
             trial_logp_max_error=err, training_loglik_max_error_first_subject=train_error,
             scalar_checks=44550*5,independent_transient_prefix_checks=30*5*2*3*4)
    (HERE/"checks.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(out)

if __name__=="__main__":
    main()
