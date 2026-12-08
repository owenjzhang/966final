"""Reconstruct every saved test density independently from the recorded parameters."""
from evaluate import (DIAGNOSTICS, FOLDS, HERE, MODELS, engine, ideals, json,
                      np, payout, save_json, trace_fields)
from scipy.optimize import brentq
from scipy.special import erf, i0e, i1e

def angular_delta(a,b):
    return np.rad2deg(np.angle(np.exp(1j*np.deg2rad(a-b))))

def independent_field(aim,obs,paddle,width,kind):
    out=np.zeros_like(aim)
    normalization=np.zeros(aim.shape[1])
    offsets=[-30.,30.] if kind=="counterfactual_fixed" else [0.]
    for age in range(aim.shape[1]):
        decay=.5**(age/2)
        length=aim.shape[1]-age
        normalization[age:]+=decay
        for offset in offsets:
            center=paddle[:,:length]+offset
            hit=np.abs(angular_delta(obs[:,:length],center)) < width[:,:length]/2
            rewards=np.where(hit,np.where(width[:,:length]<90.,1.,.5),-1.)
            if kind=="blind":
                rewards=np.ones_like(rewards)
            if kind=="binary_fixed":
                rewards=np.sign(rewards)
            d=angular_delta(center,aim[:,age:])
            # The implementation takes -180 on the exact antipode, including +180.
            d=np.where(np.isclose(np.abs(d),180,rtol=0,atol=1e-12),-180,d)
            out[:,age:]+=decay*rewards*d*np.exp(-d*d/1800)/len(offsets)
    return out/normalization

def independent_scores(obs,paddle,aim,p):
    def vm(z,k):
        return k*(np.cos(np.deg2rad(z))-1)-np.log(360*i0e(k))
    anchored=paddle[:,:-1]
    miss=np.abs(angular_delta(obs[:,:-1],anchored))
    s=p["sigma_resp"]*np.sqrt(2)
    move=(1-p["p_stay_lapse"])*erf(miss/s)/erf(180/s)
    sd=np.deg2rad(p["move_sd_deg"])
    kappa=brentq(lambda k:i1e(k)/i0e(k)-np.exp(-.5*sd*sd),.001,30000)
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log1p(-move)+vm(paddle[:,1:]-anchored,3283.),
                            np.log(move)+vm(paddle[:,1:]-aim[:,:-1],kappa))

def synthetic():
    # Same beam, chosen center, and Bayesian location. Varying width changes success.
    obs=np.array([[40.]])
    pad=np.array([[0.]])
    aim=np.array([[10.]])
    narrow,wide=np.array([[60.]]),np.array([[120.]])
    a=trace_fields(aim,obs,pad,narrow)
    b=trace_fields(aim,obs,pad,wide)
    assert a["signed"][0,0]>0>b["signed"][0,0]
    assert a["blind"][0,0]==b["blind"][0,0]
    assert abs(a["signed"][0,0]+2*b["signed"][0,0])<1e-12
    assert payout(np.array([[2.,2.,179.]]),np.zeros((1,3)),np.array([[np.nextafter(60.,0),np.nextafter(120.,0),60.]])).tolist()==[[1.,.5,-1.]]
    rng=np.random.default_rng(4204)
    o=rng.uniform(0.,360.,(2,40))
    p=rng.uniform(-180.,180.,(2,40))
    w=rng.choice([60.,120.],(2,40))
    i=ideals(o,17.)
    z=trace_fields(i,o,p,w,True)
    p2,o2,w2=p.copy(),o.copy(),w.copy()
    p2[0,21:]+=24; o2[0,21:]+=56; w2[0,21:]=180.-w2[0,21:]
    i2=ideals(o2,17.)
    changed=trace_fields(i2,o2,p2,w2,True)
    reset=trace_fields(ideals(o[1:],17.),o[1:],p[1:],w[1:],True)
    # Rotate the field and its input ideal together so the ideal grid does not round differently.
    rot=trace_fields(i+42.,o+42.,p+42.,w,True)
    checks={}
    for name in z:
        err=lambda x:float(np.max(np.abs(x)))
        checks[name]=dict(future=err(changed[name][0,:21]-z[name][0,:21]),
                          other_block=err(changed[name][1]-z[name][1]),
                          reset=err(reset[name]-z[name][1:]),rotation=err(rot[name]-z[name]))
        assert max(checks[name].values())<1e-10
    return dict(signed_miss_shift=float(a["signed"][0,0]),signed_wide_catch_shift=float(b["signed"][0,0]),
                blind_shift=float(a["blind"][0,0]),invariance_max_deg=checks)

def main():
    syn=synthetic()
    data=engine.load_data()
    report=json.loads((HERE/"results.json").read_text())
    archive=json.loads((HERE.parents[2]/"models"/"constant_noise"/"results.json").read_text())
    with np.load(HERE/"heldout.npz") as f:
        stored={k:f[k] for k in (*MODELS,*DIAGNOSTICS)}
    max_error={k:0. for k in stored}
    max_fold=max_archive=0.
    for s,sub in enumerate(report["subjects"]):
        assert sub["subject"]==data.ids[s]
        for (train,test),row,arch in zip(FOLDS,sub["folds"],archive["subjects"][s]["folds"]):
            obs,pad,width=data.obs[s,test],data.paddle[s,test],data.width[s,test]
            for arm in stored:
                param=row[arm if arm in MODELS else "signed"]
                a=np.stack([engine.ideal_locations(block,np.zeros(len(block),np.uint8),
                             engine.constant_noise(param["noise_sd"])) for block in obs])
                gain=param.get("gain",0.)
                if gain:
                    a+=gain*independent_field(a,obs,pad,width,arm)
                lp=independent_scores(obs,pad,a,param["params"])
                max_error[arm]=max(max_error[arm],float(np.max(np.abs(lp-stored[arm][s,test]))))
                max_fold=max(max_fold,abs(-lp.mean()-row[arm]["heldout_log_loss"]))
                if arm=="null":
                    max_archive=max(max_archive,abs(-lp.mean()-arch["heldout_log_loss"]))
    assert max(max_error.values())<5e-8, max_error
    assert max_archive<1e-9
    assert abs(-stored["null"].mean()-3.48538373699)<1e-10
    assert stored["null"].shape==(30,15,99)
    out=dict(synthetic=syn,trial_log_density_max_abs_difference=max_error,
             fold_loss_max_abs_difference=float(max_fold),archived_fold_max_abs_difference=float(max_archive),
             responses=int(stored["null"].size))
    save_json(HERE/"checks.json",out)
    print(json.dumps(out,indent=1))
if __name__=="__main__":
    main()
