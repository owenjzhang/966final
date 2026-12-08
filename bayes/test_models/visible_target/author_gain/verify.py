"""Direct likelihood, nested-model, causality and recovery checks."""
import sys
sys.dont_write_bytecode = True
import evaluate as e
import json
import numpy as np
from scipy.special import expit, logsumexp

def direct(rows,x):
    w=expit(x[4]) if x[4]>=-25 else 0.
    k=3283./(1.+np.exp(2*x[2:4]))
    a=rows[...,2]+np.log1p(-w)+e.vm(rows[...,0]-x[0]*rows[...,1],k[0])
    b=rows[...,2]+(np.log(w) if w else -np.inf)+e.vm(rows[...,0]-x[1]*rows[...,1],k[1])
    return logsumexp(np.stack([rows[...,3],a,b]),axis=0)

def synthetic():
    rng=np.random.default_rng(7844)
    n=1800
    target=rng.uniform(-105,105,n)
    chosen=rng.uniform(size=n)>.60
    # Generate two distinct gains with identical motor precision, plus stays.
    moving=rng.uniform(size=n)<.85
    k=3283/(1.+4.**2)
    y=np.where(moving,np.where(chosen,1.18,.28)*target+np.rad2deg(rng.vonmises(0,k,n)),
               np.rad2deg(rng.vonmises(0,3283.,n)))
    rows=np.stack([y,target,np.full(n,np.log(.85)),np.log(.15)+e.vm(y,3283.)],axis=-1)
    base=np.array([1.,1.,np.log(10.),np.log(10.),-30.])
    fits=e.fit_models(rows,base)
    comp=e.parameters(fits[e.ARMS[-1]])
    np.testing.assert_allclose([r["gain"] for r in comp],[.28,1.18],atol=.05,rtol=0.)
    np.testing.assert_allclose([r["move_share"] for r in comp],[.60,.40],atol=.06,rtol=0.)
    held=rows[::7]
    x=np.array([.3,1.1,1.4,2.15,.3])
    eps=2e-6
    finite=np.array([(direct(held,x+d).sum()-direct(held,x-d).sum())/(2*eps) for d in eps*np.eye(5)])
    gerr=np.max(abs(finite-e.score(held,x)[1]))
    assert gerr<1e-6
    grid=np.arange(-180.,180.,.025)
    gridrows=np.stack([grid,np.full(len(grid),88.),np.full(len(grid),np.log(.85)),
                       np.log(.15)+e.vm(grid,3283.)],axis=-1)
    integral=float(np.exp(direct(gridrows,x)).sum()*.025)
    assert abs(integral-1.)<1e-10
    # The target and gate after observation t use current paddle and beam history.
    data,archive=e.inputs()
    obs,paddle=data.obs[0,:1].copy(),data.paddle[0,:1].copy()
    f=archive[0]["folds"][0]
    def geometry(o,p):
        hit=np.abs(e.engine.circ_diff(o,p))<data.width[0,:1]/2
        loc=np.stack([e.engine.ideal_locations(z,h,e.engine.constant_noise(f["noise_sd"])) for z,h in zip(o,hit)])
        return e.features(o,p,loc,f["params"])
    m=12
    altered=obs.copy()
    altered[:,m+1:]=(altered[:,m+1:]+123.)%360.
    shifted=paddle.copy()
    shifted[:,m+1:]=(shifted[:,m+1:]+57.)%360.
    original=geometry(obs,paddle)
    changed=geometry(altered,shifted)
    np.testing.assert_array_equal(changed[:,:m+1,1:3],original[:,:m+1,1:3])
    return {"generating_gains":[.28,1.18],"generating_shares":[.6,.4],"recovered_components":comp,
            "max_abs_gradient_error":float(gerr),"integrated_density":integral}

def main():
    rec=json.loads((e.HERE/"results.json").read_text())
    data,baseline=e.inputs()
    max_train=max_held=max_fold=max_deficit=0.
    count=0
    with np.load(e.HERE/"heldout.npz") as archive:
        np.testing.assert_array_equal(archive["subjects"],data.ids)
        for s,r in enumerate(rec["subjects"]):
            aims={}
            for f,fold in enumerate(r["folds"]):
                old=baseline[s]["folds"][f]
                sd=old["noise_sd"]
                if sd not in aims:
                    aims[sd]=np.stack([e.engine.ideal_locations(o,h,e.engine.constant_noise(sd))
                                      for o,h in zip(data.obs[s],data.hit[s])])
                rows=e.features(data.obs[s],data.paddle[s],aims[sd],old["params"])
                test=np.arange(15)%5==f
                for arm,fit in fold["models"].items():
                    ll=direct(rows,np.array(fit["theta"]))
                    max_train=max(max_train,abs(ll[~test].sum()-fit["train_ll"]))
                    max_held=max(max_held,np.max(abs(ll[test]-archive[arm][s,test])))
                    max_fold=max(max_fold,abs(-ll[test].mean()-fit["heldout_loss"]))
                    count+=ll[test].size
                pairs=[("single","authors"),("unit_two_widths","authors"),
                       ("one_gain_two_widths","single"),("one_gain_two_widths","unit_two_widths"),
                       ("two_gains_shared_width","single"),("two_gains_two_widths","one_gain_two_widths"),
                       ("two_gains_two_widths","two_gains_shared_width")]
                for child,parent in pairs:
                    max_deficit=max(max_deficit,fold["models"][parent]["train_ll"]-fold["models"][child]["train_ll"])
    assert max(max_train,max_held,max_fold,max_deficit)<1e-7
    out={"log_scores_checked":count,"max_abs_training_sum_error":float(max_train),
         "max_abs_trial_score_error":float(max_held),"max_abs_fold_loss_error":float(max_fold),
         "worst_nested_train_ll_deficit":float(max_deficit),
         "max_author_core_error":max(r["max_author_abs_error"] for r in rec["subjects"]),"synthetic":synthetic()}
    e.save_json(e.HERE/"checks.json",out)
    print(json.dumps(out,indent=1))
if __name__=="__main__":
    main()
