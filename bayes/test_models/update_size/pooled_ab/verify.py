"""Reconstruct sample splits, exact circular forecasts, and bootstrap summaries."""
from evaluate import HERE, Objective, UNIT, c, np, json, paired, write
from itertools import product

def main():
    cv=json.loads((HERE/"cv.json").read_text())
    desc=json.loads((HERE/"descriptive.json").read_text())
    uncertainty=json.loads((HERE/"uncertainty.json").read_text())
    data,archive=c.inputs()
    a=np.load(HERE/"heldout.npz")
    assert a["subjects"].tolist()==data.ids
    assert a["ab"].shape==(30,15,99)
    maxerr=0
    training_error=0
    for f,record in enumerate(cv["folds"]):
        obj=Objective(f)
        tr,te=c.fold_masks(f)
        assert not (tr&te).any() and tr.sum()==12 and te.sum()==3
        for arm,logw,ll in [("ab",np.log2([record["A"],record["B"]]),record["log_likelihood"]),
                             ("shared",np.log2([record["C"]]*2),record["common_ll"]),
                             ("unity",UNIT,record["unity_ll"])]:
            training_error=max(training_error,abs(obj.evaluate(logw).sum()-ll))
            for s in range(30):
                old=archive[s]["folds"][f]
                for b in np.where(te)[0]:
                    o,p,w=(arr[s,b] for arr in (data.obs,data.paddle,data.width))
                    # Recreate the previous-trial cue directly, using raw geometry.
                    d=c.circ(p[1:],p[:-1]); u=c.circ(o[1:],p[:-1])
                    same=(d*u>0)&(abs(d)>1e-9)&(abs(u)>1e-9)
                    eligible=same&(abs(d)<180-1e-9)&(abs(u)<180-1e-9)&(abs(abs(d)-abs(u))>1e-9)
                    eligible&=abs(c.circ(o[1:],p[1:]))>=w[1:]*.5
                    history=np.zeros(100,np.uint8)
                    history[2:]=np.where(eligible[:-1],np.where(abs(d[:-1])>abs(u[:-1]),1,2),0)
                    point=c.engine.constant_noise(old["noise_sd"],mults=[1,2.**logw[0],2.**logw[1]])
                    aim=c.engine.ideal_locations(o,history,point)
                    params=[old["params"][name] for name in c.engine.PARAM_NAMES]
                    independent=c.engine.block_log_likelihood(o,p,aim,params)
                    maxerr=max(maxerr,np.max(abs(independent-a[arm][s,b])))
        assert record["log_likelihood"]>=record["common_ll"]>=record["unity_ll"]
    assert training_error<1e-7 and maxerr<1e-8
    coarse_gap=[]
    prior=HERE.parent/"pooled/fine/profiles.npz"
    if prior.exists():
        profile=np.load(prior)
        grid=profile["grid"]
        unclassified_neutral=grid[:,0]==0
        best=profile["train"][:,:,:,0].sum(axis=0)[:,unclassified_neutral].max(axis=1)
        coarse_gap=[r["log_likelihood"]-v for r,v in zip(cv["folds"],best)]
        assert min(coarse_gap)>-1e-6
    objective=Objective(None)
    assert abs(objective.evaluate(desc["log2"]).sum()-desc["log_likelihood"])<1e-7
    boot=np.load(HERE/"bootstrap.npz")
    x=boot["log2_estimates"]
    assert boot["counts"].shape==(2000,30) and (boot["counts"].sum(axis=1)==30).all()
    ci=np.percentile(2.**np.column_stack([x,x[:,0]-x[:,1]]),[2.5,50,97.5],axis=0).T
    np.testing.assert_allclose(ci,uncertainty["percentiles_2_5_50_97_5"],rtol=1e-14)
    survey_improvement=boot["participant_loglik_relative"].sum(axis=2).max()
    assert survey_improvement<1e-7
    results=dict(independent_core_max_error=maxerr,training_ll_max_replay_error=training_error,
                 cv_exact_ll_gain_over_best_quarter_octave=coarse_gap,
                 max_survey_ll_above_descriptive_optimum=survey_improvement,
                 bootstrap_quantiles="verified",summary=paired(a["ab"]-a["shared"]))
    write("checks.json",results)
    print(results)

if __name__=="__main__":
    main()
