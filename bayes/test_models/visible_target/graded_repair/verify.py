"""Independent full likelihood replay with SciPy and model-specific checks."""
import json
from evaluate import ARMS, HERE, PARENT, Response, parent, projections, quantities, save
import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import vonmises

def wrap(x):
    return (x+180) % 360-180

def components(r, half, half_train, theta, coef, arm):
    route, form = ARMS[arm]
    # Independent formulation starts with unsigned distances and restores direction at the end.
    error = r[...,9]
    initial = np.einsum("...i,i->...",r[...,6:9],theta[5:8])
    first = {"ordinary":initial, "ideal":r[...,11], "beam":error}[route]
    if form == "actual" or form == "fixed":
        width = half if form == "actual" else half_train
        extra = error-np.clip(error,-width,width)
    elif form == "curve":
        extra = np.sign(error)*error**2/90
    elif form == "width_gain":
        extra=(half-half_train)*error/30
    else:
        extra=np.zeros_like(error)
    changed=coef[0]*first+coef[1]*extra
    intended=changed if route == "ordinary" else initial
    alternate=theta[15]*error if route == "ordinary" else changed
    mu=np.sign(intended)*np.sqrt(intended**2+np.exp(2*theta[8]))
    width=np.exp(theta[9])*(1+abs(mu)/15)**theta[12]
    pm=expit(np.clip(np.einsum("...i,i->...",r[...,1:6],theta[:5]),-parent.rule.LOGIT_CLIP,parent.rule.LOGIT_CLIP))
    wide=expit(theta[11])
    copy=expit(theta[13]) if theta[13]>-25 else 0.
    return [(1-pm,np.zeros_like(mu),3283.),(pm*(1-copy)*(1-wide),mu,3283/(1+width**2)),
            (pm*(1-copy)*wide,mu,3283/(1+(width*np.exp(theta[10]))**2)),
            (pm*copy,alternate,3283/(1+np.exp(2*theta[14])))]

def logdensity(comp,y):
    with np.errstate(divide="ignore"):
        return logsumexp([np.log(q)+vonmises.logpdf(np.deg2rad(y-center),k)+np.log(np.pi/180)
                          for q,center,k in comp],axis=0)

def main():
    data,trials,*_=parent.inputs()
    raw=json.loads((PARENT/"results.json").read_text())
    res=json.loads((HERE/"results.json").read_text())
    with np.load(HERE/"heldout.npz") as out:
        assert list(out["subjects"])==data.ids
        scores={k:out[k] for k in ARMS}
    trial_err=train_err=param_err=norm_err=weight_err=feature_err=min_improvement=0.
    active={arm:[] for arm in ("beam_actual","ordinary_actual","ideal_actual")}
    for s,(subject,source) in enumerate(zip(res["subjects"],raw["subjects"])):
        cache={}
        assert subject["subject"]==source["subject"]==data.ids[s]
        half=data.width[s,:,:-1]/2
        assert np.all(np.isclose(half,30.,atol=1e-12,rtol=0) | np.isclose(half,60.,atol=1e-12,rtol=0))
        assert np.array_equal(data.hit[s,:,:-1],abs(wrap(data.obs[s,:,:-1]-data.paddle[s,:,:-1]))<half)
        cover=np.zeros(15,int)
        for f,(fold,pf) in enumerate(zip(subject["folds"],source["folds"])):
            test=np.zeros(15,bool)
            test[fold["test_blocks"]]=True
            cover+=test
            assert test.sum()==3 and np.array_equal(test,parent.BLOCK==f)
            if pf["noise_sd"] not in cache:
                cache[pf["noise_sd"]]=parent.features(s,pf["noise_sd"])
            r,_,loc=cache[pf["noise_sd"]]
            y=wrap(np.diff(data.paddle[s],axis=1))
            true_x=wrap(data.obs[s,:,:-1]-data.paddle[s,:,:-1])
            true_d=wrap(loc[:,:-1]-data.paddle[s,:,:-1])
            feature_err=max(feature_err,np.max(abs(y-r[...,0])),np.max(abs(true_x-r[...,9])),np.max(abs(true_d-r[...,11])))
            theta=np.array(pf["models"]["scaled_beam"]["theta"])
            mean_half=half[~test].mean()
            assert mean_half == fold["training_mean_halfwidth"]
            for arm,fit in fold["models"].items():
                params=fit["coefficients"]
                route,form=ARMS[arm]
                comp=components(r,half,mean_half,theta,params,arm)
                ll=logdensity(comp,y)
                trial_err=max(trial_err,np.max(abs(ll[test]-scores[arm][s,test])))
                train_err=max(train_err,abs(-ll[~test].mean()-fit["train_nll"]))
                weight_err=max(weight_err,np.max(abs(sum(q for q,_,_ in comp)-1)))
                assert abs(-ll[test].mean()-fit["test_nll"])<2e-10
                if form!="plain":
                    min_improvement=min(min_improvement,fold["models"][route]["train_nll"]-fit["train_nll"])
                if arm in active and (arm=="ordinary_actual" or theta[13]>np.log(.01/.99)):
                    active[arm].append(params)
                if f==0 and s==0:
                    grid=np.arange(-180.,180.,.1)
                    for h in (4,30,54):
                        one=[[np.broadcast_to(v,y.shape)[0,h] for v in part] for part in comp]
                        norm_err=max(norm_err,abs(.1*np.exp(logdensity(one,grid)).sum()-1))
                    k=np.array([.73,.19])
                    model=Response(quantities(r[0],theta),projections(r[0],half[0],mean_half,theta,arm),theta,route=="ordinary")
                    _,analytic=model.score(k)
                    for j,delta in enumerate(np.eye(2)*1e-6):
                        numeric=(model.score(k+delta)[0]-model.score(k-delta)[0])/2e-6
                        param_err=max(param_err,abs(numeric-analytic[j]))
        assert np.all(cover==1)
    obs=data.obs[0,0].copy()
    hit=data.hit[0,0].copy()
    observer=parent.engine.constant_noise(raw["subjects"][0]["folds"][0]["noise_sd"])
    prev=parent.engine.ideal_locations(obs,hit,observer)
    obs[30:]=(obs[30:]+77)%360
    hit[30:]=1-hit[30:]
    changed=parent.engine.ideal_locations(obs,hit,observer)
    causal=float(np.max(np.abs(wrap(prev[:30]-changed[:30]))))
    g,b=.65,.35
    x=wrap(np.array([39,49,69])-359.)
    center30=g*x+b*(x-np.clip(x,-30,30))
    center60=g*x+b*(x-np.clip(x,-60,60))
    assert np.allclose(center30,[29.5,39.5,59.5]) and np.allclose(center60,[26.,32.5,49.])
    assert param_err<1e-6 and train_err<2e-10 and trial_err<2e-9 and norm_err<1e-10
    assert feature_err<1e-10 and weight_err<1e-12 and min_improvement>=-1e-12 and causal==0.
    check=dict(max_trial_logdensity_error=trial_err,max_fold_train_nll_error=train_err,max_gradient_error=param_err,
               max_density_integral_error=norm_err,max_weight_sum_error=weight_err,max_feature_alignment_error=feature_err,
               future_perturbation_error=causal,minimum_training_gain_over_nested=min_improvement,
               synthetic=dict(beam_delta=x.tolist(),halfwidth30_target=center30.tolist(),halfwidth60_target=center60.tolist()),
               coefficients={})
    for arm,rows in active.items():
        pars=np.asarray(rows)
        check["coefficients"][arm]=dict(n_folds=len(pars),positive_b=int((pars[:,1]>1e-10).sum()),
                                        gain_quartiles=np.quantile(pars[:,0],[.25,.5,.75]).tolist(),
                                        repair_quartiles=np.quantile(pars[:,1],[.25,.5,.75]).tolist())
    save(HERE/"checks.json",check)
    print(json.dumps(check,indent=1))

if __name__=="__main__":
    main()
