"""Independent response reconstruction and timing checks for the strategy-credit comparison."""
import sys
sys.dont_write_bytecode = True
import evaluate as e
import json
import numpy as np
from scipy.integrate import quad
from scipy.special import expit, logsumexp

def direct(rows, theta, design, coef):
    centered = theta.copy()
    centered[13] = 0.
    comp = e.parent().distribution(rows, centered, 1)
    pi = expit(theta[13]+design[...,:len(coef)] @ coef) if theta[13]>-25 else np.zeros(rows.shape[:-1])
    weight = np.stack([comp[0][0], 2*(1-pi)*comp[1][0], 2*(1-pi)*comp[2][0], 2*pi*comp[3][0]])
    error = np.max(abs(weight.sum(axis=0)-1))
    with np.errstate(divide="ignore"):
        ll = logsumexp([np.log(w)+e.parent().vm_log(rows[...,0],mu,k)
                        for w, (_,mu,k) in zip(weight,comp)], axis=0)
    return ll, error

def numerical_ball():
    # Check circular integration where the paddle crosses the density's antipode.
    max_error = 0.
    for sd in (2.,18.,60.):
        normalizer = np.sqrt(2*np.pi)*sd*e.erf(180/(np.sqrt(2)*sd))
        for center,half in [(0.,30.),(24.,60.),(-163.,60.),(172.,30.)]:
            pdf = lambda loc: np.exp(-.5*(e.engine.circ_diff(loc,0.)/sd)**2)/normalizer
            numerical = quad(pdf, center-half,center+half,
                             points=[x for x in [-180.,180.] if center-half<x<center+half], epsabs=1e-12)[0]
            max_error = max(max_error, abs(numerical-e.caught_probability(center,half,sd)))
    assert max_error < 1e-10
    return max_error

def timing():
    # Set up a distinct 0-degree analog and 65-degree copy response after each beam.
    x = np.zeros(16)
    x[0] = 5.
    x[9] = np.log(2.)
    x[14] = np.log(2.)
    rows = np.zeros((2,5,14))
    rows[...,1] = 1.
    rows[...,9] = 65.
    rows[0,:,0] = 65.
    # Analog aim near 10 degrees avoids ambiguity with staying.
    rows[...,6] = 10.
    x[5] = 1.
    rows[1,:,0] = np.hypot(10.,1.)
    payoff = np.zeros((2,5))
    data = e.gate_rows(rows,x,payoff)[0]
    c = data[:,1,4]
    assert c[0]>.999 and c[1]<-.999
    assert np.all(data[:,0,4]==0)
    # Flip payoff assigned to the observed endpoint at t, holding both actions fixed.
    win, loss = payoff.copy(), payoff.copy()
    win[:,2], loss[:,2] = .5, -.5
    coef = np.array([0.,0.,0.,1.])
    rw = e.gate_rows(rows,x,win)[0]
    rl = e.gate_rows(rows,x,loss)[0]
    change = expit(rw[...,3:] @ coef) - expit(rl[...,3:] @ coef)
    assert change[0,2]>0 and change[1,2]<0 and np.all(change[:,[0,1,3,4]]==0)
    alt = rows.copy()
    alt[0,2,0] = rows[1,2,0]
    revised = e.gate_rows(alt,x,payoff)[0][...,4]
    assert np.all(revised[:,:3]==data[:,:3,4]) and revised[0,3]<-.999
    # A beam changed at t leaves all expected catch rates through t identical.
    obs = np.array([[40.,75.,90.,260.,70.]])
    pad = np.array([[12.,25.,30.,55.,55.]])
    width = np.full_like(obs,60.)
    original = e.expectation(obs,pad,width,16.)
    obs[0,2] = 220.
    new = e.expectation(obs,pad,width,16.)
    np.testing.assert_array_equal(new[:,:3],original[:,:3])
    assert abs(new[0,3]-original[0,3])>.1
    np.testing.assert_allclose(original[0,0],1/6,atol=1e-12)
    # Integrate the joint response density and check the native derivative.
    y = np.arange(-180,180,.02)
    plot = np.repeat(rows[:1,:1],len(y),axis=1)
    plot[0,:,0] = y
    d = np.broadcast_to([1.,.85,.52,.85*.52],(1,len(y),4))
    l,_ = direct(plot,x,d,np.array([.25,.8,-.3,.9]))
    integral = np.exp(l).sum()*.02
    assert abs(integral-1.)<1e-10
    v = np.array([.3,.5,-.3,.8])
    _,grad,_ = e.gate_score(rw,v,0.)
    eps = 1.e-5
    fd = np.array([(e.gate_score(rw,v+z,0.)[0]-e.gate_score(rw,v-z,0.)[0])/(2*eps)
                   for z in np.eye(4)*eps])
    assert np.max(abs(grad-fd))<1e-8
    return {"posterior_credit_copy_and_analog":c.tolist(),
            "change_in_next_copy_probability_after_win_copy_and_analog":change[:,2].tolist(),
            "integrated_response_density":integral,"max_derivative_error":float(np.max(abs(grad-fd))),
            "max_wrapped_catch_quadrature_error":numerical_ball()}

def main():
    synthetic = timing()
    parents = json.loads((e.PARENT/"results.json").read_text())["subjects"]
    summary = json.loads((e.HERE/"results.json").read_text())
    data = e.parent().inputs()[0]
    max_train=max_test=max_sum=max_weight=max_prior=max_sign=0.
    n=0
    from core.reference import predictive_beliefs
    with np.load(e.HERE/"heldout.npz") as saved:
        for s, rec in enumerate(summary["subjects"]):
            obs,paddle,width = [v[s,:,:-1] for v in (data.obs,data.paddle,data.width)]
            cache={}
            for f,fold in enumerate(rec["folds"]):
                sd=fold["noise_sd"]
                if sd not in cache:
                    expected=e.expectation(obs,paddle,width,sd)
                    cache[sd]=e.parent().features(s,sd)[0],data.hit[s,:,:-1].astype(float)-expected
                    if s==0:
                        # Independent source prior from the reference implementation on an entire block.
                        source=predictive_beliefs(obs[0],np.zeros(99,int),[1.],[sd],[15.])[:,:,0,0]
                        shifted=np.vstack([np.full((1,360),1/360),source[:-1]])
                        arc=e.caught_probability(e.engine.circ_diff(paddle[0,:,None],e.MEANS),width[0,:,None]/2,sd)
                        max_prior=max(max_prior,np.max(abs((shifted*arc).sum(axis=1)-expected[0])))
                rows,rpe=cache[sd]
                theta=np.array(parents[s]["folds"][f]["models"]["beam"]["theta"])
                # Directly reconstruct the posterior on four components at the original gate.
                comp=e.parent().distribution(rows,theta,1)
                with np.errstate(divide="ignore"):
                    logj=np.array([np.log(w)+e.parent().vm_log(rows[...,0],mu,k) for w,mu,k in comp])
                responsibilities=np.exp(logj-logsumexp(logj,axis=0))
                prev=np.zeros_like(rpe)
                prev[:,1:] = (responsibilities[3]-responsibilities[2]-responsibilities[1])[:,:-1]
                design=np.stack([np.ones_like(prev),prev,rpe,prev*rpe],axis=-1)
                max_sign=max(max_sign,np.max(abs(prev-e.gate_rows(rows,theta,rpe)[0][...,4])))
                test=e.parent().BLOCK==f
                for arm in e.ARMS:
                    fit=fold[arm]
                    coef=np.array([fit["coefficients"][k] for k in list(e.SLOPES)[:len(fit["coefficients"])]])
                    ll,err=direct(rows,theta,design,coef)
                    max_weight=max(max_weight,err)
                    max_train=max(max_train,abs(ll[~test].sum()-fit["train_log_likelihood"]))
                    max_test=max(max_test,np.max(abs(saved[arm][s,test]-ll[test])))
                    max_sum=max(max_sum,abs(fit["heldout_loss"]+ll[test].mean()))
                    n+=ll[test].size
    assert max(max_train,max_test,max_sum,max_weight,max_prior,max_sign)<1e-7
    out={"synthetic":synthetic,"heldout_scores_checked":n,"max_train_sum_error":max_train,
         "max_heldout_score_error":max_test,"max_fold_loss_error":max_sum,"max_weight_sum_error":max_weight,
         "max_predictive_expectation_reference_error":max_prior,"max_prior_strategy_credit_error":max_sign,
         "max_fixed_gate_parent_heldout_error":max(r["max_parent_abs_error"] for r in summary["subjects"])}
    e.save_json(e.HERE/"checks.json",out)
    print(json.dumps(out,indent=1))

if __name__=="__main__":
    main()
