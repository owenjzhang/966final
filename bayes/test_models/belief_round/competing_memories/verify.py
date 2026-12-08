"""Forward-sum oracle, independent emission replay, and intervention timing tests."""
import evaluate as e
import numpy as np
import json
from itertools import product
from scipy.special import logsumexp,expit
from scipy.stats import vonmises
def main():
    rng=np.random.default_rng(271)
    T=7
    aa=rng.normal(-3,1,(2,T));bb=rng.normal(-3,1,(2,T))
    pi,rho=.3,.75
    out,pre=e.forward(aa,bb,pi,rho)
    err=0.
    for b in range(2):
        masses=np.array([1-pi,pi]);forward=np.array([[rho+(1-rho)*(1-pi),(1-rho)*pi],[(1-rho)*(1-pi),rho+(1-rho)*pi]])
        for j in range(T):
            p=[0.,0.];new=0.
            for path in product((0,1),repeat=j+1):
                w=masses[path[0]]
                for i in range(j):
                    w*=np.exp((aa if path[i]==0 else bb)[b,i])*forward[path[i],path[i+1]]
                p[path[-1]]+=w
                new+=w*np.exp((aa if path[-1]==0 else bb)[b,j])
            err=max(err,abs(pre[b,j]-p[1]/sum(p)),abs(out[b,j]-np.log(new/sum(p))))
    assert err<1e-11
    obs=np.array([[350.,350.,14.,14.,14.,14.,14.],[40.,40.,8.,8.,8.,8.,8.]])
    active=np.ones_like(obs);active[:,2]=0.
    durable,temp=e.shifts(obs,active,30.,1.)
    assert np.allclose(durable[:,2],temp[:,2])
    assert np.all(temp[:,3:]==0.) and np.min(abs(durable[:,3]))>1.
    for mode in (0.,.25,1.):
        d,i=e.shifts(obs,active,30.,mode)
        mr=e.shifts((-obs)%360,active,30.,mode)
        np.testing.assert_allclose(d,-mr[0],atol=1e-12)
        np.testing.assert_allclose(i,-mr[1],atol=1e-12)
        assert np.allclose(d[:,:4],e.shifts(obs[:,:4],active[:,:4],30.,mode)[0])
    l=e.motor_centers(np.array([[0.,20.,60.,10.]]),np.zeros((1,4)),np.array([[0.,1.,1.,0.]]),1.)
    np.testing.assert_array_equal(l,[[0.,0.,0.,10.]])
    r=json.loads((e.HERE/"results.json").read_text());z=np.load(e.HERE/"heldout.npz")
    raw=e.engine.load_data(); trials=e.rule.Trials(raw)
    assert list(z["subjects"])==raw.ids
    gate=e.tol.gate(trials)[0];states=trials.recent_fraction(e.tol.MEMORY)-e.rule.NEUTRAL_FRACTION
    source=json.loads((e.VT/"followup_results.json").read_text())["subjects"]
    hmm=json.loads((e.ANCHOR/"fits.json").read_text())
    # Check a trained nonzero selective influence using SciPy's normalized distribution.
    candidates=[(f["choices"]["durable"]["strength"],s,k) for s,p in enumerate(r["folds"]) for k,f in enumerate(p["folds"]) if .05<f["pi"]<.95]
    strength,s,k=max(candidates)
    f=r["folds"][s]["folds"][k]
    x=np.array(source[s]["folds"][k]["theta"]);h=hmm[5*s+k]["models"]["paddle"]
    b=k;pad=raw.paddle[s,b,:-1];y=trials.move[s,b];o=raw.obs[s,b]
    q=z["q"][s,b:b+1]
    tar=[]
    for sd,occupancy in ((f["ordinary_sd"],1-q),(f["correction_sd"],q)):
        aim=e.engine.ideal_locations(o,raw.hit[s,b],e.engine.constant_noise(sd))[:-1]
        sh=e.shifts(o[None,:-1],occupancy,sd,strength)[0][0]
        tar.append(e.D(aim+sh,pad))
    inside=np.clip(tar[0],-trials.half[s,b],trials.half[s,b]);planned=(x[5]+x[7]*states[s,b])*inside+x[6]*(tar[0]-inside)
    mu=np.sign(planned)*np.hypot(planned,np.exp(x[8]))
    var=np.exp(2*(x[9]+x[12]*np.log1p(abs(mu)/15)))
    def vm(y,mu,k):
        return vonmises.logpdf(np.deg2rad(y-mu),k)+np.log(np.pi/180)
    wide=expit(x[11]);ordinary=np.logaddexp(np.log1p(-wide)+vm(y,mu,3283/(1+var)),np.log(wide)+vm(y,mu,3283/(1+var*np.exp(2*x[10]))))
    extra=vm(y,h["gain"]*tar[1],3283/(1+np.exp(2*x[14])))
    eta=np.einsum("ij,j->i",gate[s,b],x[:5]);pi=h["pi"];rho=h["rho"];d=h["delta"]
    move0=expit(np.clip(eta-pi*d,-e.rule.LOGIT_CLIP,e.rule.LOGIT_CLIP));move1=expit(np.clip(eta+(1-pi)*d,-e.rule.LOGIT_CLIP,e.rule.LOGIT_CLIP))
    st=vm(y,0.,3283);a=np.logaddexp(np.log1p(-move0)+st,np.log(move0)+ordinary);b1=np.logaddexp(np.log1p(-move1)+st,np.log(move1)+extra)
    weight=pi;ll=[]
    for j in range(99):
        logsum=np.logaddexp(np.log1p(-weight)+a[j],np.log(weight)+b1[j])
        ll.append(logsum)
        weight=(1-rho)*pi+rho*np.exp(np.log(weight)+b1[j]-logsum)
    oracle=float(np.max(abs(np.array(ll)-z["durable"][s,k])))
    assert oracle<1e-8
    # Conditioning on archived past indices, the occupancy for response j cannot use its landing.
    changed_a=aa.copy();changed_a[0,3:]+=5
    _,new=e.forward(changed_a,bb,.3,.75)
    np.testing.assert_array_equal(new[0,:4],pre[0,:4]);np.testing.assert_array_equal(new[1],pre[1])
    # Finite holdouts, training nesting, reset and reproducible participant-paired inference.
    for p in r["folds"]:
        for f in p["folds"]:
            assert f["train_ll_dual"]>=f["train_ll_common"]-1e-8>=f["train_ll_archived"]-1e-7
            assert all(v["train_ll"]>=f["train_ll_dual"]-1e-8 for v in f["choices"].values())
    assert z["archive"].size==44550
    assert np.max(abs((z["durable"]-z["rival"]).mean()-r["contrasts"]["durable_over_rival"]["mean"]))<1e-12
    quick={"brute_force_hidden_path_max_error":float(err),"scipy_emission_replay_max_error":oracle,
           "dormant_pulse_degrees":durable[0].tolist(),"transient_pulse_degrees":temp[0].tolist(),"motor_single_state_test":l.tolist(),
           "reflection_prefix_block_reset_and_future_action_checks":True,"training_nesting_checked_in_150_folds":True,"n_holdout":44550}
    (e.HERE/"checks.json").write_text(json.dumps(quick,indent=1)+"\n")
    print(quick)
if __name__=="__main__":main()
