"""Re-evaluate the archived rich HMM densities with SciPy on every candidate and held-out row."""
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import vonmises
import run as w

def replay(dec,aim):
    mu,extra,k0,kw=dec.parts(aim)
    def vm(mu,k):
        return vonmises.logpdf(np.deg2rad(dec.y-mu),k)+np.log(np.pi/180.)
    stay=vm(0.,3283.)
    ordinary=np.logaddexp(np.log1p(-dec.w)+vm(mu,k0),np.log(dec.w)+vm(mu,kw))
    s0=np.logaddexp(np.log1p(-dec.p0)+stay,np.log(dec.p0)+ordinary)
    s1=np.logaddexp(np.log1p(-dec.p1)+stay,np.log(dec.p1)+vm(extra,dec.ke))
    q=np.full(len(aim),dec.pi)
    logs=np.empty_like(aim)
    for t in range(aim.shape[1]):
        with np.errstate(divide="ignore"):
            a=np.log1p(-q)+s0[:,t];b=np.log(q)+s1[:,t]
        ll=np.logaddexp(a,b);logs[:,t]=ll
        q=dec.rho*np.exp(b-ll)+(1-dec.rho)*dec.pi
    return logs

def main():
    res=json.loads((w.HERE/"results.json").read_text())
    z=dict(np.load(w.HERE/"heldout.npz"))
    worst=overall=target_error=0.;n=0;train_error=0.
    for f,fits in enumerate(res["fold_fits"]+[res["all_data_fit"]]):
        pars={"neutral":(1.,1.),"shared":(fits["C"],fits["C"]),"free":(fits["A"],fits["B"])}
        assert fits["objective_free"]>=fits["objective_shared"]-1e-7 and fits["objective_shared"]>=fits["objective_neutral"]-1e-7
        for s,idx,sd,obs,sign,dec in w.blocks(f,"test"):
            for k,(a,b) in pars.items():
                beta=np.where(sign>0,a,np.where(sign<0,b,1.))
                aim=w.r.c.trajectory(obs,sd,beta)
                ind=replay(dec,aim)
                original=dec.decode(dec.parts(aim))
                overall=max(overall,float(abs(original-ind).max()))
                if f<5:
                    worst=max(worst,float(abs(ind-z[k][s,idx]).max()))
                for label in (1,-1):
                    matches=np.flatnonzero(sign[0]==label)
                    if len(matches):
                        t=matches[0];levels,i=np.unique(beta[0,:t+1],return_inverse=True)
                        ref=w.r.engine.ideal_locations(obs[0,:t+1],i.astype(np.uint8),w.r.engine.constant_noise(sd,levels))[-1]
                        target_error=max(target_error,float(abs(w.r.D(ref,aim[0,t]))));n+=1
        chunks=w.blocks(f,"train")
        for k,(a,b) in pars.items():
            train_error=max(train_error,abs(float(w.evaluate(chunks,a,b).sum())-fits["objective_"+k]))
    assert max(worst,overall,target_error,train_error)<1e-7
    out=dict(heldout_responses_per_arm=44550,max_independent_density_error=worst,max_scipy_all_arms=overall,
             checked_triggered_prefixes=n,max_core_prefix_target_degrees=target_error,max_training_replay=train_error,
             max_archive_replay=max(f["max_archive_error"] for f in res["fold_fits"]))
    (w.HERE/"checks.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(out)
if __name__=="__main__":main()
