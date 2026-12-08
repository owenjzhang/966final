"""Independent direct convolution and reward search, plus held-out score audit."""
import evaluate as e
import json
import math
import numpy as np
from scipy.integrate import quad
from scipy.stats import gennorm
from core import reference


def dense_check(beams, sd, p):
    m = np.arange(360)
    r = np.deg2rad(m)
    circle = lambda x: (np.asarray(x)+180)%360-180
    drift = np.exp(-.5*(circle(m[:,None]-m[None,:])/15)**2)
    drift /= drift.sum(axis=0)
    prior = np.full(360,1/360)
    dist = gennorm(p, scale=sd/np.sqrt(gennorm.var(p)))
    relative = circle(np.arange(3600)/10)
    rewards = []
    for width,gain in ((60,20),(120,15)):
        lo,hi = relative-width/2,relative+width/2
        # Truncate each of three images to the author's principal domain.
        catches = np.zeros(len(lo))
        for shift in (-360,0,360):
            left,right = np.maximum(-180,lo+shift),np.minimum(180,hi+shift)
            good = right>left
            catches[good] += dist.cdf(right[good])-dist.cdf(left[good])
        offsets=(np.arange(3600)[:,None]-10*m[None,:])%3600
        rewards.append(gain*catches[offsets]-10)
    policy, widths, z = e.history(beams[None,:],sd,p,True)
    max_gap, max_angle, max_z, max_norm = 0.,0.,0.,0.
    for t,x in enumerate(beams):
        if t>0:
            resultant = np.sum(prior*np.exp(1j*r))
            expected_z = circle(x-np.rad2deg(np.angle(resultant)))/np.sqrt(
                sd*sd-2*np.log(abs(resultant))*(180/np.pi)**2)
            max_z = max(max_z,abs(expected_z-z[0,t]))
        post = prior*dist.pdf(circle(x-m))
        post /= post.sum()
        prior = np.einsum('ij,j->i',drift,post)
        max_norm = max(max_norm,abs(prior.sum()-1))
        ev = np.stack([np.einsum('ij,j->i',reward,prior) for reward in rewards],axis=-1)
        assert np.isfinite(ev).all() and np.isfinite(prior).all()
        loc_idx = int(round(policy[0,t]*10))
        w = int(widths[0,t]>90)
        max_gap = max(max_gap,float(ev.max()-ev[loc_idx,w]))
        where = np.unravel_index(np.argmax(ev),ev.shape)
        max_angle = max(max_angle,abs(circle(where[0]/10-policy[0,t])))
        assert w==where[1]
    assert max_gap<1e-8 and max_angle<.0001 and max_z<1e-6 and max_norm<1e-12
    return dict(n=len(beams),max_reward_regret=max_gap,max_target_error_deg=max_angle,
                max_z_error=max_z,max_mass_error=max_norm)


def mass_audit():
    err, varerr, rewerr = 0.,0.,0.
    for sd in (2.,20.,60.):
        for p in (2,4):
            a=e.scale(sd,p)
            def density(x):
                return p/(2*a*math.gamma(1/p))*np.exp(-(abs(x)/a)**p)
            err=max(err,abs(2*quad(density,0,np.inf)[0]-1))
            varerr=max(varerr,abs(2*quad(lambda x:x*x*density(x),0,np.inf)[0]-sd**2))
            values=e.rewards(sd,p)
            for j in (0,44,123,382,593,1195,1527,1795,2231,3506):
                center=(j/10+180)%360-180
                for w,(half,gain) in enumerate(((30,20),(60,15))):
                    pr=0.
                    for image in (-360,0,360):
                        left=max(-180,center+image-half)
                        right=min(180,center+image+half)
                        if right>left:
                            pr+=quad(density,left,right,epsabs=1e-12)[0]
                    rewerr=max(rewerr,abs(values[w,j]-(pr*gain-10)))
    assert err<1e-10 and varerr<1e-8 and rewerr<1e-9
    return dict(max_density_mass_error=err,max_variance_error_deg2=varerr,max_quadrature_reward_error=rewerr)


def synthetic_checks():
    innovations = [5.,15.,25.,45.,60.,80.,100.]
    obs=np.array([[100.]*10+[100.+x] for x in innovations])
    aims={p:e.history(obs,20.,p)[0][:,-1]-100. for p in (2,4)}
    assert all(aims[4][:2]<aims[2][:2]) and all(aims[4][-3:]>aims[2][-3:])
    # Integrate both models' predicted response distributions on an independent
    # held-out response grid for the 80-degree probe. The generating policy
    # must win in expectation in either direction.
    grid=np.arange(3600)/10
    def response_density(theta, loc):
        k=reference.base.kappa_from_circular_sd(theta[2])
        from scipy.special import ndtr
        prob=(1-theta[1])*(ndtr(80/theta[0])-.5)/(ndtr(180/theta[0])-.5)
        return (prob*np.exp(reference.base._von_mises_logpdf(grid,loc,k))+
                (1-prob)*np.exp(reference.base._von_mises_logpdf(grid,100,reference.base.KAPPA_NO_MOVE)))
    densities=[response_density((10,.05,9),100+aims[p][-2]) for p in (2,4)]
    masses=[np.sum(d)*.1 for d in densities]
    advantages=[np.sum(d*np.log(d/other))*.1 for d,other in
                ((densities[0],densities[1]),(densities[1],densities[0]))]
    assert np.max(np.abs(np.array(masses)-1))<1e-10 and min(advantages)>0
    return dict(innovation=innovations,gaussian_shift=aims[2].tolist(),quartic_shift=aims[4].tolist(),
                response_masses=masses,expected_log_score_advantage_for_true_gaussian_and_quartic=advantages)


def score_audit():
    data=e.engine.load_data()
    subs=json.loads((e.HERE/"results.json").read_text())["subjects"]
    with np.load(e.HERE/"heldout.npz") as archive:
        recompute_error={k:0. for k in e.NAME}
        null_error=0.
        for i,s in enumerate(subs):
            for row in s["folds"]:
                blocks=row["test_blocks"]
                for name in e.NAME:
                    rec=row[name]
                    sd,p=rec["sd"],rec["p"]
                    pred=e.history(data.obs[i,blocks],sd,p)[0]
                    theta=list(rec["params"][n] for n in e.engine.PARAM_NAMES)
                    for k,b in enumerate(blocks):
                        if name=="archived":
                            original=e.engine.ideal_locations(data.obs[i,b],np.zeros(100,np.uint8),
                                                               e.engine.constant_noise(sd))
                            null_error=max(null_error,float(np.max(abs(original-pred[k]))))
                        independently=reference.location_log_likelihood(
                            data.obs[i,b],data.paddle[i,b],pred[k],theta)
                        recompute_error[name]=max(recompute_error[name],
                            float(np.max(abs(independently-archive[name][i,b]))))
                assert row["selected"]["train_log_likelihood"]+1.01e-6>=max(
                    row[k]["train_log_likelihood"] for k in ("archived","gaussian","quartic"))
                assert row["gaussian"]["train_log_likelihood"]+1.01e-6>=row["archived"]["train_log_likelihood"]
        assert null_error==0 and max(recompute_error.values())<1e-6
    return dict(null_max_core_target_difference_degrees=null_error,
                max_abs_trial_log_score_difference=recompute_error,scored_responses_per_model=44550)


if __name__=="__main__":
    e.build()
    beams=np.array([355.2,2.1,13.8,18.4,72.3,77.6,288.2,121.1,125.7,14.3,2.2,359.8])
    result=dict(beam_integration=mass_audit(),exhaustive_targets={
        str((sd,p)):dense_check(beams,sd,p) for sd in (2.,20.,60.) for p in (2,4)},
        actual_block_target_probe=dense_check(e.engine.load_data().obs[0,0,:15],18.7,4),
        synthetic=synthetic_checks(), scoring=score_audit())
    (e.HERE/"checks.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print(json.dumps(result,indent=1))
