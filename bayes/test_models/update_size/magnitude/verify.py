"""Replay every held-out endpoint, verify chronology and recover a known signed exponent."""
import json
from pathlib import Path
import numpy as np
from scipy.special import erf
from evaluate import HERE, MODELS, GRID, NULLS, K, c, dose, exponents, objective


def synthetic(theta,seed):
    """Simulate fresh choices sequentially. Beams and widths are fixed experimental schedules."""
    data,archive=c.inputs()
    # Three independent realizations per each of the 30 real beam/width schedules used here.
    obs=np.tile(data.obs[:2].reshape(30,100),(3,1))
    width=np.tile(data.width[:2].reshape(30,100),(3,1))
    rng=np.random.default_rng(seed)
    p=dict(sigma_resp=20.,p_stay_lapse=.10,move_sd_deg=10.)
    sd=18.
    paddle=np.zeros_like(obs)
    paddle[:,0]=rng.uniform(0,360,len(obs))
    beta=np.ones_like(obs)
    for j in range(99):
        if j>0:
            raw=c.geometry(obs[:,:j],paddle[:,:j],width[:,:j])
            mag=np.minimum(1.,raw["size"][:,-1]/30.)
            beta[:,j]=np.exp2(theta[0]*raw["miss"][:,-1]+theta[1]*mag+theta[2]*raw["sign"][:,-1]*mag)
        mu=c.trajectory(obs[:,:j+1],sd,beta[:,:j+1])[:,-1]
        err=abs(c.circ(obs[:,j],paddle[:,j]))
        prob=.90*erf(err/(np.sqrt(2)*20.))/erf(180/(np.sqrt(2)*20.))
        moving=rng.random(len(obs))<prob
        center=np.where(moving,mu,paddle[:,j])
        kappa=np.where(moving,c.move_kappa(p["move_sd_deg"]),3283.)
        paddle[:,j+1]=np.rad2deg(rng.vonmises(np.deg2rad(center),kappa))%360
    geom=dose(c.features(obs,paddle,width))
    assert abs(exponents(geom,theta,"retained")[0]-beta[:,:-1]).max()<1e-10
    train=np.arange(len(obs))<60
    def rank(mask):
        scorer=c.paper_scorer(obs[mask],paddle[mask],p)
        return {e:objective(obs[mask],scorer,sd,geom[:,mask],e,"retained",c.trajectory)[0].mean() for e in GRID}
    lls=rank(train)
    null=max(NULLS,key=lls.get)
    fit=max(GRID,key=lls.get)
    scorer=c.paper_scorer(obs[~train],paddle[~train],p)
    loss=lambda th: objective(obs[~train],scorer,sd,geom[:,~train],th,"retained",c.trajectory)[0].mean()
    return dict(truth=theta,fit=fit,blind_fit=null,heldout_gain_free_over_blind=loss(fit)-loss(null),
                n_training=int(train.sum()*99),n_heldout=int((~train).sum()*99))


def main():
    data,archive=c.inputs()
    all_scores=np.load(HERE/"heldout.npz")
    fits=json.loads((HERE/"results.json").read_text())["subjects"]
    replay=0.; core_error=0.; geom_error=0.
    for s,r in enumerate(fits):
        obs,p,w=data.obs[s],data.paddle[s],data.width[s]
        g=c.features(obs,p,w)
        geom=dose(g)
        isvalid=g["sign"]!=0
        geom_error=max(geom_error,float(abs(abs(g["prior_move"]-g["u"])[isvalid]-abs(g["error"])[isvalid]).max()))
        for f,fold in enumerate(r["folds"]):
            test=np.array(fold["test_blocks"])
            original=archive[s]["folds"][f]
            for arm in MODELS:
                entry=fold["models"][arm]
                th=[entry[k] for k in ("a","b","k")]
                mode=("transient" if arm in ("discard_frozen","transient") else
                      "sign_only" if arm=="sign_only" else "retained")
                beta,retained=exponents(geom[:,test],th,mode)
                aim=c.trajectory(obs[test],fold["sd"],beta,retained)
                ll=c.paper_score(obs[test],p[test],aim,original["params"])
                replay=max(replay,float(abs(ll-all_scores[arm][s,test]).max()))
                if f==0 and arm=="candidate":
                    args=[original["params"][k] for k in c.engine.PARAM_NAMES]
                    core=np.array([c.engine.block_log_likelihood(o,y,np.r_[m,m[-1]],args)
                                   for o,y,m in zip(obs[test],p[test],aim)])
                    core_error=max(core_error,float(abs(core-ll).max()))
    assert replay<1e-8 and core_error<1e-7 and geom_error<1e-8
    obs=np.array([[0.,60.,120.,80.,85.],[0.,60.,120.,80.,85.]])
    p=np.array([[350.,120.,90.,80.,80.],[350.,0.,90.,80.,80.]])
    w=np.full_like(obs,60.)
    g=c.features(obs,p,w);shape=dose(g)
    beta,uns=exponents(shape,(0.,0.,1.),"transient")
    assert np.array_equal(g["sign"][:,2],[1.,-1.]) and np.array_equal(beta[:,2],[2.,.5])
    retain=c.trajectory(obs,18.,beta); transient=c.trajectory(obs,18.,beta,uns)
    assert (retain[:,:3]==transient[:,:3]).all()
    # The same round-2 likelihood and report are used for both histories; only the prior storage differs.
    beamcopy=obs.copy();beamcopy[:,2:]=[155.,250.,240.]
    assert np.array_equal(c.features(beamcopy,p,w)["sign"][:,:3],g["sign"][:,:3])
    assert np.allclose(c.trajectory(beamcopy,18.,beta)[:,:2],retain[:,:2])
    p2=p.copy();p2[:,2:]=12.
    assert np.array_equal(c.features(obs,p2,w)["sign"][:,:3],g["sign"][:,:3])
    assert np.all(abs(c.circ(transient[:,3],retain[:,3]))>.05)

    # Numerically integrate the core's scoring mixture for one history across all next endpoint angles.
    endpoints=np.arange(0.,360.,.05)
    cur=np.full(len(endpoints),10.)
    sequence=np.column_stack([np.full(len(endpoints),22.),cur])
    paddles=np.column_stack([cur,endpoints])
    aim=np.full((len(endpoints),1),37.)
    mass=np.exp(c.paper_score(sequence,paddles,aim,[20.,.1,10.])).sum()*.05
    assert abs(mass-1)<1e-10
    synth=[synthetic(th,seed) for th,seed in [((0.,0.,1.),76231),((0.,0.,0.),76232)]]
    checks=dict(replay_max_error=replay,independent_core_ll_max_error=core_error,
                common_arc_vs_final_error_max=geom_error,normalized_integral=mass,
                wrap_example=dict(old_paddle=350.,beam=60.,new_paddles=[120.,0.],
                                  next_beam=120.,sign=g["sign"][:,2].tolist(),size=g["size"][:,2].tolist(),
                                  exponent=beta[:,2].tolist(),ordinary_aim=c.trajectory(obs,18.,1.)[:,2].tolist(),
                                  updated_aim=retain[:,2].tolist(),following_aim=retain[:,3].tolist(),
                                  following_transient_aim=transient[:,3].tolist(),
                                  following_exponent=beta[:,3].tolist()),
                future_inputs_leave_label_unchanged=True,synthetic_recovery=synth)
    (HERE/"checks.json").write_text(json.dumps(checks,indent=1,allow_nan=False)+"\n")
    print(checks)


if __name__=="__main__":
    main()
