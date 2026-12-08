"""Full archive and independent physical-grid checks on the shared update-size implementation."""
import json
import time
import numpy as np
import common as c
from core import reference

def direct():
    beam=np.array([351.3,18.1,72.,190.4,222.,180.2,321.6,315.8])
    grid=np.arange(360.)
    sd=19.3; drift_sd=15.
    dx=c.circ(grid[:,None],grid)
    drift=np.exp(-.5*(dx/drift_sd)**2)
    drift/=drift.sum(axis=0)
    rewards=reference._expected_reward_table((sd,))
    b=np.array([.75,.45,.67,1.1,3.0,.8,1.17,2.11])
    max_error=0.
    for r in (b,np.ones_like(b),np.linspace(.64,1.23,len(b))):
        prior=np.full(360,1/360)
        expected=[]
        for x,show,keep in zip(beam,b,r):
            def update(power):
                a=prior*np.exp(-.5*power*(c.circ(x,grid)/sd)**2)
                with np.errstate(all="ignore"):
                    next_prior=drift@(a/a.sum())
                assert np.isclose(next_prior.sum(),1.)
                return next_prior
            with np.errstate(all="ignore"):
                util=update(show)@rewards
            assert np.isfinite(util).all()
            expected.append(reference.base.LOC_GRID[np.argmax(util)//2])
            prior=update(keep)
        actual=c.trajectory(beam,sd,b,r)
        max_error=max(max_error,float(abs(c.circ(actual,expected)).max()))
    assert max_error<1e-10
    # Observation perturbation acts causally; readout-only perturbation leaves later targets unchanged.
    pulse=np.ones_like(beam);pulse[4]=2
    base=c.trajectory(beam,sd,np.ones_like(beam))
    current=c.trajectory(beam,sd,pulse,1.)
    durable=c.trajectory(beam,sd,pulse)
    assert np.array_equal(base[:4],durable[:4])
    assert np.array_equal(current[5:],base[5:]) and current[4]==durable[4]
    delta=c.circ(durable,base)
    assert abs(delta[4])>1 and abs(delta[5])>.1
    return dict(direct_max_degrees=max_error,pulse_durable_degrees=delta.tolist(),pulse_current_degrees=c.circ(current,base).tolist())

def geometry():
    # Each run isolates one previous move and its retrospective error. j=2 receives j=1's label.
    cases=[(350,65,30,60,1,5), (10,0,320,60,-1,10), (0,70,40,60,1,0), # edge is a miss
           (0,70,80,60,0,0), (0,0,60,60,0,0), (0,10,320,60,0,0),
           (0,180,80,60,0,0), (0,20,180,60,0,0), (0,70,70,60,0,0), (350,65,30,120,0,0)]
    for a,p,x,w,s,size in cases:
        o=np.array([a,x,42.,33.]); paddle=np.array([a,p,77.,88.]); wid=np.array([60.,w,120.,60.])
        g=c.features(o,paddle,wid)
        assert g["sign"].tolist()==[0,0,s],(a,p,x,g)
        assert g["size"][2]==size and g["half"][2]==w/2
        o[2]+=120
        assert np.array_equal(g["sign"],c.features(o,paddle,wid)["sign"])
    data,_=c.inputs()
    raw=c.geometry(data.obs,data.paddle,data.width)
    aligned=c.features(data.obs,data.paddle,data.width)
    ok=aligned["eligible"]
    assert np.array_equal(~raw["miss"],data.hit.astype(bool))
    assert np.array_equal(aligned["sign"][...,2:],raw["sign"][...,1:-2])
    projected=abs(aligned["u"]-aligned["prior_move"])-aligned["half"]
    circular=abs(aligned["error"])-aligned["half"]
    max_error=float(abs(projected[ok]-circular[ok]).max())
    assert max_error<1e-9
    return dict(cases=len(cases),catch_agrees_with_archive=True,projected_vs_circular_on_eligible_degrees=max_error,
                counts={k:int(aligned[k].sum()) for k in ("miss","eligible","over","under")})

def main():
    data,arch=c.inputs()
    with np.load(c.BAYES/"test_models/visible_target/heldout.npz") as z:
        gold=z["paper"];assert list(z["subjects"])==data.ids
    replay=np.empty_like(gold)
    train_error=target_error=core_score_error=0.
    for s,p in enumerate(arch):
        obs,pad=data.obs[s],data.paddle[s]
        for f,rec in enumerate(p["folds"]):
            train,test=c.fold_masks(f)
            assert rec["test_blocks"]==list(np.flatnonzero(test))
            sd=rec["noise_sd"]
            target=c.trajectory(obs,sd,1.)
            baseline=np.stack([c.engine.ideal_locations(o,h,c.engine.constant_noise(sd)) for o,h in zip(obs,data.hit[s])])
            target_error=max(target_error,float(abs(c.circ(target,baseline)).max()))
            params=rec["params"]
            result=c.paper_score(obs,pad,target,params)
            repeated=np.stack([c.engine.block_log_likelihood(o,p,b,[params[k] for k in c.engine.PARAM_NAMES]) for o,p,b in zip(obs,pad,baseline)])
            core_score_error=max(core_score_error,float(abs(result-repeated).max()))
            train_error=max(train_error,abs(float(result[train].sum())-rec["train_log_likelihood"]))
            replay[s,test]=result[test]
    arc_error=float(abs(replay-gold).max())
    assert target_error<1e-9 and max(arc_error,core_score_error)<1e-8 and train_error<1e-7
    g=c.features(data.obs[0],data.paddle[0],data.width[0])
    beta=np.exp(.007*g["size"]*g["sign"])
    sd=arch[0]["folds"][0]["noise_sd"];obs=data.obs[0]
    arr=np.stack((beta,np.ones_like(beta)))
    batch=c.trajectory(obs,sd,arr)
    assert np.array_equal(batch[0],c.trajectory(obs,sd,beta))
    q=c.paper_scorer(obs,data.paddle[0],arch[0]["folds"][0]["params"])
    assert np.array_equal(q(batch)[0],q(batch[0]))
    secs={}
    for fn in (c.trajectory,c.kalman_trajectory):
        fn(obs,sd,beta);t=time.perf_counter()
        for i in range(40): fn(obs,sd,beta)
        secs[fn.__name__]=(time.perf_counter()-t)/40
    out=dict(subjects=30,folds=150,responses=int(replay.size),neutral_loss=float(-replay.mean()),max_core_target_degrees=target_error,
       max_core_score_nats=core_score_error,max_archive_trial_nats=arc_error,max_archive_training_nats=train_error,
       geometry=geometry(),observer=direct(),candidate_broadcast_passed=True,seconds_per_15x99=secs)
    (c.HERE/"common_checks.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out)
if __name__=="__main__":main()
