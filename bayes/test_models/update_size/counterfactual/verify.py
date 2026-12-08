"""Circular geometry, strictly prospective indexing, normalized response and conditional recovery."""
from evaluate import ARMS,HERE,c,cue,json,np
from scipy.special import erf

def fixture(B,D,U,half=30.,origin=350.):
    # P0 -> P1 was the response to X0. X1 is the retrospective test of that response.
    o=(origin+np.array([B,U,81.,65.,55.]))[None]%360
    p=(origin+np.array([0.,D,32.,34.,45.]))[None]%360
    w=np.full_like(o,2*half)
    return o,p,w

def synthetic():
    for B,D,U,sign,z in ((40,70,20,1,.5),(40,20,70,-1,.5),(-40,-70,-20,1,.5),(-40,-20,-70,-1,.5),
            (5,20,55,-1,.5),(-5,20,55,0,0),(.5,20,55,0,0),(40,20,180,0,0),
            (180,20,70,0,0),(40,0,70,0,0),(40,20,-70,0,0),(40,20,30,0,0),
            (40,160,20,1,1),(40,20,160,-1,1),(40,20,50,-1,0)):
        o,p,w=fixture(B,D,U)
        v=cue(o,p,w)
        assert (v["sign"][0,2],v["z"][0,2])==(sign,z),(B,D,U,v)
        assert np.all(v["sign"][0,:2]==0)
        vr=cue((o+73)%360,(p+73)%360,w)
        np.testing.assert_allclose(v["z"],vr["z"])
        # Altering the to-be-weighted observation at j=2 cannot relabel the prior decision.
        o[0,2]=(o[0,2]+137)%360
        np.testing.assert_allclose(v["z"][0,:3],cue(o,p,w)["z"][0,:3])
    # Direct search in feasible gains, in three arcs crossing the seam including near the antipode.
    worst=0.
    for B,D,U in ((40,70,20),(40,20,70),(9,15,170)):
        o,p,w=fixture(B,D,U)
        v=cue(o,p,w)
        d=np.linspace(.0001,179.9999,60001)
        ok=abs(c.circ((p[0,0]+d)%360,o[0,1]))<30
        exact=v["raw_mismatch"][0,2]
        via_grid=(D-d[ok][np.argmin(abs(d[ok]-D))])/B
        worst=max(worst,abs(exact-via_grid))
    assert worst<.0005
    # Identical forced prefixes and independent final samples from a known signed gain.
    rng=np.random.default_rng(87329)
    n=2000
    direction=rng.choice([-1,1],n)
    over=rng.random(n)<.5
    origin=rng.uniform(0,360,n)
    b=40.*direction
    d=np.where(over,70.,20.)*direction
    u=np.where(over,20.,70.)*direction
    o=(origin[:,None]+np.stack([b,u,rng.choice([-1.,1.],n)*70,0.*b],axis=1))%360
    p=(origin[:,None]+np.stack([0.*d,d,d,0.*d],axis=1))%360
    width=np.full_like(o,60.)
    g=cue(o,p,width)
    scorepars=[15.,.05,8.]
    true=1.
    def pred(k,common=0.):
        return c.trajectory(o,20.,np.exp2((common+k*g["sign"])*g["z"]))
    target=pred(true)[:,-1]
    err=abs(c.circ(o[:,2],p[:,2]))
    move=(1-scorepars[1])*erf(err/(np.sqrt(2)*scorepars[0]))/erf(180/(np.sqrt(2)*scorepars[0]))
    moving=rng.random(n)<move
    angle=np.where(moving,target,p[:,2])
    kappa=np.where(moving,c.move_kappa(scorepars[2]),3283.)
    p[:,3]=(angle+np.rad2deg(rng.vonmises(np.zeros(n),kappa)))%360
    ll=lambda k,a:float(c.paper_score(o,p,pred(k,a),scorepars)[:,-1].mean())
    scores={float(k):max(ll(k,a) for a in (0.,-.5,.5,-1.,1.)) for k in (0.,-.5,.5,-1.,1.)}
    assert max(scores,key=scores.get)==true
    # Numerically integrate a single-trial density in units of degrees.
    out=np.arange(0,360,.05)
    op=np.tile([[35.,50.]],(len(out),1));pp=np.column_stack((np.full(len(out),2.),out))
    lp=c.paper_score(op,pp,np.full((len(out),1),57.),scorepars)
    density_norm=float((np.exp(lp)*.05).sum())
    assert abs(density_norm-1)<1e-10
    return dict(max_gain_error_against_dense_success_interval=float(worst),conditional_synthetic_final_draws=n,
                synthetic_true_k=true,synthetic_scores=scores,density_integral_per_degree=density_norm)

def main():
    verification=synthetic()
    if (HERE/"heldout.npz").exists():
        data,archive=c.inputs()
        rows=json.loads((HERE/"results.json").read_text())["subjects"]
        with np.load(HERE/"heldout.npz") as stored:
            np.testing.assert_array_equal(stored["subjects"],data.ids)
            dest={k:stored[k] for k in ARMS}
        worst=0.
        n=0
        for i,r in enumerate(rows):
            o,p,w=data.obs[i],data.paddle[i],data.width[i]
            v=cue(o,p,w)
            for f in r["folds"]:
                test=f["test"];sd=f["sd"]
                for name,fit in f["models"].items():
                    b,k=fit["b"],fit["k"]
                    mag=v["angular_magnitude"][test] if name=="angular" else v["z"][test]
                    raw=np.exp2(mag*(b+k*v["sign"][test]))
                    kept=np.exp2(b*mag) if name in ("immediate","frozen_immediate") else None
                    if name=="delayed":
                        aim=(c.trajectory(o[test],sd,np.exp2(b*mag))+k*v["old_correction"][test])%360
                    else:
                        aim=c.trajectory(o[test],sd,raw,retained=kept)
                    # Independent scorer from core C++, padded with unused final aim.
                    theta=[f["params"][x] for x in c.engine.PARAM_NAMES]
                    lp=np.stack([c.engine.block_log_likelihood(o[j],p[j],np.r_[aim[h],0.],theta) for h,j in enumerate(test)])
                    worst=max(worst,float(abs(lp-dest[name][i,test]).max()))
                    n+=lp.size
        assert worst<2e-8,worst
        verification.update(reconstructed_trial_scores=n,maximum_error_vs_independent_core_density=worst)
    print(verification)
    (HERE/"verification.json").write_text(json.dumps(verification,indent=1,allow_nan=False)+"\n")
if __name__=="__main__": main()
