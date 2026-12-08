"""Independent normalized-density and data checks, plus a synthetic distinguishing signal."""
from evaluate import (np, HERE, ARCHIVE, vm, decode, next_cues, reweight, mean_offsets,
                      prepare, makepack, per_trial, paired, diff, json)
from scipy.special import i0
from scipy.stats import vonmises


def synthetic():
    # A symmetric, uncertain previous intention lets incoming evidence identify a branch.
    x=np.array([[0.,50.],[0.,-50.]])
    b=np.zeros_like(x);pad=b.copy()
    mu=np.full_like(x,-35.);sp=np.full_like(x,35.)
    post=np.zeros(x.shape+(3,));post[...,1:]=.5
    w,e,c=next_cues(30.,x,b,pad,mu,sp,post)
    a,z=reweight(w,e,1.)
    mean=mean_offsets(z,c)[:,1];motor=mean_offsets(a,c)[:,1]
    np.testing.assert_allclose(mean[0],-mean[1],atol=1e-12)
    np.testing.assert_allclose(motor,0,atol=1e-12)
    assert mean[0]>5
    rng=np.random.default_rng(96603)
    n=20000
    index=rng.integers(2,size=n)
    held=np.arange(n)%5==0
    recovery={}
    for generating,center in [("belief",mean),("motor",motor)]:
        y=np.rad2deg(rng.vonmises(np.deg2rad(center[index]),100.))
        best=(np.inf,0.)
        for alpha in (0,.125,.25,.5,.75,1.):
            _,tmp=reweight(w,e,alpha)
            proposal=mean_offsets(tmp,c)[:,1][index]
            train=-vm(y[~held],proposal[~held],100).mean()
            best=min(best,(train,alpha))
        _,tmp=reweight(w,e,best[1]);proposal=mean_offsets(tmp,c)[:,1][index]
        advantage=float((vm(y[held],proposal[held],100)-vm(y[held],motor[index][held],100)).mean())
        recovery[generating]=dict(n_test=int(held.sum()),selected_alpha=best[1],held_belief_over_motor=advantage)
    assert recovery["belief"]["selected_alpha"]==1 and recovery["belief"]["held_belief_over_motor"]>.20
    assert recovery["motor"]["selected_alpha"]==0
    return mean.tolist(),recovery


def normalized():
    grid=np.arange(-180,180,.05)[None,:]
    def constant(x): return np.full_like(grid,x)
    theta=np.array([0,0,0,0,0,.6,.9,.1,1.,.7,.4,-.3,.6,0,1.4,.7])
    weights=np.broadcast_to([.20,.34,.16,.30],grid.shape+(4,))
    indices=[-35.,12.,42.]
    components=[prepare(constant(center),theta,constant(.2),constant(30),dict(gain=.7),weights,grid) for center in indices]
    after=np.broadcast_to([.25,.45,.30],grid.shape+(3,))
    stay,parts=makepack(components,after)
    x=per_trial(stay,parts,constant(25),.06)
    error=abs(np.exp(x).sum()*.05-1.)
    # Independent mixture calculation using SciPy densities per radian.
    mixed=np.zeros_like(grid)
    for j,center in enumerate(indices):
        inside=np.clip(center,-30,30)
        a=(theta[5]+.2*theta[7])*inside+theta[6]*(center-inside)
        m=np.sign(a)*np.hypot(a,np.exp(theta[8]))
        var=np.exp(2*(theta[9]+theta[12]*np.log1p(abs(m)/15)))
        for wt,mu,k in zip(weights[0,0],(0,m+1.5,m+1.5,.7*center+1.5),
                           (3283,3283/(1+var),3283/(1+var*np.exp(2*theta[10])),3283/(1+np.exp(2*theta[14])))):
            mixed+=after[0,0,j]*wt*vonmises.pdf(np.deg2rad(grid-mu),k)*np.pi/180
    replay=np.max(abs(np.log(mixed)-x))
    assert error<1e-10 and replay<1e-9
    return float(error),float(replay)


def chronology():
    rng=np.random.default_rng(96613)
    y=rng.normal(0,18,(2,40))
    d=rng.normal(0,30,y.shape)
    state=np.full_like(y,.2);half=np.full_like(y,30);gate=np.zeros_like(y)
    theta=np.array([0,0,0,0,0,.6,.9,.1,1.,.7,.4,-.3,.6,0,1.4,.7])
    fit=dict(gain=.7,pi=.4,rho=.67,delta=-.4)
    cutoff=17
    def evaluate(z):
        _,p,m,s,_=decode(z,d,theta,state,half,gate,fit)
        w,e,c=next_cues(30,d,np.zeros_like(d),np.zeros_like(d),m,s,p)
        _,after=reweight(w,e,.75)
        return mean_offsets(after,c)
    old=evaluate(y);y[:,cutoff:]+=45
    new=evaluate(y)
    assert np.array_equal(old[:,:cutoff+1],new[:,:cutoff+1]) and np.max(abs(old[:,cutoff+1:]-new[:,cutoff+1:]))>0
    return True


def main():
    values=json.loads((HERE/"results.json").read_text())
    with np.load(HERE/"heldout.npz") as a,np.load(ARCHIVE/"persistent_gain/heldout.npz") as beam:
        assert np.array_equal(a["subjects"],beam["subjects"])
        reference=beam["scaled_beam_persistent_split"]
        external={m+"_over_beam":paired((a[m]-reference).mean(axis=(1,2))) for m in ("belief","momentum","sample")}
        external["sample_over_momentum"]=paired((a["sample"]-a["momentum"]).mean(axis=(1,2)))
        assert abs((a["belief"]-a["motor"]).mean()-values["comparisons"]["belief_over_motor"]["mean"])<1e-12
        assert len(a["subjects"])==30 and a["belief"].size==44550
    s,rec=synthetic()
    area,err=normalized()
    res=dict(normalization_abs_error=area,independent_density_replay_max_abs=err,chronology=chronology(),
             synthetic_reversal_deg=s,synthetic_recovery=rec,additional_comparisons=external)
    (HERE/"checks.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=1))

if __name__=="__main__":
    main()
