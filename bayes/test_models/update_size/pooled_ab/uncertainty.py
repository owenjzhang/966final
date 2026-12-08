"""Cluster-resampled uncertainty, conditional on each participant's archived nuisances."""
from evaluate import HERE, Objective, solve, write, np, json, minimize, RectBivariateSpline
from itertools import product

def spline_optimum(x,y,z):
    # Start at the best lattice point, then maximize the bicubic interpolation continuously.
    sp=RectBivariateSpline(x,y,z,kx=3,ky=3,s=0)
    i,j=np.unravel_index(z.argmax(),z.shape)
    def value(point):
        a,b=point
        return -float(sp.ev(a,b)), -np.array([sp.ev(a,b,dx=1),sp.ev(a,b,dy=1)])
    r=minimize(value,[x[i],y[j]],jac=True,method="L-BFGS-B",
               bounds=[(x[0],x[-1]),(y[0],y[-1])],options=dict(ftol=1e-14))
    assert r.success
    return r.x

def main():
    desc=json.loads((HERE/"descriptive.json").read_text())
    center=np.asarray(desc["log2"])
    grid=[axis+np.arange(-1.5,1.5001,.25) for axis in center]
    x,y=grid
    obj=Objective(None)
    baseline=obj.evaluate(center)
    surface=np.empty((len(x),len(y),30))
    for i,a in enumerate(x):
        for j,b in enumerate(y):
            surface[i,j]=obj.evaluate((a,b))-baseline
    rng=np.random.default_rng(603891)
    counts=rng.multinomial(30,np.full(30,1/30),size=2000)
    # Resample complete participants. Each person's settings, outcomes, and blocks stay together.
    opt=np.stack([spline_optimum(x,y,np.einsum("ijk,k->ij",surface,w)) for w in counts])
    assert ((opt[:,0]>x[0]+1e-5)&(opt[:,0]<x[-1]-1e-5)&
            (opt[:,1]>y[0]+1e-5)&(opt[:,1]<y[-1]-1e-5)).all(), "enlarge surface"
    full_interp=spline_optimum(x,y,surface.sum(axis=-1))
    ref_interp=RectBivariateSpline(x,y,surface.sum(axis=-1))
    holdout_pts=np.array([center+offset for offset in product((-.36,.11,.42),(-.44,-.13,.31))])
    errors=[float(ref_interp.ev(*p)-(obj.evaluate(p)-baseline).sum()) for p in holdout_pts]
    raw=2.**np.column_stack([opt,opt[:,0]-opt[:,1]])
    ci=np.percentile(raw,[2.5,50,97.5],axis=0).T
    info=dict(names=["A","B","A/B"],percentiles_2_5_50_97_5=ci.tolist(),n_bootstrap=len(opt),
              frac_A_gt_1=float((opt[:,0]>0).mean()),frac_B_lt_1=float((opt[:,1]<0).mean()),
              frac_A_gt_B=float((opt[:,0]>opt[:,1]).mean()), envelope_hits=0,
              max_interior_loglik_interpolation_error=max(abs(np.array(errors))),
              original_discrete_vs_interpolated_log2_difference=(center-full_interp).tolist())
    write("uncertainty.json",info)
    np.savez_compressed(HERE/"bootstrap.npz",counts=counts,log2_estimates=opt,grid_a=x,grid_b=y,
                        participant_loglik_relative=surface)
    print("bootstrap",info,flush=True)
    validation=[]
    for index in (0,1,2,3,4,5):
        p=opt[index]
        r=solve(obj,counts[index],around=p)
        validation.append(dict(resample=index,interpolated_log2=p.tolist(),exact_log2=r["log2"],
                               max_change_log2=float(np.max(abs(p-np.array(r["log2"])))),
                               direct_improvement_nats=float(r["log_likelihood"]-counts[index]@obj.evaluate(p))))
    info["direct_bootstrap_checks"]=validation
    write("uncertainty.json",info)
    print("maximum checked cluster estimate change",max(w["max_change_log2"] for w in validation),flush=True)

if __name__=="__main__":
    main()
