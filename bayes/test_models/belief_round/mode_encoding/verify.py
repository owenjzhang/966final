"""Audit held-out scoring, scalar update algebra and the mode-filter timing."""
import json
from itertools import product
import numpy as np
from scipy.stats import norm
from evaluate import HERE, targets, check, ARMS, paired


def enumerate_modes():
    # Each trial's prior is a likelihood-weighted sum over earlier state paths.
    pi, rho = .31, .63
    probs = np.array([[.3,.63],[.7,.26],[.16,.69],[.55,.31],[.48,.5]])
    trans = np.array([[(1-rho)*(1-pi)+rho,(1-rho)*pi],[(1-rho)*(1-pi),(1-rho)*pi+rho]])
    init = np.array([1-pi,pi])
    q = pi
    errors = []
    for n,(a,b) in enumerate(probs):
        weight=np.zeros(2)
        for path in product(range(2),repeat=n+1):
            v=init[path[0]]
            for j in range(n):
                v*=probs[j,path[j]]*trans[path[j],path[j+1]]
            weight[path[-1]]+=v
        errors.append(abs(q-weight[1]/sum(weight)))
        posterior=q*b/((1-q)*a+q*b)
        q=(1-rho)*pi+rho*posterior
    assert max(errors)<1e-13
    return max(errors)


def grid_oracle():
    # Independent posterior by summing Gaussian probabilities over a fine location grid.
    sd=17.
    grid=np.arange(-220.,221.,.5)
    transition=norm.pdf(grid[:,None]-grid[None,:],scale=15.)
    o=np.array([0.,10.,-22.,12.,18.])
    z=np.array([0.,.2,-.4,.3,0.])
    rd,rt=targets(o[None],z[None],sd,2.)
    ordinary=norm.pdf(grid,loc=o[0],scale=sd)
    durable=ordinary.copy()
    worst=0.
    for j in range(1,len(o)):
        with np.errstate(over="ignore",under="ignore",invalid="ignore",divide="ignore"):
            ordinary_prior=transition@(ordinary/ordinary.sum())
            dur_prior=transition@(durable/durable.sum())
        like=norm.pdf(grid,loc=o[j],scale=sd)
        mod=norm.pdf(grid,loc=o[j],scale=sd*2**(-z[j]))
        ordinary=ordinary_prior*like
        durable=dur_prior*mod
        transient=ordinary_prior*mod
        centers=[np.average(grid,weights=p) for p in (ordinary,durable,transient)]
        worst=max(worst,abs(centers[1]-centers[0]-rd[0,j]),abs(centers[2]-centers[0]-rt[0,j]))
    assert worst<1e-8
    return worst


def main():
    p=json.loads((HERE/"results.json").read_text())
    with np.load(HERE/"heldout.npz") as ar:
        ids=ar["subjects"]
        assert list(ids)==[row["subject"] for row in p["subjects"]]
        for s,person in enumerate(p["subjects"]):
            for f,r in enumerate(person["folds"]):
                idx=r["test_blocks"]
                assert idx==[f,f+5,f+10]
                for arm,m in r["models"].items():
                    np.testing.assert_allclose(m["heldout_nll"],-ar[arm][s,idx].mean(),atol=1e-12)
        for key in p["summary"]["loss"]:
            assert ar[key].shape==(30,15,99) and np.all(np.isfinite(ar[key]))
            np.testing.assert_allclose(p["summary"]["loss"][key],-ar[key].mean(),atol=1e-12)
        gain=paired((ar["durable"]-ar["transient"]).mean(axis=(1,2)))
        np.testing.assert_allclose(gain["ci95"],p["summary"]["comparisons"]["durable_over_transient"]["ci95"])
    checks=dict(filter_path_enumeration_error=enumerate_modes(),gaussian_grid_error_deg=grid_oracle(),synthetic=check(),verified_folds=150,location_count=44550)
    (HERE/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks)
if __name__=="__main__":
    main()
