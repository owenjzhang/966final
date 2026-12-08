"""Independently reconstruct the learned exponent sequence and exact held-out likelihoods."""
import json
import numpy as np
from scipy.special import erf
from scipy.stats import vonmises
from pooled import HERE,ARMS,c,exponents,paired


def convolution(s,A,B,rho):
    pulses=np.where(s>0,np.log(A),np.where(s<0,np.log(B),0.))
    powers=rho**np.arange(s.shape[-1])
    sums=np.array([np.convolve(row,powers,mode="full")[:len(row)] for row in pulses.reshape(-1,s.shape[-1])]).reshape(s.shape)
    return np.exp(np.clip(sums,-np.log(64.),np.log(64.)))


def main():
    s=np.array([0,0,1,0,-1,0,0]).reshape(1,-1)
    w=exponents(s,np.log(4.),np.log(.25),.5)
    expected=np.array([1.,1.,4.,2.,.25*np.sqrt(2.),(.25*np.sqrt(2.))**.5,(.25*np.sqrt(2.))**.25])
    np.testing.assert_allclose(w[0],expected)
    np.testing.assert_allclose(w,convolution(s,4.,.25,.5))
    np.testing.assert_allclose(exponents(s[:,:4],np.log(4.),np.log(.25),.5),w[:,:4])
    np.testing.assert_allclose(exponents(-s,np.log(4.),np.log(.25),.5),1/w)
    pair=np.concatenate((s,-s),axis=0)
    np.testing.assert_allclose(exponents(pair,np.log(4.),np.log(.25),.5)[1],1/w[0])
    data,archive=c.inputs()
    src=json.loads((HERE/"pooled_results.json").read_text())
    s=c.features(data.obs,data.paddle,data.width)["sign"]
    assert np.all(s[:,:,:2]==0)
    max_density=0.;max_weight=0.;terms=0
    with np.load(HERE/"pooled_heldout.npz") as arr:
        assert list(arr["subjects"])==data.ids
        for f,item in enumerate(src["folds"]):
            train,held=c.fold_masks(f)
            assert item["test_blocks"]==np.flatnonzero(held).tolist()
            for arm in (*ARMS,"frozen_no_memory"):
                pars=item["fits"]["dynamic" if arm=="frozen_no_memory" else arm]
                rho=0. if arm=="frozen_no_memory" else pars["rho"]
                beta=convolution(s[:,held],pars["A"],pars["B"],rho)
                if arm=="dynamic":
                    max_weight=max(max_weight,float(abs(arr["exponent"][:,held]-beta).max()))
                for i in range(len(data.ids)):
                    r=archive[i]["folds"][f]
                    pp=r["params"]
                    obs,pad=data.obs[i,held],data.paddle[i,held]
                    target=c.trajectory(obs[:,:-1],r["noise_sd"],beta[i])
                    gate=(1-pp["p_stay_lapse"])*erf(abs(c.circ(obs[:,:-1],pad[:,:-1]))/(np.sqrt(2)*pp["sigma_resp"]))/erf(180/(np.sqrt(2)*pp["sigma_resp"]))
                    with np.errstate(divide="ignore"):
                        stay=np.log1p(-gate)+vonmises.logpdf(np.deg2rad(pad[:,1:]-pad[:,:-1]),3283.)
                        move=np.log(gate)+vonmises.logpdf(np.deg2rad(pad[:,1:]-target),c.move_kappa(pp["move_sd_deg"]))
                    log_density=np.logaddexp(stay,move)+np.log(np.pi/180)
                    max_density=max(max_density,float(abs(log_density-arr[arm][i,held]).max()))
                    terms+=log_density.size
        for key,v in src["summary"]["loss"].items():np.testing.assert_allclose(v,-arr[key].mean())
    assert max_density<2e-8 and max_weight<1e-10
    checks=dict(synthetic_signed_sequence=w[0].tolist(),verified_likelihoods=terms,max_exponent_error=max_weight,max_logdensity_error=max_density)
    (HERE/"pooled_checks.json").write_text(json.dumps(checks,indent=1)+"\n")
    print(checks)
if __name__=="__main__":
    main()
