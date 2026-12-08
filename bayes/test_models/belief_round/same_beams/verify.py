"""Independently replay pair labels, matched histories, signed endpoint geometry and intercepts."""
import json
import numpy as np
from evaluate import HERE,CONFIGS,OUTCOMES,setup


def wrap(x):
    return (x+180)%360-180


def projection(x, side):
    return side*180/np.pi*np.sin(np.pi/180*x)


def main():
    results=json.loads((HERE/"results.json").read_text())["cohorts"]
    checks={}
    for env,controls in results.items():
        data,groups,hashes=setup(env)
        for name,offset,h in CONFIGS:
            c=np.load(HERE/f"{env}_{name}.npz")
            a,b,i,j,t=(c[k] for k in ("outside_person","inside_person","outside_block","inside_block","trial"))
            source=data.obs[a,i,t]
            assert np.array_equal(data.obs[a,i,:],data.obs[b,j,:])
            assert np.array_equal(c["beam"],source)
            side=c["side"]
            ea=wrap(source-data.paddle[a,i,t])
            eb=wrap(source-data.paddle[b,j,t])
            assert np.all((np.sign(ea)==side)&(np.sign(eb)==side)&(a!=b))
            assert np.all(data.width[a,i,t]==data.width[b,j,t])
            cutoff=data.width[a,i,t]/2+offset
            assert np.all((abs(ea)>=cutoff)&(abs(eb)<cutoff))
            assert np.all(abs(wrap(data.paddle[a,i,t]-data.paddle[b,j,t]))<=h+1e-10)
            if offset==0:assert np.all((data.hit[a,i,t]==0)&(data.hit[b,j,t]==1))
            if offset<0:assert np.all((data.hit[a,i,t]==1)&(data.hit[b,j,t]==1))
            if offset>0:assert np.all((data.hit[a,i,t]==0)&(data.hit[b,j,t]==0))
            w=c["intercept_weights"]
            mx=0.
            for k,lag in zip(OUTCOMES,(2,1,-1,0)):
                if k=="prior_move":
                    ya=projection(wrap(data.paddle[a,i,t]-data.paddle[a,i,t-1]),side)
                    yb=projection(wrap(data.paddle[b,j,t]-data.paddle[b,j,t-1]),side)
                else:
                    ya=projection(wrap(data.paddle[a,i,t+lag]-source),side)
                    yb=projection(wrap(data.paddle[b,j,t+lag]-source),side)
                mx=max(mx,float(max(abs((ya-yb)-c[k]))))
                expected=controls[name]["effects"][k]["estimate"]
                assert abs(np.sum(w*(ya-yb))-expected)<1e-8
            assert mx<1e-10
            # Inject arbitrary nuisance slopes, additive participant effects, and one 4° step.
            # Edge intercept must still recover exactly on the observed sparse network.
            alpha=5.*np.sin(np.arange(len(data.ids)))
            y=4.+.6*c["outside_distance"]-.2*c["inside_distance"]+alpha[a]-alpha[b]
            assert abs(np.sum(w*y)-4)<1e-8
            checks[f"{env}/{name}"]=dict(pairs=len(w),outcome_replay_max_abs_error=mx,
                                          injected_effect=4.,recovered_injected_effect=float(np.sum(w*y)),
                                          verified_shared_full_beams=True,verified_actual_outcomes=True)
    (HERE/"checks.json").write_text(json.dumps(checks,indent=1)+"\n")


if __name__=="__main__":
    main()
