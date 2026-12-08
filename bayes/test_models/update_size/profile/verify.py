"""Replay held-out densities independently, including the first response triggered by each sign."""
import json
import run as r
import numpy as np

def main():
    data,archive=r.c.inputs()
    res=json.loads((r.HERE/"results.json").read_text())
    z=dict(np.load(r.HERE/"heldout.npz"))
    assert data.ids==list(z["subjects"])
    maxscore=maxtrain=triggered=0.;checked=0
    for s,per in enumerate(res["subjects"]):
        obs,pad=data.obs[s],data.paddle[s]
        kind=r.fixed.categories(r.c.features(obs,pad,data.width[s]))
        assert np.array_equal(z["kind"][s],kind)
        for f,fold in enumerate(per["folds"]):
            train,test=r.c.fold_masks(f)
            for name,p in fold["models"].items():
                q=p["q"];sd=p["sd"];theta=p["params"]
                tar=r.fixed.targets(obs,kind,sd,q,False)
                ll=r.c.paper_score(obs,pad,tar,theta)
                maxtrain=max(maxtrain,abs(float(ll[train].sum())-p["train_ll"]))
                for b in np.flatnonzero(test):
                    old=r.c.engine.block_log_likelihood(obs[b],pad[b],tar[b],theta)
                    maxscore=max(maxscore,float(abs(old-z[name][s,b]).max()))
                    if name in ("user","blind","free"):
                        for code in (2,3):
                            which=np.flatnonzero(kind[b]==code)
                            if not len(which):
                                continue
                            t=which[0]
                            power=r.fixed.exponents(q)[kind[b,:t+1]]
                            levels,cond=np.unique(power,return_inverse=True)
                            ind=r.c.engine.ideal_locations(obs[b,:t+1],cond.astype(np.uint8),r.c.engine.constant_noise(sd,levels))[-1]
                            triggered=max(triggered,abs(r.c.circ(ind,tar[b,t])));checked+=1
    assert maxscore<1e-7 and maxtrain<1e-6 and triggered<1e-10
    out=dict(responses_per_arm=44550,models=6,max_independent_response_score=float(maxscore),
             max_training_log_likelihood_error=float(maxtrain),checked_triggered_prefixes=checked,
             max_conditional_core_triggered_target_error=float(triggered))
    (r.HERE/"checks.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(out)
if __name__=="__main__":main()
