"""Independently score every participant's selected powers and held-out HMM forecasts."""
import json
import importlib.util
import numpy as np
import evaluate as m
spec=importlib.util.spec_from_file_location("independent_rich",m.HERE.parent/"verify.py")
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)

def main():
    res=json.loads((m.HERE/"results.json").read_text());z=dict(np.load(m.HERE/"heldout.npz"))
    d=m.group.data()[0]
    assert list(z["subjects"])==d.ids
    er=te=prefix=0.;checked=0
    for s,p in enumerate(res["subjects"]):
        assert d.ids[s]==p["subject"]
        for f,fit in enumerate(p["folds"]):
            mods={"neutral":(0.,0.),"shared":(fit["logC"],fit["logC"]),"free":(fit["logA_used"],fit["logB_used"])}
            train=m.context(s,f,True); ctx=m.context(s,f,False)
            for k,(x,y) in mods.items():
                te=max(te,abs(m.scores(train,x,y)-fit["train_"+k]))
                for idx,sd,obs,sign,dec in ctx:
                    power=np.where(sign>0,2.**x,np.where(sign<0,2.**y,1.))
                    aim=m.r.c.trajectory(obs,sd,power);log=v.replay(dec,aim)
                    er=max(er,float(abs(log-z[k][s,idx]).max()))
                    for code in (-1,1):
                        q=np.flatnonzero(sign[0]==code)
                        if len(q):
                            t=q[0];levels,cond=np.unique(power[0,:t+1],return_inverse=True)
                            orig=m.r.engine.ideal_locations(obs[0,:t+1],cond.astype(np.uint8),m.r.engine.constant_noise(sd,levels))[-1]
                            prefix=max(prefix,float(abs(m.r.D(orig,aim[0,t]))))
                            checked+=1
            assert fit["train_free"]>=fit["train_shared"]-1e-7 and fit["train_shared"]>=fit["train_neutral"]-1e-7
    assert max(er,te,prefix)<1e-7
    out=dict(subjects=30,distinct_folds=150,forecasts_per_arm=44550,independent_max_density_error=er,
             maximum_training_log_likelihood_error=te,checked_prefixes=checked,maximum_prefix_target_degrees=prefix)
    (m.HERE/"checks.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n");print(out)
if __name__=="__main__":main()
