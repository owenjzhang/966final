"""Test evidence weighting on top of the same training-fitted motor output anchor."""
from functools import lru_cache
from evaluate import AMPLITUDES, FOLDS, HERE, directions, engine, history, json, native, np
from report import stats


def main():
    rows=json.loads((HERE/"challenge.json").read_text())["subjects"]
    data=engine.load_data()
    with np.load(HERE/"challenge_heldout.npz") as a:
        anchor_log=a["motor_anchor"]
    names=("durable","immediate","immediate_common")
    logs={k:np.empty_like(anchor_log) for k in names}
    records=[]
    for i,r in enumerate(rows):
        assert r["subject"]==data.ids[i]
        obs,p=data.obs[i],data.paddle[i]
        @lru_cache(None)
        def inputs(sd,rho):
            aim=history(obs,sd,np.ones_like(obs))
            gates,c,*_=directions(obs,p,aim)
            z=np.clip(c,-15,15)
            for t in range(1,z.shape[1]):
                z[:,t]=(1-rho)*z[:,t]+rho*z[:,t-1]
            return aim,gates["confirmation"],z
        @lru_cache(None)
        def fit(sd,rho,g,mode,a):
            aim,gate,z=inputs(sd,rho)
            if a:
                aim=history(obs,sd,np.exp2(a*gate),mode=="immediate")
            aim=(aim+g*z)%360
            tr,pars=np.empty(5),np.empty((5,3))
            native().paper_fits(obs,p,aim,*obs.shape,tr,pars)
            return aim,tr,pars
        folds=[]
        for f,rr in enumerate(r["folds"]):
            original=rr["motor_anchor"]
            sd,rho,g=(original[k] for k in ("sd","rho","gain"))
            choices={}
            test=np.flatnonzero(FOLDS==f)
            for mode in names[:2]:
                best=(original["train_ll"],0.,original["params"])
                for a in AMPLITUDES:
                    _,ll,pars=fit(sd,rho,g,mode,a)
                    if ll[f]>best[0]+1e-7:
                        best=(ll[f],a,pars[f].tolist())
                choices[mode]=best
            choices["immediate_common"]=(None,*choices["durable"][1:])
            for mode,(ll,a,pars) in choices.items():
                label="immediate" if mode.startswith("immediate") else mode
                aim=fit(sd,rho,g,label,a)[0]
                logs[mode][i,test]=[engine.block_log_likelihood(obs[j],p[j],aim[j],pars) for j in test]
                if a==0 and mode!="immediate_common":
                    np.testing.assert_allclose(logs[mode][i,test],anchor_log[i,test],atol=1e-8)
            folds.append({k:dict(train_ll=ll,a=a,params=pars) for k,(ll,a,pars) in choices.items()})
        records.append(dict(subject=data.ids[i],folds=folds))
        fit.cache_clear()
        inputs.cache_clear()
    logs["motor_anchor"]=anchor_log
    out=dict(mean_nll={k:float(-v.mean()) for k,v in logs.items()},comparisons={
        f"{x}_over_{y}":stats((logs[x]-logs[y]).mean((1,2))) for x,y in
        (("durable","motor_anchor"),("immediate","motor_anchor"),("durable","immediate"),("durable","immediate_common"))},
        subjects=records)
    print(out["mean_nll"])
    for k,s in out["comparisons"].items():
        print(k,s["mean"],s["ci95"],s["p_two_sided"])
    np.savez_compressed(HERE/"conditional_heldout.npz",subjects=data.ids,**logs)
    (HERE/"conditional.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
