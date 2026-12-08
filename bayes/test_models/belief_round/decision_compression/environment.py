"""Action-independent latent-source jumps as an exploratory environmental rival."""
from functools import lru_cache
from evaluate import ARCH,BLOCK,CAL,ENVS,GRID,HERE,READOUTS,engine,json,np,rule,score,targets
from report import paired

def main():
    rows=json.loads((HERE/"results.json").read_text())["subjects"]
    data=engine.load_data()
    with np.load(HERE/"heldout.npz") as old:
        comp={k:old[k] for k in old.files if k.endswith(("ordinary_lp","durable_lp","centered_lp","fixed90_lp"))}
    dest={e+"_"+r:np.full((30,15,99),np.nan) for e in ENVS for r in READOUTS}
    results=[]
    for i,rec in enumerate(rows):
        d=engine.Data([data.ids[i]],*(v[i:i+1] for v in (data.obs,data.paddle,data.width,data.hit)))
        tr=rule.Trials(d)
        @lru_cache(None)
        def at(lo,hi,a):
            return targets(data.obs[i],data.paddle[i],data.width[i],lo,hi,a,0,3)[:2]
        rr=[]
        for f in rec["folds"]:
            lo,hi=f["sd"]
            env=f["env"]
            test=BLOCK[BLOCK%5==f["fold"]]
            train=BLOCK[BLOCK%5!=f["fold"]]
            fs={}
            for j,readout in enumerate(READOUTS):
                best=-np.inf
                for a in sorted((*GRID,.001,.003)):
                    aim=at(lo,hi,a)[j]
                    lp=score(tr,d,aim,f["params"])
                    obj=lp[train].sum()
                    if obj>best+1e-8:
                        selected,best,pred=a,obj,lp[test]
                key=env+"_"+readout
                dest[key][i,test]=pred
                fs[readout]=dict(h=selected,train_loglik=best,test_nll=-float(pred.mean()))
            rr.append(dict(env=env,fold=f["fold"],test=test.tolist(),models=fs))
        at.cache_clear()
        results.append(dict(subject=data.ids[i],folds=rr))
    summary={}
    for k,lp in dest.items():
        assert np.isfinite(lp).all()
        summary[k]=dict(heldout_nll=-float(lp.mean()),gain_over={arm:paired(lp-comp[k+"_"+arm+"_lp"],True)
                     for arm in ("ordinary","durable","centered","fixed90")})
        print(k,summary[k]["heldout_nll"],summary[k]["gain_over"]["durable"]["mean"])
    (HERE/"environment.json").write_text(json.dumps(dict(summary=summary,subjects=results),indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"environment_heldout.npz",subjects=data.ids,**dest)
if __name__=="__main__":
    main()
