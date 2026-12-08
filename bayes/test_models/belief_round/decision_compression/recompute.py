"""An intact observer plus one tagged interval retained by the reporting policy."""
from functools import lru_cache
from evaluate import BLOCK,ENVS,GRID,HERE,READOUTS,engine,json,np,rule,score,targets
from report import paired

def main():
    rows=json.loads((HERE/"results.json").read_text())["subjects"]
    data=engine.load_data()
    with np.load(HERE/"heldout.npz") as old:
        durable={env+"_"+r:old[env+"_"+r+"_durable_lp"] for env in ENVS for r in READOUTS}
    dest={k:np.full((30,15,99),np.nan) for k in durable}
    widths={k+"_"+s:np.zeros((30,15,99),bool) for k in durable for s in ("durable","current","one_tag","durable35","current35")}
    records=[]
    for i,rec in enumerate(rows):
        d=engine.Data([data.ids[i]],*(v[i:i+1] for v in (data.obs,data.paddle,data.width,data.hit)))
        tr=rule.Trials(d)
        @lru_cache(None)
        def at(lo,hi,a,mode):
            return targets(data.obs[i],data.paddle[i],data.width[i],lo,hi,a,mode,0,True)
        rr=[]
        for f in rec["folds"]:
            lo,hi=f["sd"]
            env=f["env"]
            test=BLOCK[BLOCK%5==f["fold"]]
            train=BLOCK[BLOCK%5!=f["fold"]]
            fs={}
            for j,r in enumerate(READOUTS):
                k=env+"_"+r
                best=-np.inf
                for a in GRID:
                    aim=at(lo,hi,a,2)[j]
                    lp=score(tr,d,aim,f["params"])
                    obj=lp[train].sum()
                    if obj>best+1e-8:
                        selected,best,pred=a,obj,lp[test]
                dest[k][i,test]=pred
                common=f["readouts"][r]["durable"]["strength"]
                for label,mode,a in (("durable",0,common),("current",1,common),("one_tag",2,common),
                                     ("durable35",0,.35),("current35",1,.35)):
                    widths[k+"_"+label][i,test]=at(lo,hi,a,mode)[2][test,:99]>90
                fs[r]=dict(strength=selected,train_ll=best,heldout_nll=-float(pred.mean()))
            rr.append(dict(env=env,fold=f["fold"],models=fs))
        records.append(dict(subject=data.ids[i],folds=rr))
        at.cache_clear()
    summary={}
    for k,lp in dest.items():
        assert np.isfinite(lp).all()
        w=widths
        diff={f"{x}_{y}":float((w[k+"_"+x][:,:,1:]!=w[k+"_"+y][:,:,1:]).mean()) for x,y in
              (("durable","current"),("one_tag","current"),("durable35","current35"))}
        summary[k]=dict(mean_nll=-float(lp.mean()),durable_over_recomputed=paired(durable[k]-lp,True),
                        width_disagreement_after_first=diff)
        print(k,summary[k]["mean_nll"],summary[k]["durable_over_recomputed"]["mean"],diff)
    np.savez_compressed(HERE/"recompute_heldout.npz",subjects=data.ids,**dest,**widths)
    (HERE/"recompute.json").write_text(json.dumps(dict(summary=summary,subjects=records),indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
