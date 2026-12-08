"""Aggregate individually trained forecasts and a descriptive 30-person parameter table."""
import csv
from run import ARMS,BUILD,HERE,c,inputs,json,np
from report import paired

def summarize():
    d,archive,sign,q=inputs()
    a={k:np.empty_like(q) for name in ARMS for k in (name,name+"_power")}
    rows=[];table=[];maxerr=0.
    for i,sid in enumerate(d.ids):
        records=[]
        for f in range(5):
            _,te=c.fold_masks(f)
            rec=json.loads((BUILD/f"person-{i:02}-fold-{f}.json").read_text())
            assert rec["subject"]==sid and rec["fitting_blocks"]==12
            assert rec["test"]==np.flatnonzero(te).tolist()
            records.append(rec)
            with np.load(BUILD/f"person-{i:02}-fold-{f}.npz") as z:
                for k in a:
                    a[k][i,te]=z[k][0]
            for name in ARMS:
                assert abs(a[name][i,te].mean()+rec["models"][name]["test_mean_nll"])<1e-10
            maxerr=max(maxerr,abs(-a["neutral"][i,te].mean()-archive[i]["folds"][f]["heldout_log_loss"]))
        full=json.loads((BUILD/f"person-{i:02}-fold-5.json").read_text())
        assert full["subject"]==sid and full["fitting_blocks"]==15 and full["test"]==[]
        rows.append(dict(subject=sid,folds=records,descriptive=full))
        fit=full["models"]["credit"];matched=full["models"]["pooled"]
        r=dict(participant=sid,A=fit["A"],B=fit["B"],C=matched["A"],raw_A=full["models"]["raw"]["A"],
               raw_B=full["models"]["raw"]["B"],A_min_fold=min(f["models"]["credit"]["A"] for f in records),
               A_max_fold=max(f["models"]["credit"]["A"] for f in records),
               B_min_fold=min(f["models"]["credit"]["B"] for f in records),B_max_fold=max(f["models"]["credit"]["B"] for f in records),
               heldout_nll=-float(a["credit"][i].mean()),heldout_gain_vs_C=float((a["credit"][i]-a["pooled"][i]).mean()))
        for label,s in (("over",1),("under",-1)):
            flags=fit["identification"][label]
            for k in ("n_label","n_informative","sum_squared_confidence","unidentified","endpoint_at_bound","weak_one_octave_slice"):
                r[label+"_"+k]=flags[k]
            for name,m in (("low",q[i]<.75),("high",q[i]>=.75)):
                z=a["credit_power"][i][(sign[i]==s)&m]
                r[label+"_"+name+"_effective_geomean"]=float(np.exp(np.log(z).mean())) if len(z) else None
        table.append(r)
    assert maxerr<1e-8 and all(np.isfinite(v).all() for v in a.values())
    for name in ARMS:
        np.testing.assert_allclose(a[name][:,:,:2],a["neutral"][:,:,:2],atol=1e-10)
    pairs=(("credit","pooled"),("credit","neutral"),("credit","raw"),("raw","raw_pooled"),("raw","neutral"),("pooled","neutral"),
           ("credit","q_weighted"),("credit","readout"),("credit","frozen_readout"))
    gains={x+"_over_"+y:paired(a[x]-a[y]) for x,y in pairs}
    cells={}
    for scode,sname in ((1,"over"),(-1,"under")):
        for cname,m in (("high",q>=.75),("low",q<.75),("all",True)):
            mask=(sign==scode)&m
            effects={}
            for k in ARMS:
                z=a[k+"_power"][mask]
                effects[k]=dict(arithmetic_mean=float(z.mean()),geomean=float(np.exp(np.log(z).mean())),
                                median=float(np.median(z)),q10_q90=np.quantile(z,[.1,.9]).tolist())
            cells[sname+"_"+cname]=dict(n=int(mask.sum()),mean_q=float(q[mask].mean()),effective_weights=effects,
                                        credit_over_pooled=paired(a["credit"]-a["pooled"],mask))
    off=np.zeros_like(sign,bool)
    off[:,:,1:]=(sign[:,:,:-1]!=0)&(q[:,:,:-1]>.5)&(sign[:,:,1:]==0)
    flags={}
    for label in ("over","under"):
        vv=[r["models"]["credit"]["identification"][label] for rec in rows for r in rec["folds"]]
        flags[label]={k:sum(z[k] for z in vv) for k in ("unidentified","endpoint_at_bound","weak_one_octave_slice")}
        flags[label]["fewer_than_five_informative"]=sum(z["n_informative"]<5 for z in vv)
    s=dict(n=44550,n_people=30,heldout_nll={k:-float(a[k].mean()) for k in ARMS},gains=gains,
           cue_off_credit_vs_frozen=paired(a["credit"]-a["frozen_readout"],off),
           diagnosticity=cells,training_flags=flags,baseline_maxerr=maxerr)
    with (HERE/"participants.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
    (HERE/"results.json").write_text(json.dumps(dict(summary=s,participants=rows),indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=d.ids,q=q,sign=sign,**a)
    print(s["heldout_nll"])
    for k,v in gains.items():print(k,v["mean"],v["ci95"],v["p"])
if __name__=="__main__":summarize()
