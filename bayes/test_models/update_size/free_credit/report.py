from run import ARMS,BUILD,HERE,c,inputs,json,np
from scipy.stats import t as student

def paired(x,mask=True):
    m=np.broadcast_to(mask,x.shape);count=m.sum((1,2))
    val=np.divide(np.where(m,x,0.).sum((1,2)),count,out=np.full(len(x),np.nan),where=count>0)
    v=val[np.isfinite(val)];n=len(v)
    mean=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    h=student.ppf(.975,n-1)*se if n>1 else 0.
    return dict(mean=mean,se=se,ci95=[mean-h,mean+h],p=float(2*student.sf(abs(mean/se),n-1)) if se else 1.,
                people=n,n_trials=int(count.sum()),better=int((v>1e-10).sum()),worse=int((v< -1e-10).sum()),
                tied=int((abs(v)<=1e-10).sum()),participant_gains=[float(z) if np.isfinite(z) else None for z in val])

def summarize():
    d,archive,sign,q=inputs()
    a={k:np.empty_like(q) for name in ARMS for k in (name,name+"_power")}
    rows=[]
    err=0.
    for f in range(5):
        _,te=c.fold_masks(f)
        row=json.loads((BUILD/f"fold-{f}.json").read_text())
        rows.append(row)
        with np.load(BUILD/f"fold-{f}.npz") as z:
            for k in a:
                a[k][:,te]=z[k]
        for i in range(30):
            err=max(err,abs(-a["neutral"][i,te].mean()-archive[i]["folds"][f]["heldout_log_loss"]))
    assert err<1e-8 and all(x.shape==(30,15,99) and np.isfinite(x).all() for x in a.values())
    pairs=(("credit","pooled"),("credit","neutral"),("credit","raw"),("raw","raw_pooled"),("raw","neutral"),
           ("pooled","neutral"),("credit","q_weighted"),("credit","readout"),("credit","frozen_readout"))
    comparisons={x+"_over_"+y:paired(a[x]-a[y]) for x,y in pairs}
    off=np.zeros_like(q,bool)
    off[:,:,1:]=(sign[:,:,:-1]!=0)&(q[:,:,:-1]>.5)&(sign[:,:,1:]==0)
    cells={}
    for scode,sname in ((1,"over"),(-1,"under")):
        for cname,wmask in (("high",q>=.75),("low",q<.75),("all",True)):
            m=(sign==scode)&wmask
            label=sname+"_"+cname
            rec=dict(n=int(m.sum()),mean_q=float(q[m].mean()),effects={})
            for name in ("credit","pooled","raw","q_weighted","readout"):
                v=a[name+"_power"][m]
                rec["effects"][name]=dict(arithmetic_mean=float(v.mean()),geometric_mean=float(np.exp(np.log(v).mean())),
                                          median=float(np.median(v)),q10_q90=np.quantile(v,[.1,.9]).tolist())
            rec["credit_over_pooled"]=paired(a["credit"]-a["pooled"],m)
            cells[label]=rec
    effective=dict(off_cue_carryover=paired(a["credit"]-a["frozen_readout"],off),cells=cells)
    first=np.arange(99)<2
    for name in ARMS:
        np.testing.assert_allclose(a[name][:,:,first],a["neutral"][:,:,first],atol=1e-12)
    summary=dict(heldout_nll={k:-float(a[k].mean()) for k in ARMS},gains=comparisons,**effective,baseline_maxerr=err)
    (HERE/"population_results.json").write_text(json.dumps(dict(summary=summary,folds=rows),indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"population_heldout.npz",subjects=d.ids,sign=sign,q=q,**a)
    print(summary["heldout_nll"])
    for k,v in comparisons.items():
        print(k,v["mean"],v["ci95"],v["p"])
