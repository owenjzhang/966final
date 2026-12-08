from collections import Counter
from evaluate import ARMS, BUILD, ENVS, GRID, HERE, READOUTS, engine, json, np
from scipy.stats import t as student


def paired(delta,mask):
    mask=np.broadcast_to(mask,delta.shape)
    count=mask.sum((1,2))
    val=np.divide(np.where(mask,delta,0).sum((1,2)),count,out=np.full(len(count),np.nan),where=count>0)
    x=val[np.isfinite(val)]
    se=float(x.std(ddof=1)/np.sqrt(len(x)))
    mean=float(x.mean())
    q=student.ppf(.975,len(x)-1)
    return dict(mean=mean,se=se,ci95=[mean-q*se,mean+q*se],p=float(2*student.sf(abs(mean/se),len(x)-1)) if se else 1.,
                better=int((x>1e-10).sum()),worse=int((x< -1e-10).sum()),ties=int((abs(x)<=1e-10).sum()),
                n_subjects=len(x),trials=int(count.sum()),participant_gain=[float(y) if np.isfinite(y) else None for y in val])

def resolution(x,y,mask):
    v=abs(engine.circ_diff(x,y))[np.broadcast_to(mask,x.shape)]
    return dict(n=len(v),mean_deg=float(v.mean()),median_deg=float(np.median(v)),p90=float(np.percentile(v,90)),
                max_deg=float(v.max()),at_least_one_deg=float((v>=1.-1e-8).mean()),tied=float((v<1e-8).mean()))

def aggregate(data):
    rows=[json.loads((BUILD/f"{i:02}.json").read_text()) for i in range(30)]
    assert [r["subject"] for r in rows]==data.ids
    ff=[np.load(BUILD/f"{i:02}.npz") for i in range(30)]
    a={k:np.stack([v[k] for v in ff]) for k in ff[0].files}
    for v in ff:
        v.close()
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in a.values())
    mask=np.ones((30,15,99),bool)
    later=np.arange(99)>0
    moved=np.zeros_like(mask)
    moved[:,:,1:]=abs(engine.circ_diff(data.paddle[:,:,1:99],data.paddle[:,:,:98]))>1e-9
    wid=data.width[:,:,:99]
    by={"all":mask,"later":later,"first":~later,"after_move":moved&later,"after_stay":~moved&later,
        "wide":np.isclose(wid,120),"narrow":np.isclose(wid,60)}
    result={}
    for env in ENVS:
        for readout in READOUTS:
            prefix=env+"_"+readout+"_"
            get=lambda key:a[prefix+key]
            arms=("ordinary",*ARMS,"frozen_immediate","last_only")
            full={arm:float(-get(arm+"_lp").mean()) for arm in arms}
            def diff(x,y,m):
                return paired(get(x+"_lp")-get(y+"_lp"),m)
            gains={k:diff("durable",k,mask) for k in arms if k!="durable"}
            gains["immediate_over_ordinary"]=diff("immediate","ordinary",mask)
            windows={key:{riv:diff("durable",riv,m) for riv in ("ordinary","immediate","fixed90","frozen_immediate")}
                     for key,m in by.items() if key!="all"}
            maxfirst=float(abs(engine.circ_diff(get("durable_aim")[:,:,0],get("frozen_immediate_aim")[:,:,0])).max())
            assert maxfirst<1e-8
            pairs=(("durable_aim","ordinary_aim"),("durable_aim","frozen_immediate_aim"),
                   ("last_only_aim","frozen_immediate_aim"),("durable_35_aim","immediate_35_aim"),
                   ("last_only_35_aim","immediate_35_aim"),("durable_aim","fixed90_aim"))
            res={x+"_vs_"+y:resolution(get(x),get(y),later) for x,y in pairs}
            selected={k:dict(Counter(str(f["readouts"][readout][k]["strength"]) for r in rows for f in r["folds"]
                                     if f["env"]==env)) for k in ARMS}
            result[env+"_"+readout]=dict(heldout_nll=full,contrast=gains,subgroups=windows,
                target_resolution_after_first=res,train_selected_strength=selected,matched_first_max_deg=maxfirst)
    bundle=dict(summary=result,archive_max_error=max(r["archive_max"] for r in rows),
                circular_fallback_calls=sum(r["circular_fallback_calls"] for r in rows),subjects=rows)
    (HERE/"results.json").write_text(json.dumps(bundle,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**a)
    for k,s in result.items():
        t=s["contrast"]["immediate"]
        print(k,s["heldout_nll"],t["mean"],t["ci95"],t["p"])
