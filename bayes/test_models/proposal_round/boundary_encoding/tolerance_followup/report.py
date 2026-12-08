from evaluate import HERE, WORK, engine, np, json, ALPHAS

def gain(delta):
    from scipy.stats import t
    d = np.asarray(delta)
    n = len(d)
    se = float(d.std(ddof=1)/np.sqrt(n))
    mu = float(d.mean())
    margin = t.ppf(.975,n-1)*se
    return dict(n=n,mean=mu,se=se,ci95=[mu-margin,mu+margin],better=int((d>1e-10).sum()),
                worse=int((d < -1e-10).sum()),tied=int((abs(d)<=1e-10).sum()))

def aggregate():
    data = engine.load_data()
    rows = [json.loads((WORK/f"{i:02}.json").read_text()) for i in range(30)]
    assert data.ids == [r["subject"] for r in rows]
    archives = [np.load(WORK/f"{i:02}.npz") for i in range(30)]
    pack = {k:np.stack([p[k] for p in archives]) for k in archives[0].files}
    for p in archives:
        p.close()
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**pack)
    names = ("archived","durable","transient","transient_common","previous_only")
    def describe(mask):
        count=mask.sum(axis=(1,2))
        def difference(a,b):
            d = np.where(mask,pack[a]-pack[b],0.).sum(axis=(1,2))
            return gain(d[count>0]/count[count>0])
        pairs = (("durable","archived"),("transient","archived"),("durable","transient"),
                 ("durable","transient_common"),("previous_only","transient_common"))
        return dict(n=int(count.sum()),gains={a+"_over_"+b:difference(a,b) for a,b in pairs})
    caught = data.hit.astype(bool)[:,:,:-1]
    prior_catch=np.zeros_like(caught)
    prior_catch[:,:,1:]=caught[:,:,:-1]
    moved=abs(engine.circ_diff(data.paddle[:,:,1:],data.paddle[:,:,:-1]))>1e-9
    prior_move=np.zeros_like(moved)
    prior_move[:,:,1:]=moved[:,:,:-1]
    prior_miss=np.zeros_like(caught)
    prior_miss[:,:,1:]=~caught[:,:,:-1]
    first=np.zeros_like(caught)
    first[:,:,0]=True
    summary=dict(nll={k:-float(pack[k].mean()) for k in names},
                 overall=describe(np.ones_like(caught)), after_catch=describe(prior_catch),
                 after_catch_move=describe(prior_catch & prior_move),
                 after_catch_stay=describe(prior_catch & ~prior_move),after_miss=describe(prior_miss),
                 block_first=describe(first))
    summary["alpha_counts"]={m:{str(a):sum(f["models"][m]["alpha"]==a for r in rows for f in r["folds"])
                                for a in ALPHAS} for m in ("durable","transient")}
    summary["median_sd"]={m:float(np.median([f["models"][m]["noise_sd"] for r in rows for f in r["folds"]]))
                          for m in names[:3]}
    assert abs(summary["nll"]["archived"]-3.48538373699)<1e-10
    assert summary["overall"]["n"]==44550
    assert np.max(abs(pack["transient_common"][:,:,0]-pack["durable"][:,:,0]))<1e-9
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=rows),indent=1,allow_nan=False)+"\n")
    print(summary["nll"],summary["overall"])
