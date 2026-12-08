"""Post-primary response-history and richer-readout challenges."""
from collections import Counter
from functools import lru_cache
from evaluate import ARMS, AMPLITUDES, BAYES, FOLDS, HERE, directions, engine, history, json, native, np
from report import stats
from core import rule
from models.tolerance_zone import evaluate as tz


def main():
    data=engine.load_data()
    study=json.loads((HERE/"results.json").read_text())["subjects"]
    rich=json.loads((BAYES/"test_models/action_memory/results.json").read_text())["subjects"]
    with np.load(HERE/"heldout.npz") as trial:
        primary={k:trial[k] for k in ("confirmation","immediate","ordinary","cue_off","motor_conflict")}
    names=("motor_anchor","rich_ordinary","rich_confirmation","rich_immediate","rich_immediate_common")
    held={k:np.full((30,15,99),np.nan) for k in names}
    records=[]
    maxdiff=0.
    for i,(row,rrow) in enumerate(zip(study,rich)):
        assert data.ids[i]==row["subject"]==rrow["subject"]
        obs,paddle=data.obs[i],data.paddle[i]
        subset=engine.Data([data.ids[i]],*(v[i:i+1] for v in (data.obs,data.paddle,data.width,data.hit)))
        trials=rule.Trials(subset)
        @lru_cache(None)
        def ref(sd):
            aim=history(obs,sd,np.ones_like(obs))
            return (aim,*directions(obs,paddle,aim))
        @lru_cache(None)
        def anchor(sd,rho,gain):
            aim,_,c,_,_=ref(sd)
            state=np.clip(c,-15,15).copy()
            for t in range(1,state.shape[1]):
                state[:,t]=(1-rho)*state[:,t]+rho*state[:,t-1]
            shifted=(aim+gain*state)%360
            train,pars=np.empty(5),np.empty((5,3))
            native().paper_fits(obs,paddle,shifted,*obs.shape,train,pars)
            return shifted,train,pars
        @lru_cache(None)
        def rich_model(sd,arm,a):
            aim,gates,*_=ref(sd)
            if a:
                aim=history(obs,sd,np.exp2(a*gates["confirmation"]),arm=="immediate")
            delta=engine.circ_diff(aim[None,:,:-1],subset.paddle[:,:,:-1])
            inside=np.sign(delta)*np.minimum(abs(delta),trials.half)
            outside=delta-inside
            return rule.Rule(*tz.gate(trials),*tz.aim(trials,inside,outside),tz.AIM_STARTS,execution="minimum")
        fits=[]
        for f,(l,r) in enumerate(zip(row["folds"],rrow["control"])):
            test=np.flatnonzero(FOLDS==f)
            assert l["test_blocks"]==r["test_blocks"]==test.tolist()
            b=l["models"]["ordinary"]
            pick=(b["train_ll"],b["noise_sd"],0.,0.,b["params"])
            for sd in dict.fromkeys((10.,30.,b["noise_sd"])):
                for rho in (0.,.5,.8):
                    for g in (.25,.5,1.):
                        _,ll,pars=anchor(sd,rho,g)
                        if ll[f]>pick[0]+1e-7:
                            pick=(ll[f],sd,rho,g,pars[f].tolist())
            ll,sd,rho,g,pars=pick
            aim=anchor(sd,rho,g)[0] if g else ref(sd)[0]
            held["motor_anchor"][i,test]=[engine.block_log_likelihood(obs[j],paddle[j],aim[j],pars) for j in test]
            rr=dict(motor_anchor=dict(sd=sd,rho=rho,gain=g,params=pars,train_ll=ll))
            tr=np.flatnonzero(FOLDS!=f)
            for name in names[1:]:
                arm="immediate" if "immediate" in name else "confirmation"
                agrid=(0.,) if name=="rich_ordinary" else (0.,*AMPLITUDES)
                if name=="rich_immediate_common":
                    agrid=(rr["rich_confirmation"]["a"],)
                sd=r["noise_sd"]
                theta=None
                best=-np.inf
                for a in agrid:
                    mod=rich_model(sd,arm,a)
                    theta=rule.inner(mod,[r["params"][key] for key in mod.names])
                    ll=rule.log_density(mod,theta,mod.rows(0,tr,trials)).sum()
                    if ll>best+1e-7:
                        best,selected=ll,a
                mod=rich_model(sd,arm,selected)
                vals=rule.log_density(mod,theta,mod.rows(0,test,trials)).reshape(3,99)
                held[name][i,test]=vals
                rr[name]=dict(a=selected,train_ll=best,sd=sd,heldout_nll=-float(vals.mean()))
                if name=="rich_ordinary":
                    maxdiff=max(maxdiff,abs(-vals.mean()-r["heldout_log_loss"]))
                    assert maxdiff<1e-8
            fits.append(rr)
        records.append(dict(subject=data.ids[i],folds=fits))
        anchor.cache_clear()
        ref.cache_clear()
        rich_model.cache_clear()
    assert all(np.isfinite(v).all() for v in held.values())
    masksets=dict(all=np.ones((30,15,99),bool),cue_off=primary["cue_off"],motor_conflict=primary["motor_conflict"])
    comparisons=(("confirmation","motor_anchor"),("motor_anchor","ordinary"),("rich_confirmation","rich_ordinary"),
                 ("rich_confirmation","rich_immediate"),("rich_confirmation","rich_immediate_common"))
    merged={**primary,**held}
    gains={name:{f"{a}_over_{b}":stats(np.where(mask,merged[a]-merged[b],0).sum((1,2))/mask.sum((1,2)))
                 for a,b in comparisons} for name,mask in masksets.items()}
    out=dict(n=44550,mean_nll={k:float(-v.mean()) for k,v in held.items()},gains=gains,subjects=records,
             max_archive_error=maxdiff)
    np.savez_compressed(HERE/"challenge_heldout.npz",subjects=data.ids,**held)
    (HERE/"challenge.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(out["mean_nll"])
    for name,x in gains["all"].items():
        print(name,x["mean"],x["ci95"],x["p_two_sided"])

if __name__=="__main__":
    main()
