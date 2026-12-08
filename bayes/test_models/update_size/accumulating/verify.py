"""Replay archived scores, audit label timing, and exhaust the grid on fold zero."""
from evaluate import (HERE, c, GRID, NAMES, LAM, EMPTY, eligible, test_signals, trace, variants,
                      json, np, audit_trajectory)


def main():
    data,archive=c.inputs()
    saved=json.loads((HERE/"results.json").read_text())
    checked=0
    max_err=0.
    exhaustive={k:[] for k in NAMES}
    with np.load(HERE/"heldout.npz") as a:
        assert list(a["subjects"])==data.ids
        for s,p in enumerate(saved["subjects"]):
            obs,pad,w=data.obs[s],data.paddle[s],data.width[s]
            g=c.features(obs,pad,w)
            sg=np.zeros_like(g["sign"])
            d=c.circ(pad[:,1:-1],pad[:,:-2])
            u=c.circ(obs[:,1:-1],pad[:,:-2])
            e=c.circ(obs[:,1:-1],pad[:,1:-1])
            on_arc=(d*u>0)&(abs(d)<180-1e-9)&(abs(u)<180-1e-9)
            valid=on_arc&(abs(e)>=w[:,1:-1]/2)&(abs(abs(d)-abs(u))>1e-9)
            # The last unscored beam and action never enter these labels.
            expected=np.where(valid,np.sign(abs(d)-abs(u)),0)
            sg[:,2:]=expected[:,:-1]
            np.testing.assert_array_equal(sg,a["sign"][s])
            for j,f in enumerate(p["folds"]):
                idx=f["test_blocks"]
                assert idx==[j,j+5,j+10]
                for key,re in f["settings"].items():
                    np.testing.assert_allclose(re["heldout_nll"],-a[key][s,idx].mean(),atol=1e-12)
                _,hold=c.fold_masks(j)
                independent=audit_trajectory(obs[hold],pad[hold],a["target_candidate"][s,hold],archive[s]["folds"][j]["params"])
                max_err=max(max_err,float(abs(independent-a["candidate"][s,hold]).max()))
                checked+=1
            # A fixed 30-fold audit. Exhaust all 189 settings, independently of the screen.
            train,test=c.fold_masks(0)
            r=archive[s]["folds"][0]
            score=c.paper_scorer(obs,pad,r["params"])
            beta,_=variants(g)
            best={}
            for i in range(0,len(GRID),8):
                chunk=GRID[i:i+8]
                read=np.array([beta(st)[0] for st in chunk])
                store=np.array([beta(st)[1] for st in chunk])
                for mode in ("durable","policy"):
                    selected=[j for j,st in enumerate(chunk) if mode=="durable" or st[3]>=0]
                    if not selected:continue
                    aim=c.trajectory(obs[:,:-1],r["noise_sd"],read[selected],retained=store[selected] if mode=="policy" else None)
                    logs=score(aim)
                    for jj,j in enumerate(selected):
                        model=chunk[j]
                        val=logs[jj,train].mean()
                        for arm in NAMES:
                            if (arm=="policy")!=(mode=="policy") or not eligible(arm,model):continue
                            if arm not in best or val>best[arm][0]+1e-12:
                                best[arm]=(val,model,-logs[jj,test].mean())
            for arm,(val,st,loss) in best.items():
                used=p["folds"][0]["settings"][arm]
                exhaustive[arm].append(dict(participant=data.ids[s],exhaustive_train_gain=val+used["train_nll"],exhaustive_test_nll_change=loss-used["heldout_nll"],settings=st))
            print(f"Exhaustive fold check {s+1}/30",flush=True)
    assert checked==150 and max_err<1e-8
    report=dict(verified_folds=checked,predictive_terms_per_model=44550,max_scipy_error=max_err,synthetic=test_signals(),exhaustive_fold_zero={k:dict(folds=30,training_improvements=int(sum(p["exhaustive_train_gain"]>1e-10 for p in v)),max_training_gain=max(p["exhaustive_train_gain"] for p in v),max_abs_test_change=max(abs(p["exhaustive_test_nll_change"])for p in v)) for k,v in exhaustive.items()})
    (HERE/"checks.json").write_text(json.dumps(report,indent=1)+"\n")
    print(report["exhaustive_fold_zero"])

if __name__=="__main__":
    main()
