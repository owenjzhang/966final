"""Replay all held-out predictions and check independent timing and normalization."""
from evaluate import *
from scipy.special import i0e

def check():
    d,ar=c.inputs()
    rows=json.loads((HERE/"results.json").read_text())["subjects"]
    arch=np.load(HERE/"heldout.npz")
    cc,lc,rc,rl=histories(d.obs,d.paddle,d.width)
    assert np.array_equal(cc,arch["current"]) and np.array_equal(lc,arch["lag"])
    assert not cc[...,0].any() and not lc[...,:2].any()
    np.testing.assert_array_equal(lc[...,1:],cc[...,:-1])
    valid=cc!=0
    np.testing.assert_array_equal(np.sign(rc[valid]),np.sign(c.circ(d.obs[:,:,:-1],d.paddle[:,:,:-1]))[valid])
    exp=0.; baseline=0.; maxnest=0.
    for i,sub in enumerate(rows):
        obs,paddle=d.obs[i],d.paddle[i]
        for f,fold in enumerate(sub["folds"]):
            tr,te=c.fold_masks(f)
            assert fold["test_blocks"]==np.flatnonzero(te).tolist()==ar[i]["folds"][f]["test_blocks"]
            r=ar[i]["folds"][f]
            score=c.paper_scorer(obs[te],paddle[te],r["params"])
            fits=fold["models"]
            for name in MATRIX_NAMES:
                ablated=name.startswith("frozen_")
                record=fits["both_user" if ablated else name]
                pars=record["params"]
                b=beta(pars,cc[i,te],lc[i,te]); mem=None
                if ablated:
                    reduced=pars.copy(); reduced[3]=0.
                    blind=beta(reduced,cc[i,te],lc[i,te])
                    if name=="frozen_drop_lag": b=blind
                    else: mem=blind
                aim=c.trajectory(obs[te],fold["sd"],b,retained=mem)
                terms=score(aim+pars[4]*rc[i,te]+pars[5]*rl[i,te])
                exp=max(exp,float(np.max(np.abs(terms-arch[name][i,te]))))
                if not ablated:
                    assert abs(record["test_ll"]-terms.sum())<1e-7
            baseline=max(baseline,abs(-arch["ordinary"][i,te].mean()-r["heldout_log_loss"]))
            for large,small in [("both_free","both_user"),("both_free","both_reverse"),
               ("both_user","concurrent"),("both_reverse","concurrent"),("both_user","lag_user"),
               ("concurrent","unsigned_motor"),("unsigned_motor","unsigned_plain")]:
                maxnest=max(maxnest,fits[small]["train_objective"]-fits[large]["train_objective"])
    assert exp<1e-8 and baseline<1e-6 and maxnest<1e-8
    # The move 340 -> 60 crosses zero in the increasing direction; beam 15 is overshot.
    obs=np.array([302.,15.,105.,125.,130.,315.,44.])
    paddle=np.array([340.,60.,60.,60.,60.,60.,60.]); w=np.full(7,60.)
    s,l,_,_=histories(obs,paddle,w)
    assert s.tolist()==[0,1,0,0,0,0] and l.tolist()==[0,0,1,0,0,0]
    base=c.trajectory(obs[:-1],22,1)
    now=c.trajectory(obs[:-1],22,2.**s)
    later=c.trajectory(obs[:-1],22,2.**l)
    report=c.trajectory(obs[:-1],22,2.**l,retained=1.)
    assert abs(c.circ(now[0],base[0]))<1e-9 and abs(c.circ(now[1],base[1]))>.5
    assert np.max(abs(c.circ(later[:2],base[:2])))<1e-9 and abs(c.circ(later[2],base[2]))>.5
    assert np.max(abs(c.circ(report[3:],base[3:])))<1e-9
    assert max(abs(c.circ(later[3:],base[3:])))>.5
    future=obs.copy();future[4:]+=63
    s1,l1,_,_=histories(future,paddle,w)
    original=c.trajectory(obs[:-1],22,beta([0,0,1,1],s,l))
    new=c.trajectory(future[:-1],22,beta([0,0,1,1],s1,l1))
    assert max(abs(c.circ(original[:4],new[:4])))<1e-9
    antipode=c.geometry([0,180,280],[0,90,270],[60]*3)["sign"]
    assert bool((antipode==0).all())
    # Integrate each mixture member over a full 360-degree turn for shifted aims.
    x=np.linspace(0,360,72000,endpoint=False)
    err=0.
    for aim,k in [(232.,3283.),(315.1,9.),(145.7,125.)]:
        dens=np.exp(k*(np.cos(np.deg2rad(x-aim))-1))/(360*i0e(k))
        err=max(err,abs(360*dens.mean()-1))
    assert err<1e-10
    prev_l=np.zeros_like(lc)
    prev_l[...,1:]=lc[...,:-1]
    vanished=(prev_l!=0)&(lc==0)&(cc==0)
    delta=arch["both_user"]-arch["frozen_discard_lag"]
    action=c.circ(d.paddle[:,:,1:-1],d.paddle[:,:,:-2])
    moved=np.concatenate((np.zeros_like(action[:,:,:1],dtype=bool),abs(action)>2),axis=-1)
    check=dict(max_all_scores_replay=exp,max_archive_loss_error=baseline,max_nested_violation=maxnest,
               max_numerical_integral_error=err,synthetic_timing_prefix_and_wraparound=True,
               fixed_discard_on_first_clean_report=paired(delta,vanished),
               clean_after_move=paired(delta,vanished&moved),clean_after_stay=paired(delta,vanished&~moved))
    (HERE/"checks.json").write_text(json.dumps(check,indent=1,allow_nan=False)+"\n")
    print({k:v.get("gain",v) if isinstance(v,dict) else v for k,v in check.items()})
if __name__=="__main__":check()
