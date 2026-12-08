"""Replay every binary score and check the chronology and circular filter."""
from evaluate import *

def main():
    d=engine.load_data()
    sample=(d.obs[0,:2,:16],d.paddle[0,:2,:16],d.width[0,:2,:16],1-d.hit[0,:2,:16])
    rec=run_filter(*sample,15,.05,4,True)
    fine=run_filter(*sample,15,.05,4,True,bins=360)
    resolution=np.max(np.abs(rec-fine),axis=(1,2))
    np.testing.assert_allclose(resolution,0,atol=1e-6)
    rotated=run_filter(sample[0]+30,sample[1]+30,*sample[2:],15,.05,4,True)
    np.testing.assert_allclose(rotated[[0,2,3]],rec[[0,2,3]],atol=1e-8)
    np.testing.assert_allclose(diff(rotated[1],rec[1]),30,atol=1e-8)
    np.testing.assert_allclose(run_filter(*sample,15,.05,1,True),
                               run_filter(*sample,15,.05,1,False),atol=1e-10)
    flip=sample[-1].copy()
    flip[:,6]=1-flip[:,6]
    persistent_changes=[]
    for durable in (False,True):
        a=run_filter(*sample,15,.05,4,durable)
        b=run_filter(*sample[:-1],flip,15,.05,4,durable)
        np.testing.assert_array_equal(a[...,:6],b[...,:6])
        delta=np.abs(a-b)
        assert delta[0,:,6].max()>0.01
        if not durable:
            np.testing.assert_array_equal(a[...,7:],b[...,7:])
        else:
            persistent_changes=[delta[k,:,7:].max() for k in (0,1)]
            assert min(persistent_changes)>0.01
    archive=np.load(HERE/"heldout.npz")
    recs=json.loads((HERE/"results.json").read_text())
    F=all_filters(d)
    all_width=archive["wide"].astype(float)
    all_dir=archive["clockwise"].astype(float)
    assert archive["subjects"].tolist()==d.ids
    np.testing.assert_array_equal(archive["wide"],d.width[:,:,1:]>90)
    for a in ("neutral","transient","recurrent"):
        for tag in (a,"direction_"+a):
            assert np.isfinite(archive[tag]).all() and (archive[tag]<=0).all()
    maxim=0.
    frozen_dir=np.zeros_like(all_dir)
    frozen_width=np.zeros_like(all_width)
    for i,subj in enumerate(recs["subjects"]):
        base=base_width(d,i)
        for f,fold in enumerate(subj["folds"]):
            test=FOLDS==f
            assert fold["test_blocks"]==np.flatnonzero(test).tolist()
            for a,r in fold["arms"].items():
                p=tuple(r["setting"])
                common=shared_width(base,F[(*p[:2],1,False)][:,i])
                for setting,is_ablated in [(p,False),((*p[:3],False),True)]:
                    X=width_design(common,F[setting][:,i])
                    D=dir_design(d,i,F[setting][:,i])
                    wll=log_scores(X[test],all_width[i,test],r["width_coeff"])
                    dll=log_scores(D[test],all_dir[i,test],fold["direction_coeff"])
                    if not is_ablated:
                        maxim=max(maxim,np.max(np.abs(wll-archive[a][i,test])),
                                  np.max(np.abs(dll-archive["direction_"+a][i,test])))
                    elif a=="recurrent":
                        frozen_width[i,test]=wll
                        frozen_dir[i,test]=dll
    assert maxim<5e-8
    diagnostics=dict(width=paired(archive["recurrent"]-frozen_width,np.ones_like(all_width,dtype=bool)),
                     direction=paired(archive["direction_recurrent"]-frozen_dir,archive["eligible"]))
    checks=dict(max_replay_error=maxim,refined_grid_max_error=resolution.tolist(),
                max_synthetic_later_change_deg=persistent_changes,neutral_off_equivalence=True,
                rotation_equivariance=True,causal_flip=True,
                score_sign_and_finiteness=True,heldout_blocks_partition=True,
                exploratory_frozen_ablation=diagnostics)
    np.savez_compressed(HERE/"frozen_heldout.npz",width=frozen_width,direction=frozen_dir)
    (HERE/"checks.json").write_text(json.dumps(checks,indent=1,allow_nan=False)+"\n")
    print(checks)
if __name__=="__main__":
    main()
