"""Replay each person's six trained equations against independent response scoring."""
import json
import numpy as np
import individual as ind
from evaluate import HERE, MODELS, c, arrays, design


def main():
    data,archive=c.inputs()
    res=json.loads((HERE/"individual_results.json").read_text())
    max_replay=max_density=max_neutral=0.
    n=0
    with np.load(HERE/"individual_heldout.npz") as saved:
        assert saved["subjects"].tolist()==data.ids
        for s,p in enumerate(res["subjects"]):
            assert p["subject"]==data.ids[s]
            cover=np.zeros(15,int)
            for fold in p["folds"]:
                f=fold["fold"]
                tr,te=c.fold_masks(f)
                block=np.flatnonzero(te)
                np.testing.assert_array_equal(fold["test_blocks"],block)
                cover[block]+=1
                ref=archive[s]["folds"][f]
                test=ind.cell_for(data,archive,s,f,block)
                training=ind.cell_for(data,archive,s,f,np.flatnonzero(tr))
                assert int((training["sign"]>0).sum())==fold["counts"]["over"]
                for model in (*MODELS,"neutral"):
                    specified=fold["models"].get(model,dict(theta=[0.]))
                    family=model if model!="neutral" else "shared"
                    theta=specified["theta"]
                    if model!="neutral":
                        ll=arrays([training],family,theta,c.trajectory)
                        assert abs(ll-specified["train_ll"])<1e-8
                    _,_,lp,b,aim=arrays([test],family,theta,c.trajectory,True)[0]
                    for key,target in ((model,lp),(model+"_beta",b),(model+"_aim",aim)):
                        max_replay=max(max_replay,abs(saved[key][s,block]-target).max())
                    for j,h in enumerate(block):
                        dest=np.r_[aim[j],aim[j,-1]]
                        parms=[ref["params"][k] for k in c.engine.PARAM_NAMES]
                        expected=c.engine.block_log_likelihood(data.obs[s,h],data.paddle[s,h],dest,parms)
                        max_density=max(max_density,abs(expected-lp[j]).max())
                    if model=="neutral":
                        max_neutral=max(max_neutral,abs(-lp.mean()-ref["heldout_log_loss"]))
                    n+=b.size
            assert np.all(cover==1)
        np.testing.assert_allclose((saved["fraction"]-saved["shared"]).mean((1,2)),
                                   res["contrasts"]["fraction_vs_shared"]["participant_gains"],atol=1e-13)
    assert max_replay<1e-12 and max_density<1e-8 and max_neutral<1e-8
    result=dict(individual_fit_count=150,individual_model_training_scores_replayed=150*len(MODELS),
                heldout_forecasts_replayed=n,maximum_replay_error=float(max_replay),
                maximum_independent_response_density_error=float(max_density),max_neutral_archive_fold_difference=float(max_neutral))
    (HERE/"individual_verification.json").write_text(json.dumps(result,indent=1)+"\n")
    print(result)


if __name__=="__main__":
    main()
