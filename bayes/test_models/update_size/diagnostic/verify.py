"""Reconstruct every selected trajectory and scoring record from saved parameters."""
from evaluate import HERE, ARMS, log_beta, power
import credit
import common as c
import json
import numpy as np


def main():
    data,archive=c.inputs()
    result=json.loads((HERE/"results.json").read_text())
    max_density=max_q=max_area=0.
    archive_error=0.
    checked=0
    with np.load(HERE/"heldout.npz") as saved:
        assert saved["subjects"].tolist()==data.ids
        gains=(saved["candidate"]-saved["rival"]).mean((1,2))
        np.testing.assert_allclose(gains,result["summary"]["primary"]["participant_gains"],rtol=0,atol=1e-13)
        for s,sid in enumerate(data.ids):
            obs,paddle,width=(v[s] for v in (data.obs,data.paddle,data.width))
            g=c.features(obs,paddle,width)
            q=credit.probabilities(obs,paddle,g)
            check=credit.probabilities(obs[:1],paddle[:1],{k:v[:1] for k,v in g.items()},direct=True)
            max_q=max(max_q,abs(q[:1]-check).max())
            np.testing.assert_allclose(q,saved["q"][s],rtol=0,atol=1e-13)
            sign=g["sign"]
            np.testing.assert_array_equal(sign,saved["sign"][s])
            # Reverse the block order and verify that each restarts independently.
            perm=np.arange(len(obs))[::-1]
            reordered=credit.probabilities(obs[perm],paddle[perm],{k:v[perm] for k,v in g.items()})
            np.testing.assert_allclose(reordered,q[perm],atol=1e-13,rtol=0)
            assert np.all(~g["eligible"] | np.isclose(g["gap"],np.abs(g["error"]),atol=1e-9))
            conf=np.maximum(0.,2*q-1)
            cov=np.zeros(15,int)
            for f,fit in enumerate(result["subjects"][s]["folds"]):
                test=np.array(fit["test_blocks"])
                train=c.fold_masks(f)[0]
                fit0=archive[s]["folds"][f]
                np.testing.assert_array_equal(test,np.flatnonzero(~train))
                cov[test]+=1
                assert fit["noise_sd"]==fit0["noise_sd"] and fit["response"]==fit0["params"]
                common=log_beta(g,conf,[fit[k] for k in ("b_miss","b_edge","b_conf")])
                scorer=c.paper_scorer(obs[test],paddle[test],fit["response"])
                obs_eval=obs[test]
                for arm in ARMS:
                    k=fit["selected_k"][arm]
                    b=power(common+k*sign*(1. if arm=="categorical" else conf))
                    if arm=="neutral":
                        b=np.ones_like(b)
                    retained=power(common[test]) if arm=="transient" else None
                    ideal=c.trajectory(obs_eval,fit["noise_sd"],b[test],retained=retained)
                    lp=scorer(ideal)
                    max_density=max(max_density,abs(lp-saved[arm][s,test]).max())
                    checked+=lp.size
                    if arm=="neutral":
                        archive_error=max(archive_error,abs(fit0["heldout_log_loss"]+lp.mean()))
                # Integrate actual paper mixture for a synthetic response at
                # every 0.1 degrees. Change only the response, freeze its past.
                around=np.arange(3600)*.1
                obs_grid=np.broadcast_to(obs_eval[0,:2],(len(around),2))
                p_grid=np.column_stack((np.full(len(around),paddle[test[0],0]),around))
                aim_grid=np.full((len(around),1),48.2)
                area=np.exp(c.paper_score(obs_grid,p_grid,aim_grid,fit["response"])).sum()*.1
                max_area=max(max_area,abs(1-area))
            np.testing.assert_array_equal(cov,np.ones(15))
    assert max_density<1e-11 and max_q<1e-10 and max_area<1e-10 and archive_error<1e-8
    checks=dict(replayed_log_densities=checked,max_replay_error=float(max_density),
                independent_positive_matrix_real_cues=30*99,max_cue_difference=float(max_q),
                independent_mixture_integrals=150,max_normalization_error=float(max_area),
                maximum_neutral_archive_fold_discrepancy=float(archive_error))
    (HERE/"verification.json").write_text(json.dumps(checks,indent=1)+"\n")
    print(checks)


if __name__=="__main__":
    main()
