"""Rebuild every sensory-noise candidate and its training likelihood, then verify selections."""
import sys
sys.dont_write_bytecode=True
import observer as o
import evaluate as e
from verify import direct
import json
import numpy as np

def main():
    report=json.loads((e.HERE/"observer_results.json").read_text())
    data,original=e.inputs()
    max_train=max_test=max_selected=0.
    n_train=n_test=0
    with np.load(e.HERE/"observer_heldout.npz") as held:
        for s,person in enumerate(report["subjects"]):
            assert person["subject"]==data.ids[s]
            obs,paddle=data.obs[s],data.paddle[s]
            aims={}
            for f,fold in enumerate(person["folds"]):
                params=original[s]["folds"][f]["params"]
                test=np.arange(15)%5==f
                candidates=fold["training_profile"]
                assert set(v["sd"] for v in candidates)==set((fold["archived_sd"],*o.GRID))
                best={a:(-np.inf,None,None) for a in o.ARMS}
                for v in candidates:
                    sd=v["sd"]
                    if sd not in aims:
                        aims[sd]=np.stack([e.engine.ideal_locations(z,h,e.engine.constant_noise(sd))
                                           for z,h in zip(obs,data.hit[s])])
                    rows=e.features(obs,paddle,aims[sd],params)
                    for a in o.ARMS:
                        params_x=np.array(v[a]["theta"])
                        tr=direct(rows[~test],params_x).sum()
                        max_train=max(max_train,abs(tr-v[a]["train_ll"]))
                        if tr>best[a][0]:
                            best[a]=tr,sd,params_x
                        n_train+=1
                for a in o.ARMS:
                    train,sd,x=best[a]
                    max_selected=max(max_selected,abs(train-fold[a]["train_ll"]))
                    # Ties can occur when candidate observers predict the same target.
                    sel=fold[a]["sd"]
                    x=np.array(fold[a]["theta"])
                    ll=direct(e.features(obs[test],paddle[test],aims[sel][test],params),x)
                    max_test=max(max_test,np.max(abs(ll-held[a][s,test])))
                    n_test+=ll.size
    assert max(max_train,max_test,max_selected)<1e-7
    checks={"training_candidate_fits_checked":n_train,"heldout_scores_checked":n_test,
            "max_training_sum_error":float(max_train),"max_abs_heldout_error":float(max_test),
            "max_selected_vs_highest_training_ll_error":float(max_selected)}
    e.save_json(e.HERE/"observer_checks.json",checks)
    print(checks)

if __name__=="__main__":
    main()
