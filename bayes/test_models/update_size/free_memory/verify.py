"""Independent participant alignment, event-count, nesting and distribution checks."""
import json
import csv
import numpy as np
from scipy.special import erf
from scipy.stats import vonmises
from pooled import HERE,ARMS,c,paired
from verify_pooled import convolution


def main():
    data,archive=c.inputs()
    signs=c.features(data.obs,data.paddle,data.width)["sign"]
    results=json.loads((HERE/"results.json").read_text())
    max_ll=max_beta=max_null=worst_nest=0.
    checked=0
    with (HERE/"participants.csv").open() as f:
        table=list(csv.DictReader(f))
    with np.load(HERE/"heldout.npz") as a:
        assert list(a["subjects"])==[p["subject"]for p in results["subjects"]]==[r["subject"]for r in table]==data.ids
        for s,p in enumerate(results["subjects"]):
            assert int(table[s]["n_over"])==(signs[s]>0).sum()
            assert int(table[s]["n_under"])==(signs[s]<0).sum()
            for f,item in enumerate(p["folds"]):
                train,held=c.fold_masks(f)
                assert item["test_blocks"]==np.flatnonzero(held).tolist()
                assert item["train_over"]==int((signs[s,train]>0).sum()) and item["train_under"]==int((signs[s,train]<0).sum())
                allfits=item["fits"]
                worst_nest=max(worst_nest,allfits["dynamic"]["train_nll"]-min(allfits["one_trial"]["train_nll"],allfits["blind"]["train_nll"]))
                for arm in (*ARMS,"frozen_no_memory"):
                    pars=allfits["dynamic" if arm=="frozen_no_memory" else arm]
                    rho=0. if arm=="frozen_no_memory" else pars["rho"]
                    beta=convolution(signs[s,held],pars["A"],pars["B"],rho)
                    if arm=="dynamic":
                        max_beta=max(max_beta,float(abs(beta-a["exponent"][s,held]).max()))
                        if item["train_over"]==0:assert pars["A"]==1.
                        if item["train_under"]==0:assert pars["B"]==1.
                    if arm=="blind":assert pars["A"]==pars["B"]
                    if arm=="one_trial":assert pars["rho"]==0.
                    if arm=="unity":assert pars["A"]==pars["B"]==1.
                    r=archive[s]["folds"][f]; pp=r["params"]
                    obs,pad=data.obs[s,held],data.paddle[s,held]
                    target=c.trajectory(obs[:,:-1],r["noise_sd"],beta)
                    gate=(1-pp["p_stay_lapse"])*erf(abs(c.circ(obs[:,:-1],pad[:,:-1]))/(np.sqrt(2)*pp["sigma_resp"]))/erf(180/(np.sqrt(2)*pp["sigma_resp"]))
                    with np.errstate(divide="ignore"):
                        stay=np.log1p(-gate)+vonmises.logpdf(np.deg2rad(pad[:,1:]-pad[:,:-1]),3283.)
                        move=np.log(gate)+vonmises.logpdf(np.deg2rad(pad[:,1:]-target),c.move_kappa(pp["move_sd_deg"]))
                    oracle=np.logaddexp(stay,move)+np.log(np.pi/180)
                    max_ll=max(max_ll,float(abs(oracle-a[arm][s,held]).max()))
                    if arm=="unity":max_null=max(max_null,abs(-oracle.mean()-r["heldout_log_loss"]))
                    checked+=oracle.size
        for k,v in results["summary"]["gain"].items():
            p,q=k.split("_over_")
            out=paired((a[p]-a[q]).mean(axis=(1,2)))
            np.testing.assert_allclose(v["ci95"],out["ci95"])
    assert max_ll<1e-8 and max_beta<1e-9 and max_null<1e-10 and worst_nest<1e-9
    checks=dict(individual_folds=150,verified_likelihoods=checked,max_log_density_discrepancy=max_ll,max_exponent_discrepancy=max_beta,max_null_archive_fold_error=max_null,
                worst_nested_train_nll_excess=worst_nest)
    (HERE/"checks.json").write_text(json.dumps(checks,indent=1)+"\n")
    print(checks)
if __name__=="__main__":
    main()
