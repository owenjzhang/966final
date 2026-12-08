"""Post-primary sensitivity to the task's two documented noise levels."""
import evaluate as e

import json
import numpy as np
from core import engine, rule
from models.tolerance_zone import evaluate as tolerance


def fit_response(tr, data, ideal, train):
    delta=engine.circ_diff(ideal[None,:,:-1],data.paddle[:,:,:-1])
    inside=np.sign(delta)*np.minimum(abs(delta),tr.half)
    model=rule.Rule(*tolerance.gate(tr), *tolerance.aim(tr,inside,delta-inside),
                    tolerance.AIM_STARTS, execution="minimum")
    theta,ll=rule.fit(model,model.rows(0,train,tr))
    return dict(zip(model.names,map(float,rule.report(model,theta)))),float(ll)


def main():
    data=engine.load_data()
    out={f"{a}_{k}":np.full((30,15,99),np.nan) for a in e.ARMS for k in ("lp","target")}
    fits=[]
    for s,sid in enumerate(data.ids):
        d=engine.Data([sid], *(v[s:s+1] for v in (data.obs,data.paddle,data.width,data.hit)))
        tr=rule.Trials(d)
        c,h,b=(e.targets(d.obs[0],10.,30.,power) for power in (1,4,.25))
        ac=c.copy()
        ac[:,1]=h[:,1]
        ideals=dict(calibrated=c,sharp=h,action=ac,broad=b)
        folds=[]
        for f in range(5):
            train=e.BLOCKS[e.BLOCKS%5!=f]
            test=e.BLOCKS[e.BLOCKS%5==f]
            p,ll=fit_response(tr,d,c,train)
            folds.append(dict(test_blocks=test.tolist(),train_log_likelihood=ll,params=p))
            for arm,ideal in ideals.items():
                out[arm+"_lp"][s,test]=e.score(tr,d,ideal,p)[test]
                out[arm+"_target"][s,test]=ideal[test,:-1]
        fits.append(dict(participant=sid,folds=folds))
    np.testing.assert_array_equal(out["action_lp"][:,:,:2],out["sharp_lp"][:,:,:2])
    np.testing.assert_array_equal(out["action_lp"][:,:,2:],out["calibrated_lp"][:,:,2:])
    second=(np.arange(99)==1)
    later=np.isin(np.arange(99),[2,3,4,5])
    comparisons={}
    for arm,ref,window,mask in [("sharp","action","later",later),("sharp","calibrated","second",second),
                                ("broad","calibrated","later",later),("broad","calibrated","second",second)]:
        comparisons[f"{arm}_vs_{ref}_{window}"]=e.paired(out[ref+"_lp"]-out[arm+"_lp"],mask)
    sep=abs(engine.circ_diff(out["sharp_target"],out["action_target"]))[:,:,later]
    second_sep=abs(engine.circ_diff(out["sharp_target"],out["calibrated_target"]))[:,:,second]
    with np.load(e.HERE/"heldout.npz") as h:
        comparisons["calibrated_vs_fitted_all"]=e.paired(h["no_cue_calibrated_lp"]-out["calibrated_lp"])
    separation={k:dict(mean=float(v.mean()),median=float(np.median(v)),
                       fraction_at_least_one_degree=float((v>=1.-1e-8).mean()),
                       fraction_tie=float((v<1e-8).mean()))
                for k,v in (("later",sep),("second",second_sep))}
    result=dict(summary=comparisons,calibrated_mean_loss=float(-out["calibrated_lp"].mean()),
                separation=separation,subjects=fits)
    np.savez_compressed(e.HERE/"environment_heldout.npz",subjects=np.array(data.ids),**out)
    (e.HERE/"environment_results.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print([(k,x["mean"],x["sem"]) for k,x in comparisons.items()])
    print(separation)


if __name__=="__main__":
    main()
