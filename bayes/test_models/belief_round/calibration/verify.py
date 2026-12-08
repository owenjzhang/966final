"""Verify saved targets, primary scores, and independent A2 reference densities."""
import json
import evaluate as e

import numpy as np
from core import reference, rule, engine


def main():
    data=engine.load_data()
    tr=rule.Trials(data)
    stays=tr.stay_rate(10)
    fractions=tr.recent_fraction(5)
    archived=json.loads((e.HERE/"results.json").read_text())
    stress=json.loads((e.HERE/"environment_results.json").read_text())
    max_lp=max_target=0.
    n_lp=n_targets=0
    with np.load(e.HERE/"heldout.npz") as primary,np.load(e.HERE/"environment_heldout.npz") as other:
        for arr in (primary,other):
            assert arr["subjects"].tolist()==data.ids
        for env in (*e.ENVIRONMENTS,"documented"):
            arr=other if env=="documented" else primary
            prefix="" if env=="documented" else env+"_"
            result=stress["summary"] if env=="documented" else archived["summary"][env]
            delta=(arr[prefix+"action_lp"]-arr[prefix+"sharp_lp"])[:,:,2:6]
            np.testing.assert_allclose(delta.mean(axis=(1,2)),result["sharp_vs_action_later"]["participant_deltas"],rtol=0,atol=1e-12)
            # Deterministic spread across every person and fold, early and late.
            target={k:arr[prefix+k+"_target"] for k in e.ARMS}
            lp={k:arr[prefix+k+"_lp"] for k in e.ARMS}
            for s,sid in enumerate(data.ids):
                for f in range(5):
                    rec=stress["subjects"][s]["folds"][f] if env=="documented" else next(
                        x for x in archived["subjects"][s]["fits"] if x["environment"]==env and x["fold"]==f)
                    test=np.array(rec["test_blocks"])
                    np.testing.assert_equal(test,np.arange(f,15,5))
                    b=test[s%3]
                    t=np.array([0,1,2,3,4,5,28,78])
                    obs=data.obs[s,b]
                    lo,hi=(10,30) if env=="documented" else (rec["low"],rec["high"])
                    p=rec["params"] if env=="documented" else rec["response_params"]
                    for arm,power in (("calibrated",1),("sharp",4),("broad",.25),("action",1)):
                        loc=e.targets(obs[None],lo,hi,power)[0,:-1]
                        if arm=="action":
                            loc[1]=e.targets(obs[None,:2],lo,hi,4)[0,1]
                        discrepancy=abs(engine.circ_diff(loc,target[arm][s,b]))
                        max_target=max(max_target,float(discrepancy.max()))
                        n_targets+=len(loc)
                        # Rebuild the observed gate and aim rows explicitly.
                        error=tr.error[s,b,t]
                        half=tr.half[s,b,t]
                        hit=tr.caught[s,b,t]
                        g=np.stack([hit,hit*abs(error)/half,hit*tr.moved_last[s,b,t],1-hit,
                                    stays[s,b,t]],axis=1)
                        direction=engine.circ_diff(loc[t],data.paddle[s,b,t])
                        inside=np.sign(direction)*np.minimum(abs(direction),half)
                        aim=np.stack([inside,direction-inside,
                                      (fractions[s,b,t]-.6)*inside],axis=1)
                        values=[p[k] for k in ("floor","slope","moved_last_time","after_miss","stay_rate",
                                "share_inside","share_outside","recent_gain","min_move_deg",
                                "move_sd_deg","wide_sd_deg","wide_share","distance_power")]
                        check=reference.rule_log_density(tr.move[s,b,t],g,aim,error,values)
                        max_lp=max(max_lp,float(abs(check-lp[arm][s,b,t]).max()))
                        n_lp+=len(t)
    assert max_target<1e-8 and max_lp<1e-8
    report=dict(targets_replayed=n_targets,max_target_replay_error_deg=max_target,
                independent_A2_log_densities=n_lp,max_reference_density_error=max_lp)
    (e.HERE/"verification.json").write_text(json.dumps(report,indent=1)+"\n")
    print(report)


if __name__=="__main__":
    main()
