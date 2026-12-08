"""Combine persistent response states with two starting points for the same destination."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from evaluate import parent, components, filter_blocks, fit, paired, ARMS, ROOT
import numpy as np
from scipy.special import expit


def main():
    conditional = ROOT / "anchor_test"
    fold_fits = json.loads((ROOT/"followup_results.json").read_text())["subjects"]
    anchors = json.loads((conditional/"rich_results.json").read_text())["subjects"]
    static = np.load(conditional/"rich_heldout.npz")
    dynamic = np.load(HERE.parent/"heldout.npz")
    ids = [p["subject"] for p in fold_fits]
    for other in (static["subjects"],dynamic["subjects"],[p["subject"] for p in anchors]):
        np.testing.assert_array_equal(ids,other)
    refs = {"beam_persistent":dynamic["scaled_beam_persistent_split"], "a2":dynamic["a2"],
            "paper":dynamic["paper"]}
    mask = static["separation_gt15"]
    values = dict(refs)
    for name in ("paddle","previous_estimate"):
        values[name+"_static"] = static[name]
        values[name+"_persistent"] = np.full_like(static[name],np.nan)
    records = []
    replay = 0.
    for s,p in enumerate(fold_fits):
        cache = {}
        for f,r in enumerate(p["folds"]):
            test = parent.BLOCK==f
            assert r["test_blocks"]==np.flatnonzero(test).tolist()
            sd = r["noise_sd"]
            if sd not in cache:
                cache[sd] = parent.features(s,sd)[:2]
            rows,prior = cache[sd]
            assert np.all(prior[:,0]==0)
            np.testing.assert_array_equal(mask[s,test],abs(prior[test])>15)
            theta = np.array(r["theta"])
            base = theta[13] if theta[13]>-25 else -np.inf
            rec = dict(subject=ids[s],fold=f,test_blocks=r["test_blocks"],models={})
            for name,origin in (("paddle",0.),("previous_estimate",prior)):
                gain = anchors[s]["folds"][f][name]["gain"]
                target = origin+gain*parent.engine.circ_diff(rows[...,11],origin)
                # The scaled-beam emission uses only row 9 for its special center.
                # Supply the desired center and fix its multiplier to one.
                synthetic = rows.copy()
                synthetic[...,9] = target
                pars = theta.copy()
                pars[15] = 1.
                pack = components(synthetic,pars,"scaled_beam")[0]
                fixed = filter_blocks(pack,base,np.zeros(3))[2]
                err = abs(fixed[test]-static[name][s,test]).max()
                replay = max(replay,float(err))
                assert err<1e-8
                coefs = {}
                for arm,(persist,split) in ARMS.items():
                    starts = [z for trained,z in coefs.items() if (persist or not ARMS[trained][0])
                              and (split or not ARMS[trained][1])]
                    if np.isfinite(base):
                        obj,x,status = fit(pack[~test],base,persist,split,starts)
                    else:
                        x,status = np.zeros(3),"structural zero"
                        obj = -fixed[~test].sum()
                    coefs[arm] = x
                _,_,logs,q = filter_blocks(pack[test],base,x)
                np.testing.assert_allclose(q[:,0],expit(base+x[0]),atol=1e-12)
                values[name+"_persistent"][s,test]=logs
                rec["models"][name]=dict(gain=gain,pi=expit(base+x[0]),rho=x[1],delta=x[2],
                      logit_adjustment=x[0],train_penalized_nll=obj/fixed[~test].size,
                      test_loss=-logs.mean(),status=status)
            records.append(rec)
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in values.values())
    pairs = [("paddle_persistent","previous_estimate_persistent"),("paddle_static","previous_estimate_static")]
    for a in ("paddle","previous_estimate"):
        pairs += [(a+"_persistent",b) for b in (a+"_static","beam_persistent","a2","paper")]
    out = dict(loss={k:float(-v.mean()) for k,v in values.items()},participants=len(ids),
               responses=mask.size,max_static_replay_error=replay,
               gains={a+"_over_"+b:paired((values[a]-values[b]).mean(axis=(1,2))) for a,b in pairs})
    n = mask.sum(axis=(1,2))
    d = values["paddle_persistent"]-values["previous_estimate_persistent"]
    out["anchor_separation_gt15"] = dict(n_responses=int(n.sum()), comparison="paddle minus prior estimate log density",
        gain=paired((d*mask).sum(axis=(1,2))[n>0]/n[n>0]))
    (HERE/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    (HERE/"fits.json").write_text(json.dumps(records,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=ids,**{k:v for k,v in values.items() if k.endswith("_persistent")})
    print(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
