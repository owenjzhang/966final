"""Replay every saved density from original movement SD, threshold and lapse with scipy."""
import json
from functools import lru_cache
import run as r
import numpy as np
from scipy.special import erf,i0e,i1e
from scipy.optimize import brentq
from scipy.stats import vonmises

def main():
    report=json.loads((r.HERE/"results.json").read_text())
    z=dict(np.load(r.HERE/"heldout.npz"))
    data,arch=r.m.e.inputs()
    assert data.ids==z["subjects"].tolist()
    dests={k:np.empty((30,15,99)) for k in ("fixed_paddle","fixed_transient","profiled_paddle","profiled_motor")}
    er=0.
    for s,p in enumerate(report["participants"]):
        obs,pad=data.obs[s],data.paddle[s]
        @lru_cache(None)
        def target(sd,kind):
            return r.transient.targets(obs,pad,sd,1) if kind=="transient" else r.m.aims(obs,pad,sd,float(kind=="paddle"))
        for f,rec in enumerate(p["folds"]):
            old=arch[s]["folds"][f];b=rec["test_blocks"]
            assert b==[f,f+5,f+10]
            params=old["params"]; sd=old["noise_sd"]
            k=brentq(lambda q:i1e(q)/i0e(q)-np.exp(-.5*np.deg2rad(params["move_sd_deg"])**2),.001,20000.)
            err=abs(r.m.e.engine.circ_diff(obs[b,:-1],pad[b,:-1]))
            move=(1-params["p_stay_lapse"])*erf(err/(np.sqrt(2)*params["sigma_resp"]))/erf(180/(np.sqrt(2)*params["sigma_resp"]))
            outcome=r.m.e.engine.circ_diff(pad[b,1:],pad[b,:-1])
            for arm,pick in rec["models"].items():
                setting,kind=arm.split("_",1)
                if kind.startswith("motor"):
                    name="orthodox"
                else:
                    name=kind
                tar=target(pick["sd"],name)[b,:-1].copy()
                tar[:,0]=target(sd,"orthodox")[b,0]
                d=r.m.e.engine.circ_diff(tar,pad[b,:-1])
                shift=pick["g"]*d
                if kind=="motor":
                    shift[:,0]=d[:,0]
                if arm in dests:
                    dests[arm][s,b]=(pad[b,:-1]+shift)%360
                with np.errstate(divide="ignore"):
                    lv=np.logaddexp(np.log1p(-move)+vonmises.logpdf(np.deg2rad(outcome),3283.),
                                np.log(move)+vonmises.logpdf(np.deg2rad(outcome-shift),k))+np.log(np.pi/180.)
                er=max(er,float(abs(lv-z[arm][s,b]).max()))
    assert er<1e-8
    dist={}
    for a,b in (("fixed_paddle","fixed_transient"),("profiled_paddle","profiled_motor")):
        d=abs(r.m.e.engine.circ_diff(dests[a],dests[b]))
        dist[a+"_vs_"+b]=dict(mean=float(d.mean()),median=float(np.median(d)),p90=float(np.quantile(d,.9)),over1=int((d>1).sum()))
    out=dict(responses_per_model=44550,models=10,max_independent_score_error=er,
             max_archive_train_replay_error=max(q["replay"] for q in report["participants"]),separation=dist)
    np.savez_compressed(r.HERE/"landing_centers.npz",subjects=data.ids,**dests)
    r.m.e.save_json(r.HERE/"checks.json",out)
    print(out)
if __name__=="__main__":
    main()
