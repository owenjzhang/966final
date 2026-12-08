"""Resolution sensitivity profiling the same extra sensory SDs in every original arm."""
import json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import evaluate as m
import numpy as np

EXTRA=tuple(np.sqrt(np.array(m.SD[:-1])*np.array(m.SD[1:])))
def subject(s):
    data,arch=m.e.inputs()
    obs,pad=data.obs[s],data.paddle[s]
    rec=json.loads((m.WORK/f"person-{s}.json").read_text())
    @lru_cache(None)
    def target(sd,r):
        return m.aims(obs,pad,sd,r)
    vals={a:np.empty((15,99)) for a in m.ARMS}
    folds=[]
    for f,fold in enumerate(rec["folds"]):
        test=np.arange(15)%5==f
        gate=arch[s]["folds"][f]["params"]
        init=m.e.initial(gate)
        best=fold["models"]
        previous={m.UNIT:best["faithful_recenter"], m.FREE:best["joint"]}
        for sd in EXTRA:
            for r in m.R:
                rows=m.e.features(obs,pad,target(sd,r),gate)
                fits=m.fit_pair(np.ascontiguousarray(rows[~test].reshape(-1,4)),init,previous)
                for a,(ll,x) in zip(m.ARMS,(fits[0],fits[1],fits[0],fits[1],fits[0],fits[1])):
                    if a in m.ARMS[:2] and r or a in m.ARMS[-2:] and r!=1:
                        continue
                    if ll>best[a]["train_ll"]+1e-9:
                        best[a]=dict(sd=sd,r=r,theta=x.tolist(),train_ll=float(ll))
        for a,p in best.items():
            rows=m.e.features(obs[test],pad[test],target(p["sd"],p["r"])[test],gate)
            vals[a][test]=m.e.score(rows,np.array(p["theta"]))[2].reshape(3,99)
            p["heldout_loss"]=float(-vals[a][test].mean())
        folds.append(best)
    np.savez_compressed(m.WORK/f"refine-{s}.npz",**vals)
    m.e.save_json(m.WORK/f"refine-{s}.json",dict(subject=data.ids[s],folds=folds))

if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(subject,range(30)))
    rec=[json.loads((m.WORK/f"refine-{i}.json").read_text()) for i in range(30)]
    vals={a:np.stack([np.load(m.WORK/f"refine-{i}.npz")[a] for i in range(30)]) for a in m.ARMS}
    pairs=[("joint","action_only"),("literal_faithful","action_only"),("faithful_recenter","action_only"),
           ("joint","faithful_recenter"),("joint","literal_free")]
    out=dict(extra_sd=EXTRA,means={k:float(-v.mean()) for k,v in vals.items()},
             contrasts={a+"_over_"+b:m.paired((vals[a]-vals[b]).mean((1,2))) for a,b in pairs},subjects=rec)
    out["joint_over_action_only_after_start"]=m.paired((vals["joint"]-vals["action_only"])[:,:,1:].mean((1,2)))
    m.e.save_json(m.HERE/"refined_results.json",out)
    np.savez_compressed(m.HERE/"refined_heldout.npz",subjects=m.e.inputs()[0].ids,**vals)
    print(out["means"],out["contrasts"]["literal_faithful_over_action_only"])
