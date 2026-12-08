"""A prior-centered reinterpretation under the authors' exact single-width emissions."""
from pathlib import Path
import os
import sys
import json
import tempfile
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

HERE=Path(__file__).resolve().parent
WORK=HERE/".work"; WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent))
import evaluate as m
import transient as transient
m.WORK=m.e.WORK=m.e.engine.BUILD_DIR=WORK
tempfile.tempdir=str(WORK)
for k in ("TMPDIR","TMP","TEMP","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH"):
    os.environ[k]=str(WORK)
import numpy as np
from scipy.optimize import minimize_scalar

NAMES=("orthodox","paddle","transient","motor","motor_global")
GRID=tuple(sorted({*m.SD,*np.sqrt(np.array(m.SD[:-1])*np.array(m.SD[1:]))}))

def fit_gain(rows,x,first_unit):
    train=np.ascontiguousarray(rows[:,1:] if first_unit else rows)
    def cost(g):
        p=x.copy(); p[:2]=g
        return -m.e.score(train,p)[0]
    points=np.linspace(0.,2.,17)
    costs=[cost(g) for g in points]
    i=int(np.argmin(costs)); best=costs[i],points[i]
    for i in range(1,len(points)-1):
        if costs[i]<=min(costs[i-1],costs[i+1]):
            out=minimize_scalar(cost,bounds=(points[i-1],points[i+1]),method="bounded",options=dict(xatol=1e-7))
            if out.fun<best[0]:
                best=out.fun,out.x
    return float(best[1])

def score(rows,x,g,first_unit):
    p=x.copy();p[:2]=g
    ll=m.e.score(rows,p)[2].reshape(rows.shape[:2])
    if first_unit:
        ll[:,0]=m.e.score(rows[:,0],x)[2]
    return ll

def subject(s):
    data,archive=m.e.inputs();obs,pad=data.obs[s],data.paddle[s]
    @lru_cache(None)
    def dest(sd,kind):
        return transient.targets(obs,pad,sd,1.) if kind=="transient" else m.aims(obs,pad,sd,float(kind=="paddle"))
    vals={setting+"_"+k:np.empty((15,99)) for setting in ("fixed","profiled") for k in NAMES}
    records=[]
    replay=0.
    for f,old in enumerate(archive[s]["folds"]):
        test=np.arange(15)%5==f
        assert old["test_blocks"]==list(np.flatnonzero(test))
        orig=old["noise_sd"]; params=old["params"];x=m.e.initial(params)
        best={}
        first=dest(orig,"orthodox")[:,0]
        for sd in dict.fromkeys((orig,*GRID)):
            for kind in ("orthodox","paddle","transient"):
                tar=dest(sd,kind).copy()
                tar[:,0]=first
                rows=m.e.features(obs,pad,tar,params)
                for name in ((kind,"motor","motor_global") if kind=="orthodox" else (kind,)):
                    first_unit=name=="motor"
                    g=fit_gain(rows[~test],x,first_unit) if name.startswith("motor") else 1.
                    ll=score(rows,x,g,first_unit)
                    total=float(ll[~test].sum())
                    for setting in (("fixed","profiled") if sd==orig else ("profiled",)):
                        arm=setting+"_"+name
                        if arm not in best or total>best[arm]["train_ll"]+1e-8:
                            best[arm]=dict(sd=sd,g=g,train_ll=total,heldout_loss=float(-ll[test].mean()))
                            vals[arm][test]=ll[test]
                    if sd==orig and name=="orthodox":
                        original=np.stack([m.e.engine.block_log_likelihood(o,y,b,[params[k] for k in m.e.engine.PARAM_NAMES])
                            for o,y,b in zip(obs,pad,tar)])
                        replay=max(replay,float(np.max(abs(original-ll))),abs(total-old["train_log_likelihood"]))
                        assert replay<1e-7
        for setting in ("fixed","profiled"):
            for name in NAMES[:-1]:
                assert np.max(abs(vals[setting+"_"+name][test,0]-vals["fixed_orthodox"][test,0]))<1e-10
        records.append(dict(fold=f,test_blocks=old["test_blocks"],models=best))
    m.e.save_json(WORK/f"person-{s}.json",dict(subject=data.ids[s],folds=records,replay=replay))
    np.savez_compressed(WORK/f"person-{s}.npz",**vals)
if __name__=="__main__":
    m.native();transient.native();m.e.inputs();m.e.engine.library()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(subject,range(30)))
    people=[json.loads((WORK/f"person-{i}.json").read_text()) for i in range(30)]
    vals={k:np.stack([np.load(WORK/f"person-{s}.npz")[k] for s in range(30)]) for k in np.load(WORK/"person-0.npz").files}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    pairs=[(a,b) for a,b in (("paddle","orthodox"),("paddle","transient"),("paddle","motor"),("paddle","motor_global"),
                              ("motor","orthodox"),("transient","orthodox"))]
    ds={setting+"_"+a+"_over_"+b:m.paired((vals[setting+"_"+a]-vals[setting+"_"+b]).mean((1,2))) for setting in ("fixed","profiled") for a,b in pairs}
    for name in NAMES:
        ds["profiled_over_fixed_"+name]=m.paired((vals["profiled_"+name]-vals["fixed_"+name]).mean((1,2)))
    out=dict(means={k:float(-v.mean()) for k,v in vals.items()},contrasts=ds,participants=people,SD_grid=GRID)
    m.e.save_json(HERE/"results.json",out)
    np.savez_compressed(HERE/"heldout.npz",subjects=[s["subject"] for s in people],**vals)
    print(out["means"],ds["fixed_paddle_over_orthodox"])
