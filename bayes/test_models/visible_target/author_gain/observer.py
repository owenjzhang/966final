"""Post hoc train-only sensory noise selection for both matched two-width policies."""
import sys
sys.dont_write_bytecode=True
import evaluate as e
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np

ARMS=("unit_two_widths","one_gain_two_widths")
GRID=(2.,3.,5.,8.,12.,17.,25.,40.,60.)

@lru_cache(None)
def static():
    return json.loads((e.HERE/"results.json").read_text())["subjects"]

def subject(s):
    data,auth=e.inputs()
    obs,paddle=data.obs[s],data.paddle[s]
    @lru_cache(None)
    def aims(sd):
        return np.stack([e.engine.ideal_locations(o,h,e.engine.constant_noise(sd)) for o,h in zip(obs,data.hit[s])])
    held={a:np.empty((15,99)) for a in ARMS}
    report=[]
    for f,old in enumerate(auth[s]["folds"]):
        test=np.arange(15)%5==f
        fits=static()[s]["folds"][f]["models"]
        params=old["params"]
        orig=old["noise_sd"]
        base=e.initial(params)
        profile=[]
        best={a:(-np.inf,None,None) for a in ARMS}
        for sd in dict.fromkeys([orig,*GRID]):
            rows=e.features(obs,paddle,aims(sd),params)
            train=np.ascontiguousarray(rows[~test].reshape(-1,4))
            seed=np.array(fits["single"]["theta"])
            lean=base.copy()
            lean[:2]=.5
            single=e.optimize(train,"single",[base,lean,seed],[base,seed])
            ub=np.array(fits[ARMS[0]]["theta"])
            gb=np.array(fits[ARMS[1]]["theta"])
            unit=e.optimize(train,ARMS[0],[ub,e.with_split(base),e.make(1,1,3,25,.4),e.make(1,1,12,65,.15)],[ub,base])
            seeded=unit.copy()
            seeded[:2]=single[0]
            free=e.optimize(train,ARMS[1],[gb,unit,seeded,e.with_split(single),e.make(.5,.5,4,35,.25)],[gb,single,unit])
            entry={"sd":sd}
            for a,x in zip(ARMS,(unit,free)):
                ll=e.score(train,x)[0]
                entry[a]=dict(train_ll=ll,theta=x.tolist())
                if ll>best[a][0]:
                    best[a]=ll,sd,x
            profile.append(entry)
        fold={"fold":f,"test_blocks":np.flatnonzero(test).tolist(),"archived_sd":orig,"training_profile":profile}
        for a,(ll,sd,x) in best.items():
            rows=e.features(obs[test],paddle[test],aims(sd)[test],params)
            vals=e.score(rows,x)[2].reshape(3,99)
            held[a][test]=vals
            fold[a]={"sd":sd,"theta":x.tolist(),"components":e.parameters(x),"train_ll":ll,
                     "heldout_loss":float(-vals.mean())}
            assert ll>=fits[a]["train_ll"]-1e-7
        report.append(fold)
    e.save_json(e.WORK/f"observer-{s}.json",{"subject":data.ids[s],"folds":report})
    np.savez_compressed(e.WORK/f"observer-{s}.npz",**held)
    print(f"Completed observer participant {s+1}/30",flush=True)

def gain_summary(g):
    return {"min":float(np.min(g)),"quartiles":np.quantile(g,[.25,.5,.75]).tolist(),
            "max":float(np.max(g)),"below_unit":int(np.sum(g<1.)),"below_0.9":int(np.sum(g<.9)),
            "below_0.75":int(np.sum(g<.75)),"participant_medians":g.tolist()}

def collect():
    data,_=e.inputs()
    rec=[]
    arr={a:[] for a in ARMS}
    for s in range(len(data.ids)):
        rec.append(json.loads((e.WORK/f"observer-{s}.json").read_text()))
        with np.load(e.WORK/f"observer-{s}.npz") as z:
            for a in ARMS:
                arr[a].append(z[a])
    vals={a:np.stack(v) for a,v in arr.items()}
    with np.load(e.HERE/"heldout.npz") as fixed:
        for a in (*ARMS,"authors","two_gains_two_widths"):
            vals["fixed_"+a]=fixed[a]
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    pairs=[(ARMS[1],ARMS[0]),(ARMS[1],"fixed_"+ARMS[1]),(ARMS[0],"fixed_"+ARMS[0]),
           (ARMS[1],"fixed_authors"),(ARMS[1],"fixed_two_gains_two_widths")]
    contrasts={f"{a}_over_{b}":e.paired((vals[a]-vals[b]).mean(axis=(1,2))) for a,b in pairs}
    gain=np.median([[f[ARMS[1]]["theta"][0] for f in r["folds"]] for r in rec],axis=1)
    sds={}
    for a in ARMS:
        selected=np.array([[f[a]["sd"] for f in r["folds"]] for r in rec])
        orig=np.array([[f["archived_sd"] for f in r["folds"]] for r in rec])
        sds[a]={"median":float(np.median(selected)),"quartiles":np.quantile(selected,[.25,.75]).tolist(),
                "unchanged":int((selected==orig).sum()),"higher":int((selected>orig).sum()),"lower":int((selected<orig).sum())}
    summary={"n_responses":vals[ARMS[0]].size,"subjects":rec,"observer_choices":sds,
             "shared_gain":gain_summary(gain),"contrasts":contrasts,"mean_losses":{a:float(-v.mean()) for a,v in vals.items()}}
    e.save_json(e.HERE/"observer_results.json",summary)
    np.savez_compressed(e.HERE/"observer_heldout.npz",subjects=data.ids,**vals)
    print(json.dumps({k:v for k,v in summary.items() if k!="subjects"},indent=1))

if __name__=="__main__":
    e.native()
    e.engine.library()
    e.inputs()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(subject,range(len(e.inputs()[0].ids))))
    collect()
