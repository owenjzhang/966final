"""Separate participant-specific four-parameter exact fits and corresponding unrestricted rivals."""
import os
import sys
import json
import csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from evaluate import Fit,Rows,ARMS,MILES,BOUND,expand,report,paired,c,np
WORK=HERE.parents[6]/"codex/966-final-bayes/update_size/free_ab_size/individual"
WORK.mkdir(exist_ok=True,parents=True)


def table(records):
    rows=[]
    for rec in records:
        s=rec["participant"]
        for fold in rec["folds"]+[rec["descriptive"]]:
            model=fold["fits"]["size"]
            entry=dict(participant=s,fit=fold["name"],over_trials=fold["over_trials"],under_trials=fold["under_trials"])
            for lab,inter,slope in (("over","A0","a"),("under","B0","b")):
                params=model["params"][lab]
                entry[inter]=params["intercept_power"];entry[slope]=params["slope_log"]
                for m,v in zip(MILES,params["powers"]):entry[lab+"_"+str(int(m))+"deg"]=v
            entry["endpoint_at_bound"]=any(abs(abs(z)-BOUND)<1e-5 for z in model["theta"])
            entry["constant_A"]=fold["fits"]["constant"]["params"]["over"]["intercept_power"]
            entry["constant_B"]=fold["fits"]["constant"]["params"]["under"]["intercept_power"]
            entry["exact_train_gain_over_constant"]=model["exact_loglik"]-fold["fits"]["constant"]["exact_loglik"]
            entry["exact_train_gain_over_blind_size"]=model["exact_loglik"]-fold["fits"]["blind_size"]["exact_loglik"]
            rows.append(entry)
    def write(name,values):
        with (HERE/name).open("w") as file:
            out=csv.DictWriter(file,fieldnames=list(values[0]))
            out.writeheader();out.writerows(values)
    write("fold_parameters.csv",[r for r in rows if r["fit"]!="all"])
    individual=[]
    for row in (r for r in rows if r["fit"]=="all"):
        folds=[r for r in rows if r["participant"]==row["participant"] and r["fit"]!="all"]
        for p in ("A0","a","B0","b","over_15deg","under_15deg"):
            row[p+"_fold_min"]=min(r[p] for r in folds)
            row[p+"_fold_max"]=max(r[p] for r in folds)
        individual.append(row)
    write("participant_estimates.csv",individual)


def run():
    data,archive=c.inputs()
    g=c.features(data.obs,data.paddle,data.width)
    scores={arm:np.empty_like(g["size"],float) for arm in ARMS}
    records=[]
    prefile=HERE.parents[1]/"free_ab/results.json"
    refs=json.loads(prefile.read_text())["subjects"] if prefile.is_file() else None
    for s,person in enumerate(data.ids):
        tag=WORK/f"person-{s:02d}.json"
        if "--resume" in sys.argv and tag.is_file():
            rec=json.loads(tag.read_text())
            with np.load(WORK/f"scores-{s:02d}.npz") as z:
                for arm in ARMS:scores[arm][s]=z[arm]
            records.append(rec);continue
        rec=dict(participant=person,folds=[])
        rows_all=[]
        for f in range(5):
            train,test=map(np.flatnonzero,c.fold_masks(f))
            r=Rows(data,archive,g,s,f,train); h=Rows(data,archive,g,s,f,test)
            rows_all.append(h)
            old=None
            if refs is not None:
                rr=refs[s]["folds"][f]
                old=np.clip(np.log([rr["A"],rr["B"]]),-BOUND,BOUND)
            best=Fit([r]).all(extra_constant=old)
            for arm in ARMS:scores[arm][s,test]=h.score_theta(expand(best[arm]["theta"],arm).ravel(),True)
            assert abs(-scores["neutral"][s,test].mean()-archive[s]["folds"][f]["heldout_log_loss"])<1e-6
            rec["folds"].append(dict(name=f,test_blocks=test.tolist(),over_trials=int((g["sign"][s,train]>0).sum()),
                                     under_trials=int((g["sign"][s,train]<0).sum()),fits=best))
        seed=np.median([f["fits"]["size"]["theta"] for f in rec["folds"]],axis=0)
        seedc=np.median([f["fits"]["constant"]["theta"] for f in rec["folds"]],axis=0)
        full=Fit(rows_all).all(extra_size=seed,extra_constant=seedc)
        rec["descriptive"]=dict(name="all",over_trials=int((g["sign"][s]>0).sum()),
                                under_trials=int((g["sign"][s]<0).sum()),fits=full)
        rec["loss"]={k:-v[s].mean() for k,v in scores.items()}
        records.append(rec)
        np.savez_compressed(WORK/f"scores-{s:02d}.npz",**{arm:v[s] for arm,v in scores.items()})
        tag.write_text(json.dumps(rec,allow_nan=False))
        print("participant",s+1,rec["loss"],flush=True)
    masks=dict(all=np.ones_like(g["sign"],bool),over=g["sign"]>0,under=g["sign"]<0,trigger=g["sign"]!=0,
               unclassified=g["sign"]==0)
    summary=dict(loss={arm:-v.mean() for arm,v in scores.items()},gain={})
    for a,b in (("size","constant"),("size","blind_size"),("size","neutral"),("blind_size","neutral"),
                ("constant","neutral"),("size","blind_constant")):
        summary["gain"][a+"_over_"+b]={k:paired(scores[a]-scores[b],m) for k,m in masks.items()}
    table(records)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=records),indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,sign=g["sign"],size_degrees=g["size"],**scores)
    print(summary["gain"]["size_over_constant"]["all"],flush=True)


if __name__=="__main__":run()
