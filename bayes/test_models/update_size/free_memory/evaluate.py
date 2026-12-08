"""Independently fit gains and memory in each participant's 12 training blocks."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import numpy as np
from pooled import HERE,BUILD,LIMIT,ARMS,c,exponents,grouped_objective,full_params,optimize,paired

DEST=BUILD/"individual"
DEST.mkdir(exist_ok=True)


def fit_participant(i,data,archive,signs):
    person=SimpleNamespace(ids=[data.ids[i]],obs=data.obs[i:i+1],paddle=data.paddle[i:i+1])
    sign=signs[i:i+1]
    saved={k:np.zeros((15,99)) for k in (*ARMS,"frozen_no_memory","exponent")}
    rec=[]
    for f in range(5):
        train,test=c.fold_masks(f)
        n_over=int((sign[:,train]>0).sum())
        n_under=int((sign[:,train]<0).sum())
        smooth0,exact0=grouped_objective(person,[archive[i]],{"sign":sign},f,train)
        best={}
        fr={}
        for arm in ARMS:
            # The sign-blind fit is identifiable as long as at least one kind occurred.
            def normalize(par):
                a,b,rho=par
                if arm in ("dynamic","one_trial"):
                    if n_over==0:a=0.
                    if n_under==0:b=0.
                if a==b==0.:rho=0.
                return float(a),float(b),float(rho)
            def screen(par):return smooth0(normalize(par))
            @lru_cache(None)
            def exact(par):return exact0(normalize(par))
            nests=(best["one_trial"],best["blind"]) if arm=="dynamic" else ()
            par,val,audit=optimize(arm,screen,exact,nests)
            par=normalize(par)
            # Flat likelihoods at a block-reset neutral model carry no measured decay.
            zero=(0.,0.,0.)
            if exact(zero)<=val+1e-12:
                val=exact(zero);par=zero
            best[arm]=par
            a,b,rho=par
            fr[arm]=dict(A=float(np.exp(a)),B=float(np.exp(b)),ratio=float(np.exp(a-b)),rho=rho,
                half_life_trials=(float(np.log(.5)/np.log(rho)) if 0<rho<1 else 0. if rho==0 else None),
                over_at_bound=bool(abs(a)>=LIMIT-1e-7),under_at_bound=bool(abs(b)>=LIMIT-1e-7),
                train_nll=float(val),**audit)
        assert fr["dynamic"]["train_nll"]<=min(fr["one_trial"]["train_nll"],fr["blind"]["train_nll"])+1e-10
        assert max(v["train_nll"] for v in fr.values())<=fr["unity"]["train_nll"]+1e-10
        r=archive[i]["folds"][f]
        scorer=c.paper_scorer(data.obs[i,test],data.paddle[i,test],r["params"])
        best["frozen_no_memory"]=(*best["dynamic"][:2],0.)
        for arm,par in best.items():
            weight=exponents(sign[:,test].copy(order="C"),*par)[0]
            aim=c.trajectory(data.obs[i,test,:-1],r["noise_sd"],weight)
            terms=scorer(aim)
            saved[arm][test]=terms
            if arm in fr:fr[arm]["heldout_nll"]=-terms.mean()
            if arm=="dynamic":
                saved["exponent"][test]=weight
                fr[arm]["weights_at_cap"]=int(((weight<=1/64+1e-12)|(weight>=64-1e-12)).sum())
        assert abs(fr["unity"]["heldout_nll"]-r["heldout_log_loss"])<1e-8
        rec.append(dict(fold=f,test_blocks=np.flatnonzero(test).tolist(),train_over=n_over,train_under=n_under,
                        test_over=int((sign[:,test]>0).sum()),test_under=int((sign[:,test]<0).sum()),fits=fr))
    return rec,saved


def writer(path,rows):
    with path.open("w",newline="") as h:
        output=csv.DictWriter(h,fieldnames=list(rows[0]))
        output.writeheader()
        for row in rows:
            output.writerow({k:("inf" if k=="half_life_trials" and v is None else v) for k,v in row.items()})


def median_params(fits):
    vals={}
    for key in ("A","B","ratio","rho"):
        vals[key]=float(np.median([f[key]for f in fits]))
    rho=vals["rho"]
    vals["half_life_trials"]=(float(np.log(.5)/np.log(rho)) if 0<rho<1 else 0. if rho==0 else None)
    return vals


def collect(data,archive):
    records=[]
    table=[]
    parameters=[]
    scores={}
    for s,pid in enumerate(data.ids):
        person=json.loads((DEST/f"{s}.json").read_text())
        assert person["subject"]==pid
        records.append(person)
        with np.load(DEST/f"{s}.npz") as arr:
            for key in arr:scores.setdefault(key,[]).append(arr[key])
        ds=[f["fits"]["dynamic"]for f in person["folds"]]
        row=dict(participant=s+1,subject=pid,**median_params(ds))
        row.update(n_over=sum(f["test_over"]for f in person["folds"]),n_under=sum(f["test_under"]for f in person["folds"]),
                   no_over_training_folds=sum(f["train_over"]==0 for f in person["folds"]),
                   dynamic_loss=-scores["dynamic"][-1].mean(),
                   gain_over_one_trial=(scores["dynamic"][-1]-scores["one_trial"][-1]).mean(),
                   gain_over_blind=(scores["dynamic"][-1]-scores["blind"][-1]).mean(),
                   gain_over_unity=(scores["dynamic"][-1]-scores["unity"][-1]).mean())
        table.append(row)
        for f in person["folds"]:
            for arm,pars in f["fits"].items():
                keys=("A","B","ratio","rho","half_life_trials","train_nll","heldout_nll","over_at_bound","under_at_bound")
                parameters.append(dict(participant=s+1,subject=pid,fold=f["fold"],arm=arm,train_over=f["train_over"],train_under=f["train_under"],**{k:pars[k]for k in keys}))
    writer(HERE/"participants.csv",table);writer(HERE/"individual_folds.csv",parameters)
    scores={k:np.stack(v) for k,v in scores.items()}
    gains={}
    for a,b in (("dynamic","one_trial"),("dynamic","blind"),("dynamic","unity"),("dynamic","frozen_no_memory"),("one_trial","unity"),("blind","unity")):
        gains[a+"_over_"+b]=paired((scores[a]-scores[b]).mean(axis=(1,2)))
    fits=[f["fits"]["dynamic"] for rec in records for f in rec["folds"]]
    diagnostic={}
    for key in ("A","B","ratio","rho","half_life_trials"):
        v=np.array([row[key]if row[key] is not None else np.inf for row in table])
        p=np.quantile(v,[.25,.5,.75])
        diagnostic[key]=[float(x) if np.isfinite(x) else None for x in p]
    diagnostic.update(n_over_greater_than_under=sum(r["ratio"]>1+1e-7 for r in table),
        n_over_greater_under_less=sum(r["A"]>1+1e-7 and r["B"]<1-1e-7 for r in table),
        n_both_above_one=sum(r["A"]>1+1e-7 and r["B"]>1+1e-7 for r in table),
        folds_over_at_bound=sum(f["over_at_bound"] for f in fits),folds_under_at_bound=sum(f["under_at_bound"]for f in fits),
        folds_zero_over=sum(f["train_over"]==0 for p in records for f in p["folds"]),folds_zero_under=sum(f["train_under"]==0 for p in records for f in p["folds"]),
        folds_rho_zero=sum(f["rho"]<=1e-7 for f in fits),folds_rho_one=sum(f["rho"]>=1-1e-7 for f in fits),
        heldout_weights_at_cap=sum(f["weights_at_cap"] for f in fits))
    out=dict(loss={k:-v.mean() for k,v in scores.items() if k!="exponent"},gain=gains,diagnostics=diagnostic)
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**scores)
    (HERE/"results.json").write_text(json.dumps(dict(summary=out,subjects=records),indent=1,allow_nan=False)+"\n")
    print(out,flush=True)


def main():
    import argparse
    arg=argparse.ArgumentParser()
    arg.add_argument("--collect",action="store_true")
    arg.add_argument("--subject",type=int,choices=range(30))
    args=arg.parse_args()
    data,archive=c.inputs()
    signs=c.features(data.obs,data.paddle,data.width)["sign"]
    if not args.collect:
        for s in (range(30) if args.subject is None else [args.subject]):
            folds,arr=fit_participant(s,data,archive,signs)
            np.savez_compressed(DEST/f"{s}.npz",**arr)
            (DEST/f"{s}.json").write_text(json.dumps(dict(subject=data.ids[s],folds=folds),allow_nan=False))
            print(f"Participant {s+1}/30",flush=True)
    if args.collect or args.subject is None:
        collect(data,archive)
if __name__=="__main__":
    main()
