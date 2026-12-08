"""Separate unrestricted log-weight fits for every person and every training fold."""
import fit as group
import json
import csv
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize,minimize_scalar

OUT=group.HERE/"individual"
OUT.mkdir(exist_ok=True)

def optimize(batch):
    counts=[int((batch.cat==k).sum()) for k in (2,3)]
    @lru_cache(None)
    def obj(x,y):
        if not np.isfinite(x+y) or max(x,y)>700 or min(x,y)<-700:return np.inf
        return -float(batch.score(np.exp(x),np.exp(y)).sum())
    def scalar(func):
        # Per-person likelihood is piecewise constant. A continuous simplex can
        # otherwise finish on the first flat patch in an unobserved category.
        probe=[-1.5,0.,1.5]
        candidates=[(float(func(x)),x) for x in probe]
        for x in (-.8,.6):
            res=minimize(lambda p:func(float(p[0])),[x],method="Nelder-Mead",options=
                dict(initial_simplex=np.array([[x],[x+.6]]),xatol=.002,fatol=.005,maxiter=100))
            candidates.append((float(res.fun),float(res.x[0])))
        return min(candidates+[(func(0.),0.)],key=lambda p:(round(p[0],10),abs(p[1])))[1]
    eq=scalar(lambda x:obj(x,x)) if sum(counts) else 0.
    models={"unity":(0.,0.),"equal":(eq,eq)}
    span=[max([obj(0,0),obj(-1.5,0),obj(1.5,0)])-min([obj(0,0),obj(-1.5,0),obj(1.5,0)]),
          max([obj(0,0),obj(0,-1.5),obj(0,1.5)])-min([obj(0,0),obj(0,-1.5),obj(0,1.5)])]
    candidates=[(0.,0.),(eq,eq)]
    if min(counts)>0:
        for seed in [(eq,eq),(0.,0.),(.7,-.7),(-.7,.7),(-1.,-1.),(1.,1.)]:
            z=np.array(seed);simplex=np.stack((z,z+[.60,0.],z+[0.,.60]))
            result=minimize(lambda v:obj(float(v[0]),float(v[1])),z,method="Nelder-Mead",
                            options=dict(initial_simplex=simplex,xatol=.002,fatol=.003,maxiter=160))
            candidates.append(tuple(float(v) for v in result.x))
    elif max(counts)>0:
        # With one group absent the equal-weight optimum maximizes the free model too.
        candidates=[(eq if counts[0] else 0.,eq if counts[1] else 0.)]
    else: candidates=[(0.,0.)]
    models["free"]=min(candidates,key=lambda p:(round(obj(*p),10),abs(p[0])+abs(p[1])))
    x,y=models["free"]
    ends={}
    for j,s in enumerate((x,y)):
        if not counts[j]:
            ends["AB"[j]]="unobserved";continue
        def varying(v):
            return obj(v,y) if j==0 else obj(x,v)
        # A very flat extreme is an attained numerical approximation to a limiting
        # optimum, not a precise nonzero weight.
        if s< -2 and abs(varying(min(s-3.,-12.))-obj(x,y))<.05:
            ends["AB"[j]]="near-zero plateau"
        elif s>2 and abs(varying(max(s+3.,12.))-obj(x,y))<.05:
            ends["AB"[j]]="large-weight plateau"
        elif span[j]<1e-8:ends["AB"[j]]="flat at diagnostic probes"
        else:ends["AB"[j]]="observed"
    out={k:dict(a=float(np.exp(v[0])),b=float(np.exp(v[1])),train_ll=-obj(*v)) for k,v in models.items()}
    assert out["free"]["train_ll"]>=out["equal"]["train_ll"]-1e-7 and out["equal"]["train_ll"]>=out["unity"]["train_ll"]-1e-7
    return dict(models=out,over=counts[0],under=counts[1],identification=ends,probe_score_span=span,evals=obj.cache_info().misses)
def csv_record(i,sid,f,r):
    q=r["models"]["free"]
    return dict(person=i+1,id=sid,fold=f,over_count=r["over"],under_count=r["under"],A=q["a"],B=q["b"],C=r["models"]["equal"]["a"],A_status=r["identification"]["A"],B_status=r["identification"]["B"])
def main():
    ids,data,_=group.old.load("change-point-env")
    cat=group.old.category(data[:,:,:,0],data[:,:,:,1],data[:,:,:,2])
    held={k:np.empty((30,15,99)) for k in ("free","equal","unity")}
    rows=[]
    allfits=[]
    for i in range(30):
        index=np.column_stack((np.full(15,i),np.arange(15)))
        folds=[]
        for f in range(5):
            te=index[:,1]%5==f
            train=group.Batch(data,cat,index[~te],f)
            result=optimize(train);train.close()
            test=group.Batch(data,cat,index[te],f)
            for key,p in result["models"].items():
                preds=test.score(p["a"],p["b"])
                held[key][i,te]=preds
                p["test_loss"]=float(-preds.mean())
            test.close()
            result["fold"]=f
            folds.append(result);rows.append(csv_record(i,ids[i],str(f),result))
        batch=group.Batch(data,cat,index,None)
        full=optimize(batch);batch.close()
        rows.append(csv_record(i,ids[i],"all",full))
        allfits.append(dict(id=ids[i],folds=folds,all_data=full))
        print("participant",i+1,flush=True)
    for nm,ss in (("all",lambda x:x["fold"]=="all"),("folds",lambda x:x["fold"]!="all")):
        with (OUT/(nm+".csv")).open("w",newline="") as file:
            w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader()
            w.writerows(x for x in rows if ss(x))
    means={k:float(-v.mean()) for k,v in held.items()}
    summary={}
    for a,b in (("free","equal"),("free","unity"),("equal","unity")):
        dif=(held[a]-held[b]).mean(axis=(1,2))
        summary[a+"_over_"+b]=dict(**group.paired(dif),participant_differences=dif.tolist())
    with np.load(group.old.HERE/"fitted_heldout.npz") as baseline:
        err=float(np.max(abs(held["unity"]-baseline["neutral"])))
    assert err<1e-8
    descriptive={}
    for label,include in (("all_data",lambda r:r["fold"]=="all"),("training_folds",lambda r:r["fold"]!="all")):
        subset=[r for r in rows if include(r)]; u={}
        for k in ("A","B","C"):
            vals=[r[k] for r in subset if k=="C" or r[k+"_status"]!="unobserved"]
            u[k]=dict(n=len(vals),min=float(min(vals)),q=np.quantile(vals,[.25,.5,.75]).tolist(),max=float(max(vals)))
        both=[r for r in subset if r["A_status"]!="unobserved" and r["B_status"]!="unobserved"]
        u.update(both_seen=len(both),over_greater_than_under=sum(r["A"]>r["B"] for r in both),strict_straddles=sum(r["A"]>1>r["B"] for r in both),
                 A_absent=sum(not r["over_count"] for r in subset),B_absent=sum(not r["under_count"] for r in subset),
                 A_flat_or_limit=sum("plateau" in r["A_status"] or "flat" in r["A_status"] for r in subset),
                 B_flat_or_limit=sum("plateau" in r["B_status"] or "flat" in r["B_status"] for r in subset))
        descriptive[label]=u
    out=dict(people=allfits,means=means,contrasts=summary,neutral_replay_error=err,descriptive=descriptive)
    np.savez_compressed(OUT/"heldout.npz",ids=ids,**held)
    (OUT/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(means,descriptive,{k:(v["mean"],v["ci95"]) for k,v in summary.items()},flush=True)
if __name__=="__main__":main()
