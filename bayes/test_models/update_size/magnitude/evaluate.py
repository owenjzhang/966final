"""Participant-fold evidence precision after overshooting or undershooting a missed beam."""
import itertools
import json
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c

WORK=HERE.parents[5]/"codex/966-final-bayes/update_size/magnitude"
A=(-.5,0.,.5)
K=(0.,.25,.5,1.)
NEUTRAL=(0.,0.,0.)
NULLS=list(itertools.product(A,A,(0.,)))
GRID=list(itertools.product(A,A,(-1.,-.5,-.25,0.,.25,.5,1.)))
MODELS=("neutral","rival","candidate","reverse","free","sign_only","transient","discard_frozen")
SHAPE=(15,99)


def dose(g):
    return np.stack([g["miss"],np.minimum(1.,np.maximum(0.,g["size"])/30),g["sign"]])


def exponents(geom,theta,mode):
    miss,mag,sign=geom
    a,b,k=theta
    unsigned=a*miss+b*mag
    signed=k*sign*(1. if mode=="sign_only" else mag)
    return np.exp2(unsigned+signed),np.exp2(unsigned) if mode=="transient" else None


def objective(obs,score,sd,geom,theta,mode,fun):
    read,store=exponents(geom,theta,mode)
    aim=fun(obs,sd,read,retained=store)
    return score(aim),aim,read


def fit_fold(f,obs,paddle,g,fold):
    train,test=c.fold_masks(f)
    geom=dose(g)
    sd,params=fold["noise_sd"],fold["params"]
    x,y=obs[train],paddle[train]
    g_train=geom[:,train]
    train_score=c.paper_scorer(x,y,params)
    test_score=c.paper_scorer(obs[test],paddle[test],params)
    exact_cache={}
    def exact(mode,theta):
        key=("retained" if theta[-1]==0 else mode,theta)
        if key not in exact_cache:
            exact_cache[key]=objective(x,train_score,sd,g_train,theta,key[0],c.trajectory)[0].sum()
        return exact_cache[key]
    def best(mode,choices):
        # Prefer the smaller signed coefficient or nuisance if training scores are indistinguishable.
        choices=sorted(set(choices),key=lambda a:(abs(a[2]),abs(a[0])+abs(a[1]),a))
        grads=np.array([exact(mode,v) for v in choices])
        idx=np.flatnonzero(grads >= grads.max()-1e-9)[0]
        return choices[idx]
    null=best("retained",NULLS)
    entries={"neutral":("retained",NEUTRAL),"rival":("retained",null)}
    screen_info={}
    for mode,positive,negative in (("retained","candidate","reverse"),("sign_only","sign_only",None),
                                   ("transient","transient",None)):
        grid=[p for p in GRID if p[2]!=0 and (negative or p[2]>0)]
        for arm,direction in ((positive,1),(negative,-1)):
            if arm is None:
                continue
            choices=[p for p in grid if direction*p[2]>0]
            selected=best(mode,[null,*choices])
            entries[arm]=(mode,selected)
            screen_info[arm]=dict(nonzero_exact=len(choices),nonzero_available=len(choices),surrogate_top=None)
    entries["free"]=max((entries["candidate"],entries["reverse"]),key=lambda e:exact(*e))
    entries["discard_frozen"]=("transient",entries["candidate"][1])
    fitted={}
    arrays={}
    for name in MODELS:
        mode,vals=entries[name]
        ll,aim,beta=objective(obs[test],test_score,sd,geom[:,test],vals,mode,c.trajectory)
        arrays[name]=ll
        if name in ("rival","candidate","transient","discard_frozen"):
            arrays[name+"_aim"]=aim
            arrays[name+"_exponent"]=beta
        train_ll=exact(mode,vals)
        fitted[name]=dict(a=vals[0],b=vals[1],k=vals[2],train_ll=train_ll,heldout_nll=-ll.mean())
    assert abs(fitted["neutral"]["heldout_nll"]-fold["heldout_log_loss"])<1e-7
    assert abs(fitted["neutral"]["train_ll"]-fold["train_log_likelihood"])<1e-5
    assert all(fitted[n]["train_ll"]>=fitted["rival"]["train_ll"]-1e-7
               for n in ("candidate","reverse","free","sign_only","transient"))
    return (dict(test_blocks=np.flatnonzero(test).tolist(),sd=sd,
                 models=fitted,search=screen_info,all_exact=True),arrays)


def person(idx,data,archive):
    obs,paddle,width=data.obs[idx],data.paddle[idx],data.width[idx]
    g=c.features(obs,paddle,width)
    mask=g["eligible"]
    residual=np.maximum(0,abs(g["u"]-g["prior_move"])-g["half"])
    assert np.max(abs(residual[mask]-g["size"][mask]))<1e-7
    assert np.max(abs(np.maximum(0,abs(g["error"])-g["half"])[mask]-g["size"][mask]))<1e-7
    assert not g["sign"][:,:2].any()
    a=dict(sign=g["sign"],size=g["size"],lagged_miss=g["miss"],lagged_halfwidth=g["half"])
    records=[]
    for f,fold in enumerate(archive[idx]["folds"]):
        _,test=c.fold_masks(f)
        record,arrays=fit_fold(f,obs,paddle,g,fold)
        for k,v in arrays.items():
            if k not in a:a[k]=np.empty(SHAPE)
            a[k][test]=v
        records.append(record)
    r=dict(subject=data.ids[idx],folds=records,loss={k:-a[k].mean() for k in MODELS})
    return r,a


def paired(arr,mask):
    v=np.array([x[m].mean() for x,m in zip(arr,mask) if m.any()])
    se=v.std(ddof=1)/np.sqrt(len(v))
    half=t.ppf(.975,len(v)-1)*se
    return dict(n_people=len(v),responses=int(mask.sum()),mean=v.mean(),se=se,
                ci95=[v.mean()-half,v.mean()+half],better=int((v>1e-12).sum()),
                p=float(2*t.sf(abs(v.mean()/se),len(v)-1)) if se else 1.)


def summarize(records,arrays):
    arrays={k:np.stack([a[k] for a in arrays]) for k in arrays[0]}
    sign,mag=arrays["sign"],arrays["size"]
    eligible=sign!=0
    prev=np.zeros_like(eligible)
    prev[:,:,1:]=eligible[:,:,:-1]
    masks=dict(all=np.ones_like(eligible),eligible=eligible,over=sign>0,under=sign<0,
               unclassified=~eligible,after_eligible_now_unclassified=prev&~eligible,
               narrow=eligible&(arrays["lagged_halfwidth"]<45),wide=eligible&(arrays["lagged_halfwidth"]>45),
               first_10deg=eligible&(mag<10),from_10_to_30=eligible&(mag>=10)&(mag<30),
               at_least_30=eligible&(mag>=30))
    gains={}
    for a,b in (("candidate","rival"),("candidate","neutral"),("rival","neutral"),
                ("reverse","rival"),("free","rival"),("candidate","reverse"),
                ("candidate","sign_only"),("candidate","transient"),("candidate","discard_frozen")):
        gains[a+"_over_"+b]={k:paired(arrays[a]-arrays[b],m) for k,m in masks.items()}
    exps={a:{k:paired(arrays[a+"_exponent"],m) for k,m in masks.items()} for a in ("candidate","rival")}
    gaps={a:paired(abs(c.circ(arrays["candidate_aim"],arrays[a+"_aim"])),
                   masks["after_eligible_now_unclassified"]) for a in ("discard_frozen","rival","transient")}
    params=[f["models"]["candidate"] for r in records for f in r["folds"]]
    matched={}
    for severity in (.3333333333333333,1.):
        over=np.array([2**(p["a"]+(p["b"]+p["k"])*severity) for p in params])
        under=np.array([2**(p["a"]+(p["b"]-p["k"])*severity) for p in params])
        matched[str(severity)]=dict(over=over.mean(),under=under.mean(),over_above_one_under_below=int(
            ((over>1+1e-12)&(under<1-1e-12)).sum()),equal=int((over==under).sum()))
    summary=dict(loss={k:-a.mean() for k,a in arrays.items() if k in MODELS},gains=gains,
                 exponents=exps,same_severity_exponents=matched,carry_aim_separation_degrees=gaps,
                 positive_k_folds=sum(p["k"]>0 for p in params))
    np.savez_compressed(HERE/"heldout.npz",subjects=[r["subject"] for r in records],**arrays)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=records),
                                               indent=1,allow_nan=False)+"\n")


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--resume",action="store_true")
    p.add_argument("--limit",type=int,default=30)
    args=p.parse_args()
    data,archive=c.inputs()
    work=WORK/"full"
    work.mkdir(parents=True,exist_ok=True)
    records=[];arrays=[]
    for s in range(min(args.limit,len(data.ids))):
        rp=work/f"{s:02d}.json";ap=work/f"{s:02d}.npz"
        if args.resume and rp.exists() and ap.exists():
            rec=json.loads(rp.read_text())
            with np.load(ap) as z:a=dict(z)
        else:
            rec,a=person(s,data,archive)
            np.savez_compressed(ap,**a)
            rp.write_text(json.dumps(rec,allow_nan=False))
        records.append(rec);arrays.append(a)
        print(s+1,rec["loss"]["rival"]-rec["loss"]["candidate"],flush=True)
    if len(records)==len(data.ids):summarize(records,arrays)


if __name__=="__main__":
    main()
