"""Fully independent person-specific A, B and C under the training-fold rich decoder."""
import sys
import json
import csv
import importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

HERE=Path(__file__).resolve().parent
WORK=HERE/".work";WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent))
import run as group
r=group.r
import numpy as np
from scipy.optimize import minimize
spec=importlib.util.spec_from_file_location("one_width_ab",HERE.parents[1]/"free_ab/evaluate.py")
ab=importlib.util.module_from_spec(spec);spec.loader.exec_module(ab)

def context(s,f,train):
    data,tr,ga,state,arc,h,sign,_=group.data()
    chunks=[]
    for fold in (range(5) if f==5 else (f,)):
        ids=np.flatnonzero(r.c.fold_masks(fold)[0 if train and f!=5 else 1])
        raw=arc[s]["folds"][fold];hp=h[s*5+fold]["models"]["paddle"]
        dec=r.Decoder(tr.move[s,ids],ga[s,ids],state[s,ids],tr.half[s,ids],data.paddle[s,ids,:-1],np.array(raw["theta"]),hp)
        chunks.append((ids,raw["noise_sd"],data.obs[s,ids,:-1],sign[s,ids],dec))
    return chunks

def scores(chunks,x,y,rows=False):
    total=0.
    outputs=[]
    for ids,sd,obs,sg,dec in chunks:
        aim=r.c.trajectory(obs,sd,np.where(sg>0,2.**x,np.where(sg<0,2.**y,1.)))
        ll=dec.decode(dec.parts(aim))
        total+=float(ll.sum())
        if rows:outputs.append((ids,ll))
    return outputs if rows else total

def optimize(chunks):
    @lru_cache(None)
    def score(x,y):
        return scores(chunks,float(x),float(y))
    # Put the ordinary and shared fits into the set the flexible model can select.
    cc=ab.line(lambda z:score(z,z),0.)
    npos=sum(int((sg>0).sum()) for _,_,_,sg,_ in chunks)
    nneg=sum(int((sg<0).sum()) for _,_,_,sg,_ in chunks)
    if npos and nneg:
        ca=ab.line(lambda a:score(a,0.),0.);cb=ab.line(lambda b:score(0.,b),0.)
        seeds=[(cc,cc),(0.,0.),(ca,cb),(ca,0.),(0.,cb)]
        seeds.extend((a,b) for a in (-8.,-3.,0.,3.,8.) for b in (-8.,-3.,0.,3.,8.))
        seeds=sorted(set(seeds),key=lambda q:score(*q),reverse=True)
        starts=[]
        for x in seeds:
            if all(np.linalg.norm(np.subtract(x,z))>.8 for z in starts): starts.append(x)
            if len(starts)==3: break
        def polish(seed,step):
            corners=np.repeat(np.array(seed,dtype=float)[None],3,axis=0)
            for j in range(2):corners[1+j,j]+=step if seed[j]+step<=ab.BOUND else -step
            op=minimize(lambda v:-score(float(v[0]),float(v[1])),seed,method="Nelder-Mead",bounds=[(-ab.BOUND,ab.BOUND)]*2,
                        options=dict(initial_simplex=corners,xatol=.001,fatol=1e-7,maxiter=110))
            return tuple(op.x)
        cand=seeds+[polish(seed,.55) for seed in starts]
        best=max(cand,key=lambda q:score(*q))
        for _ in range(2):
            a=ab.line(lambda z:score(z,best[1]),best[0])
            b=ab.line(lambda z:score(a,z),best[1])
            better=max([best,(a,b),polish((a,b),.08)],key=lambda q:score(*q))
            if better==best:break
            best=better
        a,b=max([best,polish(best,.025),(cc,cc)],key=lambda q:score(*q))
    else:
        # With no examples of a category, its fitted value is unidentified. A neutral placeholder is used only to forecast.
        a,b=(cc if npos else 0.),(cc if nneg else 0.)
    return dict(A=float(2.**a) if npos else None,B=float(2.**b) if nneg else None,C=float(2.**cc),
                logA_used=float(a),logB_used=float(b),logC=float(cc),n_over=npos,n_under=nneg,evals=score.cache_info().currsize,
                train_free=score(a,b),train_shared=score(cc,cc),train_neutral=score(0.,0.),
                at_numerical_boundary=bool(max(abs(a),abs(b))>11.975))

def person(s):
    per=group.data()[0].ids[s]
    vals={k:np.empty((15,99)) for k in ("neutral","shared","free")}
    records=[]
    for f in range(5):
        fit=optimize(context(s,f,True));ctx=context(s,f,False)
        assert fit["train_free"]>=fit["train_shared"]-1e-7 and fit["train_shared"]>=fit["train_neutral"]-1e-7
        config={"neutral":(0.,0.),"shared":(fit["logC"],fit["logC"]),"free":(fit["logA_used"],fit["logB_used"])}
        assert len(ctx)==1;idx=ctx[0][0]
        for k,(x,y) in config.items():
            for ids,ll in scores(ctx,x,y,True):
                vals[k][ids]=ll
        fit.update(fold=f,test_blocks=idx.tolist(),sd=ctx[0][1],heldout_loss={k:float(-v[idx].mean()) for k,v in vals.items()})
        records.append(fit)
    err=float(abs(vals["neutral"]-group.data()[-1][s]).max())
    assert err<1e-8
    (WORK/f"person-{s}.json").write_text(json.dumps(dict(subject=per,folds=records,archive_replay=err),allow_nan=False))
    np.savez_compressed(WORK/f"person-{s}.npz",**vals)

def person_descriptive(s):
    fit=optimize(context(s,5,False))
    (WORK/f"descriptive-{s}.json").write_text(json.dumps(fit,allow_nan=False))

def collect():
    people=[json.loads((WORK/f"person-{s}.json").read_text()) for s in range(30)]
    vals={k:np.stack([np.load(WORK/f"person-{s}.npz")[k] for s in range(30)]) for k in ("neutral","shared","free")}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    sign=group.data()[-2]
    cs={a+"_over_"+b:group.paired((vals[a]-vals[b]).mean((1,2))) for a,b in (("free","shared"),("free","neutral"),("shared","neutral"))}
    subs={}
    for k,mask in (("over",sign>0),("under",sign<0),("other",sign==0)):
        n=mask.sum((1,2));subs[k]=dict(trials=int(n.sum()),**group.paired(((vals["free"]-vals["shared"])*mask).sum((1,2))[n>0]/n[n>0]))
    summary=[];fold_table=[]
    for i,p in enumerate(people):
        dfile=WORK/f"descriptive-{i}.json"
        if dfile.exists():
            p["all_blocks_descriptive"]=json.loads(dfile.read_text())
        pairs=[(f["A"],f["B"]) for f in p["folds"] if f["A"] is not None and f["B"] is not None]
        row=dict(subject=p["subject"],identified_folds=len(pairs))
        for key in ("A","B","C"):
            est=[f[key] for f in p["folds"] if f[key] is not None]
            for label,n in (("q25",.25),("median",.5),("q75",.75)):
                row[key+"_"+label]=float(np.quantile(est,n)) if est else None
            if "all_blocks_descriptive" in p:
                row[key+"_all_blocks_descriptive"]=p["all_blocks_descriptive"][key]
        row["folds_A_gt_B"]=sum(a>b for a,b in pairs);row["folds_A_gt_1_gt_B"]=sum(a>1>b for a,b in pairs)
        row["heldout_gain_free_over_shared"]=float((vals["free"][i]-vals["shared"][i]).mean());summary.append(row)
        for f in p["folds"]:
            fold_table.append({k:v for k,v in dict(subject=p["subject"],**f).items() if k!="heldout_loss"}|f["heldout_loss"])
    for filename,rows in (("participants.csv",summary),("folds.csv",fold_table)):
        with (HERE/filename).open("w") as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    identified=[f for p in people for f in p["folds"] if f["A"] is not None and f["B"] is not None]
    stats=dict(identified=len(identified),A_gt_B=sum(f["A"]>f["B"] for f in identified),
        A_gt_1_gt_B=sum(f["A"]>1>f["B"] for f in identified),B_gt_1_gt_A=sum(f["B"]>1>f["A"] for f in identified),
        boundary_folds=sum(f["at_numerical_boundary"] for f in identified),
        medians_of_person_medians={k:float(np.median([row[k+"_median"] for row in summary if row[k+"_median"] is not None])) for k in ("A","B","C")})
    res=dict(losses={k:float(-v.mean()) for k,v in vals.items()},contrasts=cs,by_cue=subs,parameters=stats,subjects=people)
    (HERE/"results.json").write_text(json.dumps(res,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=[p["subject"] for p in people],sign=sign,**vals)
    print(res["losses"],cs["free_over_shared"],stats,flush=True)
if __name__=="__main__":
    import argparse
    pa=argparse.ArgumentParser();pa.add_argument("--workers",type=int,default=3);pa.add_argument("--descriptive",action="store_true");args=pa.parse_args()
    r.c.native();group.data()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.descriptive:
            list(pool.map(person_descriptive,[s for s in range(30) if not (WORK/f"descriptive-{s}.json").exists()]))
        else:
            list(pool.map(person,[s for s in range(30) if not (WORK/f"person-{s}.npz").exists()]))
    collect()
