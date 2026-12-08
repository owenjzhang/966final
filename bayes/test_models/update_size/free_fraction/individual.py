"""Continuous coefficients fit independently for each person's own training blocks."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
import evaluate as e
import numpy as np

MODELS=e.MODELS


def cell_for(data,archive,s,f,rows):
    obs=data.obs[s,rows]
    pad=data.paddle[s,rows]
    g=e.c.features(obs,pad,data.width[s,rows])
    a=archive[s]["folds"][f]
    return dict(s=s,idx=rows,obs=obs,sign=g["sign"],m=g["size"],d=abs(g["prior_move"]),
                score=e.c.paper_scorer(obs,pad,a["params"]),sd=a["noise_sd"])


def fit_models(cells):
    sign=np.concatenate([x["sign"].ravel() for x in cells])
    size=np.concatenate([x["m"].ravel() for x in cells])
    positive=sign[size>1e-9]
    counts={k:int((sign==i).sum()) for i,k in [(1,"over"),(-1,"under")]}
    counts.update(over_positive=int((positive==1).sum()),under_positive=int((positive==-1).sum()))
    models={}
    for arm in MODELS:
        seeds=[]
        if arm=="fraction":
            seeds=[[models["shared"]["theta"][0]]*2]
        elif arm in ("constant","angular"):
            seeds=[models["fraction"]["theta"]]
        elif arm=="tuned_shared":
            seeds=[models["shared"]["theta"]+[0.]]
        elif arm=="tuned_fraction":
            seeds=[models["fraction"]["theta"]+[0.], [*([models["tuned_shared"]["theta"][0]]*2),models["tuned_shared"]["theta"][1]]]
        m=e.fit(cells,arm,seeds)
        meaningful=sign if arm=="constant" else positive
        th=np.array(m["theta"])
        if "shared" not in arm:
            for j,tag in [(0,1),(1,-1)]:
                if not np.any(meaningful==tag):
                    th[j]=0.
        if not np.any(meaningful!=0):
            th[:]=0.
        if not np.array_equal(th,m["theta"]):
            a,b,s=e.unpack(arm,th)
            assert abs(e.arrays(cells,arm,th,e.c.trajectory)-m["train_ll"])<1e-8
            m.update(theta=th.tolist(),over_log2=a,under_log2=b,half_saturation=s,over_endpoint=2**a,under_endpoint=2**b)
        models[arm]=m
    for large,small in (("fraction","shared"),("tuned_fraction","fraction"),("tuned_shared","shared"),("tuned_fraction","tuned_shared")):
        assert models[large]["train_ll"]>=models[small]["train_ll"]-1e-7
    return models,counts


def one_person(s):
    data,arc=e.c.inputs()
    folded=[]
    held={}
    desc_cells=[]
    for f in range(5):
        tr,te=e.c.fold_masks(f)
        train=cell_for(data,arc,s,f,np.flatnonzero(tr))
        test=cell_for(data,arc,s,f,np.flatnonzero(te))
        desc_cells.append(test)
        trained,counts=fit_models([train])
        folded.append(dict(fold=f,test_blocks=test["idx"].tolist(),counts=counts,models=trained))
        for model in (*MODELS,"neutral"):
            family="shared" if model=="neutral" else model
            th=[0.] if model=="neutral" else trained[model]["theta"]
            _,idx,dens,beta,aim=e.arrays([test],family,th,e.c.trajectory,True)[0]
            for k,vals in ((model,dens),(model+"_beta",beta),(model+"_aim",aim)):
                held.setdefault(k,np.full((15,99),np.nan))[idx]=vals
    assert all(np.isfinite(x).all() for x in held.values())
    np.savez_compressed(e.WORK/f"individual-{s}.npz",**held)
    final,counts=fit_models(desc_cells)
    result=dict(subject=data.ids[s],folds=folded,descriptive=final,descriptive_counts=counts)
    (e.WORK/f"individual-{s}.json").write_text(json.dumps(result))
    print("Completed individual",s+1,flush=True)
    return result


def main():
    data,arch=e.c.inputs()
    e.c.native()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one_person,range(len(data.ids))))
    stores={}
    for s in range(len(rows)):
        with np.load(e.WORK/f"individual-{s}.npz") as z:
            for k in z.files:
                stores.setdefault(k,[]).append(z[k])
    saved={k:np.stack(z) for k,z in stores.items()}
    g=e.c.features(data.obs,data.paddle,data.width)
    contrasts={}
    for a,b in [("fraction","shared"),("fraction","constant"),("fraction","angular"),("fraction","neutral"),
                ("shared","neutral"),("constant","neutral"),("tuned_fraction","tuned_shared"),
                ("tuned_fraction","fraction"),("tuned_fraction","constant"),("tuned_fraction","neutral")]:
        contrasts[a+"_vs_"+b]=e.paired(saved[a]-saved[b])
    strata={}
    for name,mask in (("over",g["over"]),("under",g["under"]),("untagged",~g["eligible"])):
        strata[name]=e.paired(saved["fraction"]-saved["shared"],mask)
        if name!="untagged":
            strata[name]["geometric_mean_exponent"]=float(np.exp(np.log(saved["fraction_beta"][mask]).mean()))
    counts=np.array([[f["counts"]["over_positive"],f["counts"]["under_positive"]] for p in rows for f in p["folds"]])
    diagnostics=dict(n_folds=len(counts),zero_over=int((counts[:,0]==0).sum()),under_five_over=int((counts[:,0]<5).sum()),
                     zero_under=int((counts[:,1]==0).sum()),under_five_under=int((counts[:,1]<5).sum()),
                     over_range=[int(counts[:,0].min()),int(counts[:,0].max())],under_range=[int(counts[:,1].min()),int(counts[:,1].max())])
    for model in MODELS:
        allfolds=[f["models"][model] for p in rows for f in p["folds"]]
        d={}
        for field,lower,upper in [("over_log2",-3,3),("under_log2",-3,3),("half_saturation",.25,4.)]:
            x=np.array([v[field] for v in allfolds])
            d[field]=dict(median=float(np.median(x)),min=float(x.min()),max=float(x.max()),
                          at_lower=int(np.isclose(x,lower).sum()),at_upper=int(np.isclose(x,upper).sum()))
        diagnostics[model]=d
    with (e.HERE/"participant_equations.csv").open("w") as handle:
        writer=csv.writer(handle)
        writer.writerow(["participant","n_over","n_under","a_over","a_under","m10_move50_over_beta","m10_move100_over_beta",
                         "m10_move10_under_beta","m10_move40_under_beta","tuned_a_over","tuned_a_under","tuned_half_saturation"])
        for p in rows:
            a,b=p["descriptive"]["fraction"]["theta"]
            tuned=p["descriptive"]["tuned_fraction"]
            writer.writerow([p["subject"],p["descriptive_counts"]["over"],p["descriptive_counts"]["under"],a,b,
                             2**(a/6),2**(a/11),2**(b/2),2**(b/5),tuned["over_log2"],tuned["under_log2"],tuned["half_saturation"]])
    out=dict(contrasts=contrasts,strata=strata,diagnostics=diagnostics,subjects=rows,
             mean_loss={k:float(-saved[k].mean()) for k in (*MODELS,"neutral")})
    np.savez_compressed(e.HERE/"individual_heldout.npz",subjects=np.array(data.ids),**saved)
    (e.HERE/"individual_results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(contrasts["fraction_vs_shared"],flush=True)


if __name__=="__main__":
    main()
