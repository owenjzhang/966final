"""Independently fit the immediate-report model to each person and fold."""
import csv
import evaluate as e
from evaluate import HERE,Profile,np,c,json,paired,minimize_scalar
OLD=HERE.parent/"free_ab"

def fit(obj):
    coarse=np.linspace(-12,12,61)
    fits={}
    weights={"C":np.array([1,1]),"A":np.array([1,0]),"B":np.array([0,1])}
    for k,weight in weights.items():
        def ll(z):return float(obj.evaluate(float(z))@weight)
        probes=np.unique(np.r_[coarse,np.log2(fits.get("C",1.))])
        vals=np.array([ll(x) for x in probes])
        if np.ptp(vals)<1e-10:
            fits[k]=1.;continue
        candidates=list(zip(probes,vals))
        for i in range(len(probes)):
            l,h=max(0,i-1),min(len(probes)-1,i+1)
            if vals[i]<max(vals[l],vals[h])-1e-10 or vals[i]<vals.max()-1:continue
            local=np.linspace(probes[l],probes[h],13)
            ix=int(np.argmax([ll(x) for x in local]))
            sout=minimize_scalar(lambda x:-ll(x),bounds=(local[max(0,ix-1)],local[min(len(local)-1,ix+1)]),
                                 method='bounded',options=dict(xatol=.00005))
            for x in (local[ix],sout.x):candidates.append((x,ll(x)))
        mx=max(val for x,val in candidates)
        x=min((x for x,val in candidates if val>=mx-1e-10),key=abs)
        fits[k]=float(2**x)
    af,bf,cf=(np.log2(fits[k]) for k in ("A","B","C"))
    train_ab=obj.evaluate(af)[0]+obj.evaluate(bf)[1]; train_c=obj.evaluate(cf).sum()
    assert train_ab+1e-8>=train_c>=obj.evaluate(0).sum()-1e-8
    fits.update(tagged_train_ab=float(train_ab),tagged_train_c=float(train_c),tagged_train_unity=float(obj.evaluate(0).sum()))
    return fits

def main():
    data,archive=c.inputs()
    oldfits=json.loads((OLD/"results.json").read_text())["subjects"]
    with np.load(OLD/"heldout.npz") as d:
        assert list(d["subjects"])==data.ids
        old={k:d[k] for k in ("free","blind","neutral")}
    tag=c.features(data.obs,data.paddle,data.width)["sign"]
    arms=("ab","shared","unity","durable_params_immediate","durable_replay")
    vals={k:np.empty_like(old["free"]) for k in arms}
    gap=np.zeros_like(old["free"])
    rows=[];folds=[]
    for s,id_ in enumerate(data.ids):
        assert oldfits[s]["subject"]==id_
        descriptive=fit(Profile(None,s))
        loc=[]
        for f in range(5):
            oldf=oldfits[s]["folds"][f];tr,te=c.fold_masks(f);ref=archive[s]["folds"][f]
            assert list(np.flatnonzero(te))==oldf["test_blocks"]==ref["test_blocks"]
            ps=fit(Profile(f,s))
            ps.update(subject=id_,fold=f,n_over=int((tag[s,tr]>0).sum()),n_under=int((tag[s,tr]<0).sum()))
            folds.append(ps);loc.append(ps)
            g=tag[s,te];o=data.obs[s,te];p=data.paddle[s,te];score=c.paper_scorer(o,p,ref["params"])
            for k,A,B in [("ab",ps["A"],ps["B"]),("shared",ps["C"],ps["C"]),("unity",1.,1.),
                          ("durable_params_immediate",oldf["A"],oldf["B"]),("durable_replay",oldf["A"],oldf["B"])]:
                beta=np.where(g>0,A,np.where(g<0,B,1.))
                target=c.trajectory(o,ref["noise_sd"],beta,retained=None if k=="durable_replay" else 1.)
                vals[k][s,te]=score(target)
                if k=="durable_params_immediate":imm=target
                if k=="durable_replay":gap[s,te]=abs(c.circ(imm,target))
        row={"subject":id_,"scored_over":int((tag[s]>0).sum()),"scored_under":int((tag[s]<0).sum())}
        for param in ("A","B","C"):
            same=np.array([z[param] for z in loc])
            row.update({f"{param}_all":descriptive[param],f"{param}_fold_median":float(np.median(same)),f"{param}_fold_min":same.min(),f"{param}_fold_max":same.max()})
        row.update(immediate_ab_nll=-vals["ab"][s].mean(),durable_ab_nll=-old["free"][s].mean(),
                   durable_over_immediate=float((old["free"][s]-vals["ab"][s]).mean()))
        rows.append(row)
    checks=dict(durable_replay=np.max(abs(vals["durable_replay"]-old["free"])),unity=np.max(abs(vals["unity"]-old["neutral"])),
                off_tag=np.max(abs(vals["unity"][tag==0]-vals["ab"][tag==0])))
    assert max(checks.values())<1e-8
    age=np.full(tag.shape,-1,int)
    for i in range(age.shape[-1]):
        if i:age[:,:,i]=np.where(age[:,:,i-1]>=0,age[:,:,i-1]+1,-1)
        age[:,:,i]=np.where(tag[:,:,i]!=0,0,age[:,:,i])
    differences=dict(durable_over_immediate=old["free"]-vals["ab"],durable_over_matched=old["free"]-vals["durable_params_immediate"],
                     immediate_ab_over_shared=vals["ab"]-vals["shared"],immediate_ab_over_unity=vals["ab"]-vals["unity"],
                     durable_shared_over_immediate_shared=old["blind"]-vals["shared"])
    timing={}
    for k,v in dict(current=age==0,first_later=age==1,later_2_to_5=(age>=2)&(age<=5),later_6plus=age>=6,
                    no_prior=age<0,all_later=age>0).items():
        timing[k]=dict(n=int(v.sum()),separate_fit=paired(differences["durable_over_immediate"],v),
                       matched=paired(differences["durable_over_matched"],v),mean_gap_deg=float(gap[v].mean()))
    results=dict(loss={k:float(-v.mean()) for k,v in vals.items()},durable_loss={k:float(-v.mean()) for k,v in old.items()},checks=checks,
                 paired={k:paired(v) for k,v in differences.items()},timing=timing,all_data_summary={})
    for k in ("A","B","C"):
        x=np.array([r[f"{k}_all"] for r in rows]);med=np.array([r[f"{k}_fold_median"] for r in rows])
        results["all_data_summary"][k]=dict(quantiles=np.quantile(x,[0,.25,.5,.75,1]).tolist(),median_fold_quantiles=np.quantile(med,[0,.25,.5,.75,1]).tolist(),
                boundary_low=int((x<=2**-11.99).sum()),boundary_high=int((x>=2**11.99).sum()))
    for group in ("all","fold_median"):
        aa=np.array([r["A_"+group] for r in rows]);bb=np.array([r["B_"+group] for r in rows])
        results[group+"_directions"]=dict(A_gt_B=int((aa>bb).sum()),A_gt_1_B_lt_1=int(((aa>1)&(bb<1)).sum()))
    results["folds"]=folds
    (HERE/"person_results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    with (HERE/"person_estimates.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(HERE/"person_heldout.npz",subjects=data.ids,**vals,matched_target_gap=gap,age=age)
    print(json.dumps({k:v for k,v in results.items() if k not in ("timing","folds")},indent=1))
if __name__=="__main__":main()
