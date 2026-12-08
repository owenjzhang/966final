"""Independent audit of the primary, separately optimized participant/fold coefficients."""
from evaluate import HERE, c, np, json, write
from scipy.optimize import minimize_scalar
from itertools import product

IND=HERE.parent/"free_ab"
def labels(o,p,w):
    source=c.circ(o[1:],p[:-1]); move=c.circ(p[1:],p[:-1])
    gap=abs(move)-abs(source)
    condition=(move*source>0)&(abs(move)>1e-9)&(abs(source)>1e-9)
    condition&=(abs(move)<180-1e-9)&(abs(source)<180-1e-9)&(abs(gap)>1e-9)
    condition&=abs(c.circ(o[1:],p[1:]))>=w[1:]/2
    tag=np.zeros(len(p),np.uint8)
    tag[2:]=np.where(condition[:-1],np.where(gap[:-1]>0,1,2),0)
    return tag

def main():
    data,archive=c.inputs()
    results=json.loads((IND/"results.json").read_text()); held=np.load(IND/"heldout.npz")
    assert list(held["subjects"])==data.ids
    train_err=test_err=0
    counts=[]
    rows=[]
    for s,saved in enumerate(results["subjects"]):
        assert saved["subject"]==data.ids[s]
        med=[]
        obs,paddle,width=data.obs[s],data.paddle[s],data.width[s]
        codes=np.stack([labels(o,p,w) for o,p,w in zip(obs,paddle,width)])
        for f,r in enumerate(saved["folds"]):
            old=archive[s]["folds"][f]
            tr,te=c.fold_masks(f)
            assert r["test_blocks"]==np.where(te)[0].tolist()==old["test_blocks"]
            assert r["fold"]==f and r["sd"]==old["noise_sd"] and r["params"]==old["params"]
            actual=[int((codes[tr,:-1]==k).sum()) for k in (1,2)]
            assert actual==[r["n_over"],r["n_under"]]
            counts.append([s,f,*actual])
            med.append([r["A"] if actual[0] else np.nan,r["B"],r["C"]])
            params=[old["params"][k] for k in c.engine.PARAM_NAMES]
            for key,beta,source in (("free",[1,r["A"],r["B"]],"train_ll"),
                                    ("blind",[1,r["C"],r["C"]],"blind_train_ll"),
                                    ("neutral",[1,1,1],"neutral_train_ll")):
                point=c.engine.constant_noise(old["noise_sd"],mults=beta)
                values=[]
                for o,p,k in zip(obs,paddle,codes):
                    center=c.engine.ideal_locations(o,k,point)
                    values.append(c.engine.block_log_likelihood(o,p,center,params))
                values=np.stack(values)
                train_err=max(train_err,abs(values[tr].sum()-r[source]))
                test_err=max(test_err,np.max(abs(values[te]-held[key][s,te])))
        rows.append(np.nanmedian(med,axis=0))
    assert train_err<1e-7 and test_err<1e-8
    counts=np.array(counts)
    rows=np.array(rows)
    # Compare one absent, sparsest represented, and most represented overshoot cell.
    cases=[counts[counts[:,2]==0][0],counts[counts[:,2]>0][np.argmin(counts[counts[:,2]>0,2])],
           counts[np.argmax(counts[:,2])]]
    profiles=[]
    for s,f,na,nb in cases:
        old=archive[s]["folds"][f];r=results["subjects"][s]["folds"][f]
        tr,_=c.fold_masks(f)
        o,p,w=data.obs[s,tr],data.paddle[s,tr],data.width[s,tr]
        k=np.stack([labels(oi,pi,wi)[:-1] for oi,pi,wi in zip(o,p,w)])
        score=c.paper_scorer(o,p,old["params"])
        def ll(a,b):
            return score(c.trajectory(o,old["noise_sd"],np.where(k==1,2.**a,np.where(k==2,2.**b,1.)))).sum()
        qs=np.unique(np.r_[np.arange(-12.,13.,1.),r["logA"]])
        relative=[]
        for a in qs:
            bstart=r["logB"]
            options=np.unique(np.clip([bstart,-12.,-6.,-3.,0.,3.,6.,12.,bstart-1.,bstart+1.],-12.,12.))
            scores=np.array([ll(a,b) for b in options])
            i=np.argmax(scores)
            lower=options[max(0,i-1)]; upper=options[min(len(options)-1,i+1)]
            opt=minimize_scalar(lambda b:-ll(a,b),method="bounded",bounds=(lower,upper),options={"xatol":.003})
            relative.append(max(scores[i],-opt.fun)-r["train_ll"])
        relative=np.asarray(relative)
        supported=qs[relative>=-2.]
        profiles.append(dict(person=data.ids[s],fold=int(f),over=int(na),under=int(nb),
                             A=r["A"],B=r["B"],log2_A_grid=qs.tolist(),profile_relative_ll=relative.tolist(),
                             within_two_nats_A_grid_range=(2.**supported[[0,-1]]).tolist(),
                             best_independent_minus_archived_ll=relative.max()))
    diag=results["diagnostics"]
    z=dict(people=30,folds=150,training_score_max_error=train_err,heldout_trial_max_error=test_err,
           source_audit="person(i) slices one individual's obs, paddle, sign; optimize() receives training blocks only; nuisance archive matches all folds",
           participant_A_B_C_quartiles=np.quantile(rows,[.25,.5,.75],axis=0).T.tolist(),
           people_A_gt_B=int((rows[:,0]>rows[:,1]).sum()),people_A_gt_1_gt_B=int(((rows[:,0]>1)&(rows[:,1]<1)).sum()),
           people_A_lt_1_lt_B=int(((rows[:,0]<1)&(rows[:,1]>1)).sum()),
           profiles=profiles,convergence={k:diag[k] for k in ("evaluations","median_start_spread","max_start_spread","within_0_1_log2_of_search_limit")})
    write("individual_audit.json",z)
    print(train_err,test_err,[(p["over"],p["under"],p["within_two_nats_A_grid_range"],p["best_independent_minus_archived_ll"]) for p in profiles])

if __name__=="__main__":
    main()
