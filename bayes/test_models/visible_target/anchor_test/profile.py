"""Fairly profile sensory noise for both action and previous-estimate anchors."""
from evaluate import HERE,WORK,PARENT,model,diff
from concurrent.futures import ProcessPoolExecutor
from functools import cache,lru_cache
import json
import numpy as np
from scipy.special import expit,logsumexp
from scipy.stats import vonmises
GRID=(2.,3.,5.,8.,12.,17.,25.,40.,60.)
@cache
def archives():
    return [json.loads(p.read_text())["subjects"] for p in (PARENT/"results.json",PARENT/"observer_results.json",HERE/"results.json")]
def participant(s):
    data,authors=model.inputs(); fixed,prof,anchorfix=archives()
    obs,paddle=data.obs[s],data.paddle[s]
    @cache
    def belief(sd):
        return np.stack([model.engine.ideal_locations(o,h,model.engine.constant_noise(sd)) for o,h in zip(obs,data.hit[s])])
    with np.load(PARENT/"observer_heldout.npz") as a:
        assert list(a["subjects"])==data.ids
        action=a["one_gain_two_widths"][s]
    est=np.empty((15,99));folds=[];errs=np.zeros(3)
    def rows(sd,p):
        loc=belief(sd)
        basic=model.features(obs,paddle,loc,p)
        anchor=np.column_stack((paddle[:,0],loc[:,:-2]))
        targets=basic.copy()
        targets[...,0]=diff(paddle[:,1:],anchor)
        targets[...,1]=diff(loc[:,:-1],anchor)
        return basic,targets
    for f,old in enumerate(authors[s]["folds"]):
        test=np.arange(15)%5==f; p=old["params"]; orig=old["noise_sd"]
        archived=prof[s]["folds"][f]; bfix=fixed[s]["folds"][f]["models"]
        archive_winner=archived["one_gain_two_widths"]
        xmax=np.array(archive_winner["theta"])
        rb=rows(archive_winner["sd"],p)[0]
        errs[0]=max(errs[0],np.max(abs(model.score(rb[test],xmax)[2].reshape(3,99)-action[test])))
        orig_rows=rows(orig,p)[1]; train=orig_rows[~test].reshape(-1,4)
        base=model.initial(p); lean=base.copy();lean[:2]=.5
        single_fixed=model.optimize(train,"single",[base,lean],[base])
        free_fixed=np.array(anchorfix[s]["folds"][f]["models"]["previous_estimate"]["theta"])
        unit_fixed=np.array(bfix["unit_two_widths"]["theta"])
        records=[]
        best=(-np.inf,None,None)
        for sd in dict.fromkeys((orig,*GRID)):
            train=rows(sd,p)[1][~test].reshape(-1,4)
            single=model.optimize(train,"single",[base,lean,single_fixed],[base,single_fixed])
            unit=model.optimize(train,"unit_two_widths",[unit_fixed,model.with_split(base),model.make(1,1,3,25,.4),model.make(1,1,12,65,.15)],[unit_fixed,base])
            seeded=unit.copy();seeded[:2]=single[0]
            xx=model.optimize(train,"one_gain_two_widths",[free_fixed,unit,seeded,model.with_split(single),model.make(.5,.5,4,35,.25)],[free_fixed,single,unit])
            value=model.score(train,xx)[0]
            if value>best[0]:best=(value,sd,xx)
            records.append(dict(sd=sd,train_ll=value,theta=xx.tolist()))
        value,sd,xx=best
        assert value>=anchorfix[s]["folds"][f]["models"]["previous_estimate"]["train_log_likelihood"]-1e-6
        rb,re=rows(sd,p); held=model.score(re[test],xx)[2].reshape(3,99)
        est[test]=held
        errs[1]=max(errs[1],np.max(abs(model.score(rb,base)[2]-model.score(re,base)[2])))
        loc=belief(sd);anchor=np.column_stack((paddle[:,0],loc[:,:-2]))[test]
        center=anchor+xx[0]*diff(loc[test,:-1],anchor)
        q=expit(xx[4]) if xx[4]>-25 else 0.;w=np.exp(rb[test,:,2])
        with np.errstate(divide="ignore"):
            terms=[np.log1p(-w)+vonmises.logpdf(np.deg2rad(paddle[test,1:]-paddle[test,:-1]),3283)]
            for prob,log_width in ((1-q,xx[2]),(q,xx[3])):
                terms.append(np.log(w*prob)+vonmises.logpdf(np.deg2rad(paddle[test,1:]-center),3283/(1+np.exp(2*log_width))))
        independent=logsumexp(terms,axis=0)+np.log(np.pi/180)
        errs[2]=max(errs[2],np.max(abs(independent-held)))
        folds.append(dict(test_blocks=old["test_blocks"],paddle=archive_winner,previous_estimate=dict(sd=sd,theta=xx.tolist(),train_ll=value,heldout_nll=-held.mean()),previous_estimate_profile=records))
    return action,est,dict(subject=data.ids[s],folds=folds),errs
def main():
    model.native();model.engine.library()
    with ProcessPoolExecutor(5) as pool:arr=list(pool.map(participant,range(30)))
    a,e,subjects,err=zip(*arr);a=np.stack(a);e=np.stack(e);err=np.max(err,axis=0)
    assert np.max(err)<1e-8,err
    with np.load(HERE/"heldout.npz") as old:fixed_est=old["previous_estimate"];mask=old["separation_gt15"]
    n=mask.sum(axis=(1,2)); d=a-e; limits=dict(zip(("paddle_parent_replay","unit_endpoint","scipy_previous_estimate"),err))
    med={k:float(np.median([f[k]["sd"] for s in subjects for f in s["folds"]])) for k in ("paddle","previous_estimate")}
    out=dict(losses=dict(paddle=-a.mean(),previous_estimate=-e.mean()),paddle_gain=model.paired(d.mean(axis=(1,2))),
             profiled_over_fixed_previous_estimate=model.paired((e-fixed_est).mean(axis=(1,2))),
             separation_original_gt15=dict(n_responses=int(mask.sum()),n_participants=int(sum(n>0)),subject_weighted=model.paired((d*mask).sum(axis=(1,2))[n>0]/n[n>0])),
             median_sensory_sd=med,checks=limits,subjects=subjects)
    model.save_json(HERE/"profile_results.json",out)
    np.savez_compressed(HERE/"profile_heldout.npz",subjects=[s["subject"] for s in subjects],paddle=a,previous_estimate=e)
    print({k:v for k,v in out.items() if k!="subjects"})
if __name__=="__main__":main()
