"""Aggregate unpenalized test scores and validate the weak-penalty fits."""
import csv
from evaluate import HERE,WORK,TAUS,c,np,json,write,name,aim,cost
from scipy.stats import t


def paired(delta):
    x=delta.mean(axis=(1,2));mean=x.mean();se=x.std(ddof=1)/np.sqrt(len(x));hw=t.ppf(.975,len(x)-1)*se
    return dict(mean=mean,ci95=[mean-hw,mean+hw],p=2.*t.sf(abs(mean/se),len(x)-1) if se else 1.,
                better=int((x>1e-10).sum()),tied=int((abs(x)<=1e-10).sum()),worse=int((x< -1e-10).sum()),participant_gains=x.tolist())


def summary(records,tag):
    rows=[]
    for r in records:
        rec={'subject':r['subject'],'prior_sd_octaves':{'one':1.,'half':.5,'two':2.}[tag]}
        f=r['folds'];good=np.array([v['n_over'] and v['n_under'] for v in f],bool)
        a,b,cc=(np.array([v['models'][tag][k] for v in f]) for k in ('A','B','C'))
        rec['identified_folds']=int(good.sum());rec['strict_folds']=int(((a>1)&(b<1)&good).sum())
        for k,v in [('A',a[good]),('B',b),('C',cc),('ratio',(a/b)[good])]:
            rec[k+'_q25'],rec[k+'_median'],rec[k+'_q75']=np.quantile(v,[.25,.5,.75])
        rows.append(rec)
    a,b,ratio=(np.array([x[k+'_median'] for x in rows]) for k in ('A','B','ratio'))
    return rows,dict(quartiles={k:np.quantile([x[k+'_median'] for x in rows],[.25,.5,.75]).tolist() for k in ('A','B','C','ratio')},
                     A_gt_B=int((a>b).sum()),A_lt_B=int((a<b).sum()),strict=int(((a>1)&(b<1)).sum()),
                     reverse_strict=int(((a<1)&(b>1)).sum()),both_high=int(((a>1)&(b>1)).sum()),both_low=int(((a<1)&(b<1)).sum()),
                     median_ratio_gt_one=int((ratio>1).sum()),strict_atleast3=sum(x['strict_folds']>=3 for x in rows))


def main():
    data,_=c.inputs();records=[];arr={k+'_'+name(tau):[] for tau in TAUS for k in ('free','blind')};maxerr=0.;maxobj=0.;prefixes=0
    for i in range(30):
        r=json.loads((WORK/f'{i:02}.json').read_text());assert r['subject']==data.ids[i];records.append(r)
        obs,paddle=data.obs[i],data.paddle[i];sign=c.features(obs,paddle,data.width[i])['sign']
        with np.load(WORK/f'{i:02}.npz') as z:
            for k in arr:arr[k].append(z[k])
            for f,fold in enumerate(r['folds']):
                tr,te=c.fold_masks(f);sd=fold['sd'];params=fold['params']
                for tau in TAUS:
                    tag=name(tau);model=fold['models'][tag]
                    for mode,q in [('free',(model['logA'],model['logB'])),('blind',(model['logC'],model['logC']))]:
                        v=aim(obs[te],sign[te],sd,*q);replayed=c.paper_score(obs[te],paddle[te],v,params)
                        maxerr=max(maxerr,np.max(abs(replayed-z[mode+'_'+tag][te])))
                        axis=np.where(sign[te][0]>0,1,np.where(sign[te][0]<0,2,0)).astype(np.uint8)
                        ref=c.engine.ideal_locations(obs[te][0,:-1],axis,c.engine.constant_noise(sd,(1.,np.exp2(q[0]),np.exp2(q[1]))))
                        assert np.array_equal(ref,v[0]);prefixes+=ref.size
                        testobj=c.paper_score(obs[tr],paddle[tr],aim(obs[tr],sign[tr],sd,*q),params).sum()-cost(*q,tau)
                        maxobj=max(maxobj,abs(testobj-model['objective_'+mode]))
                        if not fold['n_over'] and mode=='free': assert q[0]==0.
    assert maxerr<1e-12 and maxobj<1e-9
    arr={k:np.stack(v) for k,v in arr.items()}
    with np.load(HERE.parent/'heldout.npz') as old:
        assert np.array_equal(old['subjects'],data.ids)
        arr.update(neutral=old['neutral'],unpenalized_free=old['free'],unpenalized_blind=old['blind'])
    out={};tables=[];summaries={}
    for tau in TAUS:
        tag=name(tau);a='free_'+tag;b='blind_'+tag
        for x,y in ((a,b),(a,'neutral'),(b,'neutral'),(a,'unpenalized_free'),(b,'unpenalized_blind')):
            out[x+'_over_'+y]=paired(arr[x]-arr[y])
        rows,s=summary(records,tag);tables.extend(rows);summaries[tag]=s
    with (HERE/'participant_estimates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=tables[0].keys());w.writeheader();w.writerows(tables)
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in arr.values())
    np.savez_compressed(HERE/'heldout.npz',subjects=data.ids,**arr)
    diagnostics=dict(max_trial_replay_error=maxerr,max_objective_replay_error=maxobj,independent_core_targets=prefixes,
                     n_persons=30,n_folds=150,n_responses=44550,
                     folds_near_bounds={name(tau):{k:sum(abs(f['models'][name(tau)]['log'+k])>=11.9 for r in records for f in r['folds']) for k in ('A','B','C')} for tau in TAUS})
    write(HERE/'results.json',dict(primary='free_one_over_blind_one',losses={k:-v.mean() for k,v in arr.items()},
                                 contrasts=out,parameter_summaries=summaries,participants=tables,subjects=records,diagnostics=diagnostics))
    for k,r in out.items():print(k,round(r['mean'],7),np.round(r['ci95'],7),r['better'],r['tied'],r['worse'],round(r['p'],5))
    print(summaries['one'],diagnostics,{k:-v.mean() for k,v in arr.items()})

if __name__=='__main__':main()
