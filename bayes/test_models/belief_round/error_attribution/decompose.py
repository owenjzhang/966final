"""Exploratory decomposition of current and retained additive likelihood weights."""
from evaluate import (HERE, WORK, FOLD, inputs, engine, decoder, covariates, trajectory,
                      search, weights, json, np, write)
from report import paired,independently_predict
from functools import lru_cache

SPECS={
    'neutral':('stored',()),'without_precision':('stored',(0,2)),
    'without_surprise':('stored',(0,1)),'without_miss':('stored',(1,2)),
    'precision_only':('stored',(1,)),'precision_only_transient':('transient_precision',(1,)),
    'full':('stored',(0,1,2)),'precision_transient':('transient_precision',(0,1,2)),
    'surprise_transient':('transient_surprise',(0,1,2)),'all_transient':('all_transient',(0,1,2))}
MATCHED={'precision_only_at_transient':'precision_only_transient','full_at_precision_transient':'precision_transient',
         'full_at_all_transient':'all_transient'}
PAIRS=[('full','neutral'),('full','without_precision'),('full','without_surprise'),('full','without_miss'),
       ('precision_only','neutral'),('precision_only_transient','neutral'),('precision_only','precision_only_transient'),
       ('precision_only_at_transient','precision_only_transient'),('full','precision_transient'),
       ('full_at_precision_transient','precision_transient'),('full','surprise_transient'),('full','all_transient'),
       ('all_transient','neutral'),('full_at_all_transient','all_transient'),('precision_transient','without_precision')]


def subject(i,original):
    data,_,_=inputs();obs,paddle,hit=data.obs[i],data.paddle[i],data.hit[i]
    saved={k:np.empty((15,99)) for k in (*SPECS,*MATCHED)}
    folds=[]; checks=0
    for f,fold in enumerate(original['folds']):
        test=FOLD==f
        sd,gate,theta=fold['sd'],fold['gate'],fold['theta']
        _,code,_,_,_,_=covariates(obs,paddle,hit,sd,gate,theta,~test)
        tr=np.ascontiguousarray(obs[~test,:-1]);tc=code[~test]
        score_train=decoder(obs[~test],paddle[~test],gate,theta)[0]
        @lru_cache(None)
        def objective(q,mode):
            x=np.array(q)*.25
            aim=trajectory(tr,tc,sd,x,mode)
            return score_train(aim).sum()-2.*np.sum((x*np.log(2.))**2)
        fits={}
        fullseed=tuple(int(round(x*4)) for x in fold['models']['main']['coeff'])
        for arm,(mode,coords) in SPECS.items():
            zero=(0,0,0,0)
            starts=[zero,tuple(fullseed[j] if j in coords else 0 for j in range(4))]
            if len(coords)==3:
                starts.extend(fits[k][1] for k in ('without_precision','without_surprise','without_miss'))
            # Select strong nested starts, then refine the best two training points.
            starts=sorted(dict.fromkeys(starts),key=lambda x:objective(x,mode),reverse=True)
            fits[arm]=(mode,max([search(seed,lambda x:objective(x,mode),coords,(0,0))
                                for seed in starts[:2]],key=lambda x:objective(x,mode)))
        fits.update({key:('stored',fits[other][1]) for key,other in MATCHED.items()})
        detail={}
        target=obs[test,:-1];cx=code[test]
        score=decoder(obs[test],paddle[test],gate,theta)[0]
        for arm,(mode,q) in fits.items():
            x=np.array(q)*.25
            aim=trajectory(target,cx,sd,x,mode)
            saved[arm][test]=score(aim)
            detail[arm]=dict(coeff=x.tolist(),objective=objective(q,mode),heldout_nll=-saved[arm][test].mean())
            ret,read=weights(tuple(x),mode)
            c=cx[0,:7];which,betas=independently_predict(target[0,:7],ret[c],read[c])
            assert aim[0,6]==engine.ideal_locations(target[0,:7],which,engine.constant_noise(sd,betas))[-1]
            checks+=1
        folds.append(dict(fold=f,models=detail))
    return saved,dict(subject=data.ids[i],folds=folds),checks


def param_summary(records,arm):
    param=np.array([[f['models'][arm]['coeff'] for f in r['folds']] for r in records]);result={}
    for j,name in enumerate(('miss','precision','surprise')):
        value=param[:,:,j];m=np.median(value,axis=1)
        result[name]=dict(median_subject_median=np.median(m),median_subject_quartiles=np.quantile(m,[.25,.75]).tolist(),
                          positive_subjects=int((m>0).sum()),zero_subjects=int((m==0).sum()),negative_subjects=int((m<0).sum()),
                          positive_folds=int((value>0).sum()),zero_folds=int((value==0).sum()),negative_folds=int((value<0).sum()),
                          positive_all_5=int((value.min(axis=1)>0).sum()),negative_all_5=int((value.max(axis=1)<0).sum()),
                          bounds=int((abs(value)==2).sum()),participant_medians=m.tolist())
    return result


def main():
    primary=json.loads((HERE/'results.json').read_text())
    agg={k:[] for k in (*SPECS,*MATCHED)};records=[];checks=0
    for i,old in enumerate(primary['subjects']):
        out,record,n=subject(i,old);checks+=n;records.append(record)
        for k,v in out.items(): agg[k].append(v)
        print(f'Decomposition {i+1}/30',flush=True)
    arr={k:np.stack(v) for k,v in agg.items()}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in arr.values())
    with np.load(HERE/'heldout.npz') as z:
        assert np.array_equal(z['subjects'],inputs()[0].ids) and np.max(abs(z['neutral']-arr['neutral']))<1e-8
        fuller=paired(arr['full']-z['main'])
    np.savez_compressed(HERE/'decomposition_heldout.npz',subjects=inputs()[0].ids,**arr)
    results=dict(n_responses=44550,prefix_checks=checks,subjects=records,
                 mean_nll={k:-v.mean() for k,v in arr.items()},full_over_original_main=fuller,
                 parameters={k:param_summary(records,k) for k in SPECS},
                 contrasts={f'{a}_over_{b}':paired(arr[a]-arr[b]) for a,b in PAIRS})
    write(HERE/'decomposition_results.json',results)
    for k,v in results['contrasts'].items():
        print(k,round(v['mean'],6),np.round(v['ci95'],6),v['positive'],v['tie'],v['negative'],round(v['p'],5))
    print('FULL vs ORIGINAL',fuller['mean'],results['mean_nll'])
    print('FULL precision',results['parameters']['full']['precision'])
    print('P ONLY precision',results['parameters']['precision_only']['precision'])

if __name__=='__main__': main()
