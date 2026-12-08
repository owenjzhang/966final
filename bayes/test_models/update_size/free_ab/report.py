"""Reconstruct held-out predictions, generate paired statistics and report participant estimates."""
from evaluate import HERE,WORK,c,np,json,write,aim
from scipy.stats import t
import csv


def paired(delta):
    x=delta.mean(axis=(1,2));se=x.std(ddof=1)/np.sqrt(len(x));h=t.ppf(.975,len(x)-1)*se
    return dict(mean=x.mean(),ci95=[x.mean()-h,x.mean()+h],p=2.*t.sf(abs(x.mean()/se),len(x)-1) if se else 1.,
                better=int((x>1e-10).sum()),tied=int((abs(x)<=1e-10).sum()),worse=int((x< -1e-10).sum()),participant_gains=x.tolist())


def quant(v):return np.quantile(v,[.25,.5,.75]).tolist()


def direction(a,b):
    return dict(n=int(a.size),over_gt_under=int((a>b).sum()),over_lt_under=int((a<b).sum()),equal=int((a==b).sum()),
                over_gt_one_under_lt_one=int(((a>1)&(b<1)).sum()),over_lt_one_under_gt_one=int(((a<1)&(b>1)).sum()),
                both_gt_one=int(((a>1)&(b>1)).sum()),both_lt_one=int(((a<1)&(b<1)).sum()))


def report():
    data,_=c.inputs();records=[];arrays={k:[] for k in ('free','blind','neutral')};rowlist=[];maxerr=0.;prefixes=0
    for i in range(30):
        r=json.loads((WORK/f'{i:02}.json').read_text());assert r['subject']==data.ids[i];records.append(r)
        sign=c.features(data.obs[i],data.paddle[i],data.width[i])['sign']
        with np.load(WORK/f'{i:02}.npz') as z:
            for k in arrays: arrays[k].append(z[k])
            for f,fold in enumerate(r['folds']):
                train,test=c.fold_masks(f);assert fold['n_over']==(sign[train]>0).sum() and fold['n_under']==(sign[train]<0).sum()
                for k,(x,y) in dict(free=(fold['logA'],fold['logB']),blind=(fold['logC'],fold['logC']),neutral=(0.,0.)).items():
                    obs=data.obs[i,test];paddle=data.paddle[i,test];sd=fold['sd'];code=sign[test]
                    target=aim(obs,code,sd,x,y);rebuilt=c.paper_score(obs,paddle,target,fold['params'])
                    maxerr=max(maxerr,np.max(abs(rebuilt-z[k][test])))
                    # Re-evaluate independently through core's finite-condition public filter for a test block.
                    native_codes=np.where(code[0]>0,1,np.where(code[0]<0,2,0)).astype(np.uint8)
                    ref=c.engine.ideal_locations(obs[0,:-1],native_codes,c.engine.constant_noise(sd,(1.,2.**x,2.**y)))
                    assert np.array_equal(ref,target[0]);prefixes+=ref.size
        fields={k:np.array([f[k] for f in r['folds']]) for k in ('A','B','C','n_over','n_under')}
        ok=(fields['n_over']>0)&(fields['n_under']>0)
        row=dict(id=r['subject'],identified_folds=int(ok.sum()))
        for k in ('A','B','C'):
            usable=fields[k][fields['n_over']>0] if k=='A' else fields[k][fields['n_under']>0] if k=='B' else fields[k]
            row[k+'_q25'],row[k+'_median'],row[k+'_q75']=quant(usable)
        ratios=(fields['A']/fields['B'])[ok]
        row['AB_ratio_q25'],row['AB_ratio_median'],row['AB_ratio_q75']=quant(ratios)
        row['strict_folds']=int(((fields['A']>1)&(fields['B']<1)&ok).sum())
        rowlist.append(row)
    assert maxerr<1e-11
    arr={k:np.stack(v) for k,v in arrays.items()};assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in arr.values())
    with (HERE/'participant_estimates.csv').open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=rowlist[0].keys());out.writeheader();out.writerows(rowlist)
    p={k:np.array([[f[k] for f in r['folds']] for r in records]) for k in ('A','B','C','logA','logB','logC','evals','n_over','n_under','final_polish_ll','coarse_to_final_ll','multistart_spread')}
    ok=(p['n_over']>0)&(p['n_under']>0)
    summary={k:quant([row[k+'_median'] for row in rowlist]) for k in ('A','B','C','AB_ratio')}
    fold_direction=direction(p['A'][ok],p['B'][ok]);allfolds=direction(p['A'].ravel(),p['B'].ravel())
    person_direction=direction(np.array([r['A_median'] for r in rowlist]),np.array([r['B_median'] for r in rowlist]))
    ratio=np.array([r['AB_ratio_median'] for r in rowlist]);person_ratio=dict(over_gt_under=int((ratio>1).sum()),
                                         over_lt_under=int((ratio<1).sum()),equal=int((ratio==1).sum()))
    diagnostics=dict(no_over_folds=int((p['n_over']==0).sum()),no_under_folds=int((p['n_under']==0).sum()),
                     extra_sparse_over_folds=int((p['n_over']<5).sum()),strict_atleast3=int(sum(r['strict_folds']>=3 for r in rowlist)),
                     parameter_quartiles_by_fold={k:quant(p[k][ok]) for k in ('A','B','C')},
                     within_0_1_log2_of_search_limit={k:int((abs(p['log'+k])>=11.9).sum()) for k in ('A','B','C')},
                     beyond_one_sixteenth_to_sixteen={k:int((abs(p['log'+k])>4.).sum()) for k in ('A','B','C')},
                     min_max={k:[p[k].min(),p[k].max()] for k in ('A','B','C')},
                     evaluations=[p['evals'].min().item(),float(np.median(p['evals'])),p['evals'].max().item()],
                     median_final_polish_gain=np.median(p['final_polish_ll']),
                     max_final_polish_gain=np.max(p['final_polish_ll']),median_coarse_to_final_gain=np.median(p['coarse_to_final_ll']),
                     max_coarse_to_final_gain=np.max(p['coarse_to_final_ll']),median_start_spread=np.median(p['multistart_spread']),
                     max_start_spread=np.max(p['multistart_spread']),trial_replay_max_error=maxerr,independent_core_targets=prefixes)
    res=dict(n_responses=44550,mean_nll={k:-v.mean() for k,v in arr.items()},
             contrasts={f'{a}_over_{b}':paired(arr[a]-arr[b]) for a,b in [('free','blind'),('free','neutral'),('blind','neutral')]},
             participant_median_quartiles=summary,direction_identified_folds=fold_direction,direction_all_folds=allfolds,
             direction_participant_medians=person_direction,direction_participant_ratio=person_ratio,
             diagnostics=diagnostics,participants=rowlist,subjects=records)
    write(HERE/'results.json',res);np.savez_compressed(HERE/'heldout.npz',subjects=data.ids,**arr)
    print(json.dumps({k:v for k,v in res.items() if k not in ('participants','subjects','contrasts')},indent=1));
    for k,v in res['contrasts'].items():print(k,v['mean'],v['ci95'],v['p'],v['better'],v['tied'],v['worse'])

if __name__=='__main__':report()
