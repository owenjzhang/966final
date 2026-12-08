from evaluate import ARCH, HERE, WORK, engine, inputs, json, np, write
from scipy.stats import t as student


def paired(scores, mask=None):
    if mask is None:
        mask=np.ones(scores.shape,dtype=bool)
    n=mask.sum(axis=(1,2))
    keep=n>0
    v=np.where(mask,scores,0.).sum(axis=(1,2))[keep]/n[keep]
    mean=v.mean()
    se=v.std(ddof=1)/len(v)**.5
    half=student.ppf(.975,len(v)-1)*se
    return dict(mean=mean,ci95=[mean-half,mean+half],se=se,p=2.*student.sf(abs(mean/se),len(v)-1) if se else 1.,
                positive=int((v>1e-10).sum()),ties=int((abs(v)<=1e-10).sum()),negative=int((v< -1e-10).sum()),
                participants=len(v),trials=int(n.sum()),participant_deltas=v.tolist())


def aggregate():
    data=inputs()[0]
    with np.load(WORK/'00.npz') as first:
        keys=first.files
    arr={k:[] for k in keys}
    arr['policy_trace']=[]
    records=[]
    for i in range(30):
        record=json.loads((WORK/f'{i:02}.json').read_text())
        assert record['subject']==data.ids[i]
        policy=json.loads((WORK/f'policy-{i:02}.json').read_text())
        for f,rec in enumerate(record['folds']):
            rec['models']['policy_trace']=policy[f]
        records.append(record)
        with np.load(WORK/f'{i:02}.npz') as pack:
            for k in keys:
                arr[k].append(pack[k])
        arr['policy_trace'].append(np.load(WORK/f'policy-{i:02}.npy'))
    arr={k:np.stack(v) for k,v in arr.items()}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in arr.values())
    with np.load(ARCH/'observer_heldout.npz') as prior:
        assert np.array_equal(prior['subjects'],data.ids)
        baseline_error=np.max(abs(prior['one_gain_two_widths']-arr['baseline']))
        assert baseline_error<1e-8
    matched=arr['durable_at_immediate']-arr['immediate']
    hit=data.hit[:,:,:-1].astype(bool)
    last=np.maximum.accumulate(np.where(~hit,np.arange(99),-1000),axis=2)
    since=np.arange(99)-last
    movement=np.full(hit.shape,np.nan)
    movement[:,:,1:]=abs(engine.circ_diff(data.paddle[:,:,1:-1],data.paddle[:,:,:-2]))
    err=np.full(hit.shape,np.nan)
    err[:,:,1:]=abs(engine.circ_diff(data.paddle[:,:,:-2],data.obs[:,:,:-2]))
    masks={'at_current_miss':since==0,'one_intervening_hit':since==1,'two_intervening_hits':since==2,
           'three_or_more_intervening_hits':(since>=3)&(last>=0),'first_hit_moved_le_2':(since==1)&(movement<=2),
           'first_hit_moved_gt_2':(since==1)&(movement>2),'first_hit_previous_error_30_to_60':(since==1)&(err>=30)&(err<=60)}
    spec=[('durable','immediate'),('durable_at_immediate','immediate'),('immediate','baseline'),('durable','baseline'),
          ('policy_trace','immediate'),('durable','policy_trace')]
    contrasts={f'{a}_over_{b}':paired(arr[a]-arr[b]) for a,b in spec}
    summaries={}
    for arm in ('durable','immediate','policy_trace'):
        beta=np.array([[f['models'][arm]['beta'] for f in r['folds']] for r in records])
        med=np.median(beta,axis=1)
        summaries[arm]=dict(median_beta=float(np.median(med)),below_1=int((med<1).sum()),at_1=int((med==1).sum()),
                            above_1=int((med>1).sum()),boundary_folds=int(((beta==.25)|(beta==4)).sum()))
    rho=np.array([[f['models']['policy_trace']['rho'] for f in r['folds']] for r in records])
    summaries['policy_trace']['folds_by_rho']={str(v):int((rho==v).sum()) for v in (0.,.25,.5,.75)}
    np.savez_compressed(HERE/'heldout.npz',subjects=data.ids,**arr)
    result=dict(n_trials=44550,participants=30,primary='durable_over_immediate',mean_nll={k:-v.mean() for k,v in arr.items() if not k.startswith('aim_')},
                contrasts=contrasts,matched_delay_diagnostics={k:paired(matched,m) for k,m in masks.items()},
                subject_parameter_summary=summaries,baseline_max_abs_error=baseline_error,subjects=records)
    write(HERE/'results.json',result)
    for group in ('contrasts','matched_delay_diagnostics'):
        for k,v in result[group].items():
            print(k,v['trials'],round(v['mean'],6),np.round(v['ci95'],6),v['positive'],v['ties'],v['negative'],round(v['p'],5))
    print(summaries,result['mean_nll'])

if __name__=='__main__':
    aggregate()
