"""Participant-paired comparisons and independent checks of exact normalized predictions."""
from evaluate import HERE,WORK,ARMS,c,np,json,write,categories,targets,exponents
from scipy.stats import t as student


def summarize(v,n=None):
    v=np.asarray(v);v=v[np.isfinite(v)]
    mean=float(v.mean());se=v.std(ddof=1)/np.sqrt(v.size);h=student.ppf(.975,v.size-1)*se
    return dict(mean=mean,ci95=[mean-h,mean+h],p=2.*student.sf(abs(mean/se),v.size-1) if se else 1.,
                better=int((v>1e-10).sum()),tied=int((abs(v)<=1e-10).sum()),worse=int((v< -1e-10).sum()),
                n_participants=v.size,n_trials=n,participant_gains=v.tolist())


def paired(delta,mask=None):
    if mask is None: return summarize(delta.mean(axis=(1,2)),delta.size)
    counts=mask.sum(axis=(1,2));totals=(delta*mask).sum(axis=(1,2))
    return summarize(np.divide(totals,counts,out=np.full(counts.shape,np.nan),where=counts>0),int(counts.sum()))


def geometry_check():
    paddle=np.array([[350.,55.,55.,55.],[345.,20.,20.,20.],[0.,180.,180.,180.],[0.,30.,30.,30.]])
    beam=np.array([[350.,15.,75.,15.],[345.,75.,75.,75.],[0.,80.,80.,80.],[0.,310.,310.,310.]])
    w=np.full(paddle.shape,60.)
    sign=c.features(beam,paddle,w)['sign']
    assert np.array_equal(sign[:,2],[1,-1,0,0]) and (sign[:,:2]==0).all()
    neutral=c.trajectory(beam[0,:3],17.,np.ones(3))
    tilted=c.trajectory(beam[0,:3],17.,np.array([1.,1.,2.]))
    assert np.array_equal(neutral[:2],tilted[:2]) and neutral[2]!=tilted[2]
    return dict(wrap_overshot_deg=sign[0,2].item(),wrap_undershot_deg=sign[1,2].item(),
                neutral_target_deg=neutral[2],literal_over_target_deg=tilted[2])


def verify(arr,records):
    data,archive=c.inputs();base_error=0.;score_error=0.;prefixes=0;normal_error=0.
    for i,row in enumerate(records):
        obs,paddle,width=data.obs[i],data.paddle[i],data.width[i]
        kind=categories(c.features(obs,paddle,width))
        for f,fold in enumerate(row['folds']):
            _,test=c.fold_masks(f);testidx=np.flatnonzero(test)
            sd,params=fold['sd'],fold['params']
            for arm,model in fold['models'].items():
                q=model['q'];imm=arm.startswith('immediate')
                aim=targets(obs[test],kind[test],sd,q,imm)
                rebuilt=c.paper_score(obs[test],paddle[test],aim,params)
                score_error=max(score_error,np.max(abs(rebuilt-arr[arm][i,test])))
                if arm in ('candidate','immediate','neutral','literal_reverse'):
                    b=testidx[0];betas=exponents(q)
                    mem=exponents((q[0],q[1],0)) if imm else betas
                    for t in (2,17,80):
                        seq=mem[kind[b,:t+1]].copy();seq[-1]=betas[kind[b,t]]
                        ub,ids=np.unique(seq,return_inverse=True)
                        cp=c.engine.ideal_locations(obs[b,:t+1],ids.astype(np.uint8),c.engine.constant_noise(sd,ub))
                        assert cp[-1]==aim[0,t]
                        prefixes+=1
                if arm=='neutral':
                    par=[params[k] for k in c.engine.PARAM_NAMES]
                    for j,b in enumerate(testidx):
                        ordinary=c.engine.ideal_locations(obs[b],data.hit[i,b],c.engine.constant_noise(sd))
                        old=c.engine.block_log_likelihood(obs[b],paddle[b],ordinary,par)
                        base_error=max(base_error,np.max(abs(old-arr[arm][i,b])))
            # Integrate a normalized predictive motor mixture over the whole response circle.
            angle=np.arange(0.,360.,.1)
            b=testidx[0];p0=paddle[b,5];beam=obs[b,5]
            xx=np.broadcast_to([beam,beam],(angle.size,2));pp=np.stack([np.full_like(angle,p0),angle],axis=1)
            val=c.paper_score(xx,pp,np.full((angle.size,1),132.4),params)
            normal_error=max(normal_error,abs(np.exp(val).sum()*.1-1.))
    assert score_error<1e-10 and base_error<1e-8 and normal_error<1e-10
    return dict(heldout_replay_max_error=score_error,exact_archived_response_error=base_error,
                motor_density_integral_max_error=normal_error,exact_core_prefixes=prefixes,synthetic=geometry_check())


def aggregate():
    data,archive=c.inputs();records=[];arr={k:[] for k in (*ARMS,'kind','severity_bin')}
    for i in range(30):
        records.append(json.loads((WORK/f'{i:02}.json').read_text()))
        with np.load(WORK/f'{i:02}.npz') as z:
            for k in arr: arr[k].append(z[k])
    arr={k:np.stack(v) for k,v in arr.items()}
    assert [r['subject'] for r in records]==data.ids
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in arr.values())
    pairs=[('candidate','rival'),('reverse','rival'),('free','rival'),('candidate','reverse'),('straddle','rival'),
           ('literal','neutral'),('literal_reverse','neutral'),('literal','literal_reverse'),('rival','neutral'),
           ('candidate','neutral'),('free','neutral'),('candidate','immediate'),('candidate','immediate_at_candidate'),('immediate','rival')]
    contrasts={f'{a}_over_{b}':paired(arr[a]-arr[b]) for a,b in pairs}
    deltas=arr['candidate']-arr['rival'];kind=arr['kind'];bins=arr['severity_bin']
    strat={}
    for j,name in enumerate(('no_previous_miss','unclassified_miss','over','under')):
        strat[name]=paired(deltas,kind==j)
    for j in range(3):
        strat[f'severity_bin_{j+1}']=paired(deltas,bins==j)
        for idx,name in [(2,'over'),(3,'under')]:
            strat[f'{name}_severity_bin_{j+1}']=paired(deltas,(bins==j)&(kind==idx))
    # Each participant contributes equally; balance signs before combining overlap bins.
    values=[];overlap_n=0
    for i in range(30):
        scores=[];weights=[]
        for j in range(3):
            sets=[deltas[i][(bins[i]==j)&(kind[i]==idx)] for idx in (2,3)]
            w=min(len(v) for v in sets)
            if w:
                scores.append(np.mean([v.mean() for v in sets]));weights.append(w);overlap_n+=2*w
        values.append(np.average(scores,weights=weights) if weights else np.nan)
    strat['severity_balanced_over_under']=summarize(values)
    strat['severity_balanced_over_under']['matched_effective_trials']=overlap_n
    params={}
    for arm in ('candidate','rival','reverse','free','straddle','immediate'):
        beta=np.array([[r['models'][arm]['exponents'] for r in row['folds']] for row in records]);typ=np.median(beta,axis=1)
        def counts(v):
            h,o,u=v.T
            return dict(over_gt_under=int((o>u).sum()),under_gt_over=int((o<u).sum()),equal=int((o==u).sum()),
                        strict_over_gt_one_gt_under=int(((o>1)&(u<1)).sum()),both_gt_one=int(((o>1)&(u>1)).sum()),
                        both_lt_one=int(((o<1)&(u<1)).sum()),median_exponents=np.median(v,axis=0).tolist(),
                        exponent_quartiles=np.quantile(v,[.25,.75],axis=0).tolist())
        # Medians of the paired coefficient, rather than marginal medians, determine direction stability.
        z=np.array([[r['models'][arm]['log2_coefficients'][2] for r in row['folds']] for row in records])
        zmed=np.median(z,axis=1)
        params[arm]=dict(folds=counts(beta.reshape(-1,3)),subject_marginal_medians=counts(typ),
                         median_z_across_person_medians=np.median(zmed),positive_z_subjects=int((zmed>0).sum()),
                         negative_z_subjects=int((zmed<0).sum()),zero_z_subjects=int((zmed==0).sum()),
                         simultaneous_strict_in_3_or_more_folds=int((((beta[:,:,1]>1)&(beta[:,:,2]<1)).sum(axis=1)>=3).sum()),
                         per_person_median_exponents=typ.tolist(),per_person_median_z=zmed.tolist())
    small={}
    for value,label in ((2,'over'),(3,'under')):
        n=np.array([[(kind[i,c.fold_masks(f)[0]]==value).sum() for f in range(5)] for i in range(30)])
        pos=np.array([[r['models']['candidate']['q'][2]>0 for r in row['folds']] for row in records])
        small[label]=dict(heldout=int((kind==value).sum()),training_min=int(n.min()),median=float(np.median(n)),
                          zero_folds=int((n==0).sum()),fewer_than_five_folds=int((n<5).sum()),
                          positive_z_in_zero=int((pos&(n==0)).sum()),positive_z_in_lt5=int((pos&(n<5)).sum()))
    checks=verify(arr,records)
    np.savez_compressed(HERE/'heldout.npz',subjects=data.ids,**arr)
    write(HERE/'checks.json',checks)
    write(HERE/'results.json',dict(n_responses=44550,primary='candidate_over_rival',mean_nll={k:-arr[k].mean() for k in ARMS},
                                   contrasts=contrasts,severity_and_cue_diagnostics=strat,parameters=params,frequency=small,subjects=records))
    for k,r in contrasts.items(): print(k,round(r['mean'],6),np.round(r['ci95'],6),r['better'],r['tied'],r['worse'],round(r['p'],5))
    print('loss', {k:-arr[k].mean() for k in ARMS},'counts',small,'free',params['free'],'checks',checks)

if __name__=='__main__': aggregate()
