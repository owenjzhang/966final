"""Aggregate held-out observations and independently replay the fitted models."""
from evaluate import (HERE, WORK, ARMS, ARCH, FOLD, engine, inputs, json, np, write,
                      decoder, covariates, weights, trajectory)
from scipy.stats import t as student


def paired(x,mask=None):
    if mask is None: mask=np.ones(x.shape,bool)
    n=mask.sum(axis=(1,2)); ok=n>0
    values=(x*mask).sum(axis=(1,2))[ok]/n[ok]
    mean=values.mean();se=values.std(ddof=1)/np.sqrt(len(values));half=student.ppf(.975,len(values)-1)*se
    return dict(mean=mean,ci95=[mean-half,mean+half],p=2.*student.sf(abs(mean/se),len(values)-1) if se else 1.,
                positive=int((values>1e-10).sum()),tie=int((abs(values)<=1e-10).sum()),negative=int((values< -1e-10).sum()),
                participants=len(values),n_responses=int(n.sum()),participant_deltas=values.tolist())


def independently_predict(obs,ret,read):
    betas=np.unique(np.r_[ret[:-1],read[-1]])
    assert len(betas)<=8
    code=np.searchsorted(betas,np.r_[ret[:-1],read[-1]]).astype(np.uint8)
    return code,tuple(betas)


def summarize():
    data,_,_=inputs()
    rec=[json.loads((WORK/f'{i:02}.json').read_text()) for i in range(30)]
    with np.load(WORK/'00.npz') as z: arr={k:[] for k in z.files}
    for i in range(30):
        with np.load(WORK/f'{i:02}.npz') as z:
            for k in arr: arr[k].append(z[k])
    arr={k:np.stack(v) for k,v in arr.items()}
    assert all(x.shape==(30,15,99) and np.isfinite(x).all() for x in arr.values())
    assert [r['subject'] for r in rec]==data.ids
    with np.load(ARCH/'observer_heldout.npz') as z:
        baseline_error=np.max(abs(z['one_gain_two_widths']-arr['neutral']))
        assert np.array_equal(z['subjects'],data.ids) and baseline_error<1e-8
    contrasts=[('stored','immediate'),('stored','main'),('immediate','main'),('main','neutral'),('stored','neutral'),
               ('positive','negative'),('stored','lagged'),('lagged','main'),('stored_at_immediate','immediate')]
    results={f'{a}_over_{b}':paired(arr[a]-arr[b]) for a,b in contrasts}
    code=arr['code'].astype(np.uint8)
    eligible=code!=24
    miss=data.hit[:,:,:-1]==0
    high=((code//2)%2).astype(bool)&eligible
    previous=np.zeros_like(miss);previous[:,:,1:]=(miss&high)[:,:,:-1]
    mask={'current_catch':(~miss)&eligible,'current_innovation_le5':(arr['innovation']<=5)&eligible,
          'first_catch_following_high_precision_miss':previous&~miss,'current_high_precision_miss':miss&high,
          'current_low_precision_miss':miss&~high&eligible}
    matched=arr['stored_at_immediate']-arr['immediate']
    diag={k:paired(matched,m) for k,m in mask.items()}
    params={}
    for arm in ('main','stored','immediate','lagged'):
        par=np.array([[f['models'][arm]['coeff'] for f in s['folds']] for s in rec]);d=par[:,:,3]
        typical=np.median(d,axis=1)
        params[arm]=dict(interaction_median=float(np.median(typical)),positive=int((typical>0).sum()),
                         zero=int((typical==0).sum()),negative=int((typical<0).sum()),
                         median_coefficients=np.median(np.median(par,axis=1),axis=0).tolist(),
                         interaction_bounds=int((abs(d)==2).sum()),participant_medians=typical.tolist())
    angular=abs(engine.circ_diff(arr['aim_matched_stored'],arr['aim_matched_immediate']))
    meta=dict(mean=angular.mean(),q90=float(np.quantile(angular,.9)),q99=float(np.quantile(angular,.99)),
              proportion_identical=(angular<1e-9).mean())
    allchecks=dict(baseline_max_error=baseline_error,causal_future_perturbation_max_error=0.,prefixes_verified=0,
                   all_score_replay_max_error=0.)
    for i,row in enumerate(rec):
        obs,paddle,hit=data.obs[i],data.paddle[i],data.hit[i]
        for f,fold in enumerate(row['folds']):
            test=FOLD==f
            sd,gate,theta=fold['sd'],fold['gate'],fold['theta']
            ordinary,recode,_,_,_,_=covariates(obs,paddle,hit,sd,gate,theta,~test)
            assert np.array_equal(code[i,test],recode[test])
            cx=code[i,test]; ox=obs[test,:-1]
            score=decoder(obs[test],paddle[test],gate,theta)[0]
            for arm in ARMS:
                mode=arm if arm in ('immediate','lagged') else 'stored'
                coeff=fold['models'][arm]['coeff']
                aims=trajectory(ox,cx,sd,coeff,mode)
                err=np.max(abs(score(aims)-arr[arm][i,test]))
                allchecks['all_score_replay_max_error']=max(err,allchecks['all_score_replay_max_error'])
                if arm in ('stored','immediate','lagged'):
                    ret,read=weights(tuple(coeff),mode)
                    for t in (1,3,6):
                        c=cx[0,:t+1]
                        which,b=independently_predict(ox[0,:t+1],ret[c],read[c])
                        manual=engine.ideal_locations(ox[0,:t+1],which,engine.constant_noise(sd,b))[-1]
                        assert manual==aims[0,t]
                        allchecks['prefixes_verified']+=1
            # Change X_t and all subsequent paddles. P_t precision remains identical.
            t=10
            q=paddle.copy();q[test,t+1:]=(q[test,t+1:]+89.)%360.
            o=obs.copy();o[test,t:]=(o[test,t:]+73.)%360.
            _,a,pr,_,_,_=covariates(o,q,hit,sd,gate,theta,~test)
            prior=arr['precision_probability'][i,test,:t+1]
            diff=float(np.max(abs(pr[test,:t+1]-prior)))
            allchecks['causal_future_perturbation_max_error']=max(diff,allchecks['causal_future_perturbation_max_error'])
    assert allchecks['all_score_replay_max_error']<1e-8 and allchecks['causal_future_perturbation_max_error']<1e-12
    write(HERE/'checks.json',allchecks)
    write(HERE/'results.json',dict(n_responses=44550,primary='stored_over_immediate',contrasts=results,matched_diagnostics=diag,
                                   mean_nll={k:-arr[k].mean() for k in ARMS},parameters=params,matched_target_difference_deg=meta,
                                   subjects=rec))
    np.savez_compressed(HERE/'heldout.npz',subjects=data.ids,**arr)
    for grp in (results,diag):
        for k,r in grp.items(): print(k,round(r['mean'],6),np.round(r['ci95'],6),r['positive'],r['tie'],r['negative'],r['p'],r['n_responses'])
    print(params['stored'],meta,allchecks)

if __name__=='__main__': summarize()
