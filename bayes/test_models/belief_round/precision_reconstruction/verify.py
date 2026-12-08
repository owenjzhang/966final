"""Independent circular-filter and mixture replay, causal timing checks and action impulse diagnostics."""
import fit as m
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import vonmises
from core import reference

def direct():
    x=np.array([356.,5.2,351.,28.,72.,210.,198.,262.])
    cue=np.array([0.,-28.,3.,15.,-18.,9.,12.,-24.])
    grid=np.arange(360.)
    drift=np.exp(-.5*(m.circ(grid[:,None],grid)/15.)**2)
    drift/=drift.sum(axis=0)
    reward=reference._expected_reward_table((17.,))
    er=0.
    for durable in (False,True):
        for b in (.5,1.,2.):
            prior=np.full(360,1./360)
            origin=0.; ref=[]
            for t,beam in enumerate(x):
                dest=origin+b*cue[t]
                lik=np.exp(-.5*(m.circ(beam,grid+dest)/17.)**2)
                post=prior*lik
                with np.errstate(all="ignore"):
                    proposed=drift@(post/post.sum()); util=proposed@reward
                assert np.isfinite(util).all() and np.isclose(proposed.sum(),1)
                ref.append((reference.base.LOC_GRID[np.argmax(util)//2]+dest)%360)
                if durable:
                    prior,origin=proposed,dest
                else:
                    old=prior*np.exp(-.5*(m.circ(beam,grid)/17.)**2)
                    with np.errstate(all="ignore"):
                        prior=drift@(old/old.sum())
            ev=m.targets(x[None],cue[None],17.,b,durable)[0]
            er=max(er,float(np.max(abs(m.circ(ev,ref)))))
    assert er<1e-7
    return er

def strat(diff,mask):
    n=mask.sum((1,2))
    return dict(trials=int(n.sum()),participants=int((n>0).sum()),**m.paired((diff*mask).sum((1,2))[n>0]/n[n>0]))

def main():
    direct_error=direct()
    data=m.rich.inputs()[0]
    parent,anchors,arch=m.archive()
    rec=json.loads((m.HERE/"results.json").read_text())
    z=dict(np.load(m.HERE/"heldout.npz"))
    diff=z["ll_precise_durable"]-z["ll_precise_current"]
    pulse=[];pulse_minus=[];pulse_trans=[]
    max_target=max_ll=max_prob=0.
    for s,who in enumerate(rec["subjects"]):
        assert who["subject"]==data.ids[s]==z["subjects"][s]
        for f,fold in enumerate(who["folds"]):
            test=fold["test_blocks"]; assert test==[f,f+5,f+10]
            pars=parent[s]["folds"][f]
            x=np.array(pars["theta"]); h=anchors[s*5+f]["models"]["paddle"];x[15]=h["gain"]
            rows=m.rich.features(s,pars["noise_sd"])[0]
            pack,cues,resps,pm,_=m.prepare(s,f,rows,x,h)
            max_prob=max(max_prob,np.max(abs(resps.sum(axis=-1)-1)))
            obs,pad=data.obs[s,test,:-1],data.paddle[s,test,:-1]
            for a,p in fold["models"].items():
                kind="flat" if a=="flat_durable" else "reverse" if a=="reverse_durable" else "precise"
                b=p["beta"]; sd=p["sd"]; dur=a!="precise_current"
                cu=cues[kind][test]
                raw=m.targets(obs,cu,sd,b,dur)
                tar=m.circ(m.circ(raw,pad)+p["m"]*cues["precise"][test],0)
                tar[:,0]=rows[test,0,11]
                err=np.max(abs(m.circ(tar,z["target_"+a][s,test])))
                max_target=max(max_target,err)
                alternate=rows[test].copy()
                inside=np.clip(tar,-pack[test,:,1],pack[test,:,1])
                alternate[...,6]=inside
                alternate[...,7]=tar-inside
                alternate[...,8]=pack[test,:,2]*inside
                alternate[...,11]=tar
                parts=m.rich.distribution(alternate,x,8)
                terms=[pack[test,:,3+j]+vonmises.logpdf(np.deg2rad(alternate[...,0]-center),kap)+np.log(np.pi/180.)
                       for j,(_,center,kap) in enumerate(parts)]
                ll=logsumexp(terms,axis=0)
                max_ll=max(max_ll,np.max(abs(ll-z["ll_"+a][s,test])))
                if a=="precise_durable":
                    for sign,coll,use_dur in ((1,pulse,True),(-1,pulse_minus,True),(1,pulse_trans,False)):
                        delta=cu.copy();delta[:,34]+=sign*10
                        original=raw if use_dur else m.targets(obs,cu,sd,b,False)
                        changed=m.targets(obs,delta,sd,b,use_dur)
                        assert np.array_equal(original[:,:34],changed[:,:34])
                        d=m.circ(changed,original)
                        if not use_dur:
                            assert np.max(abs(d[:,35:]))==0
                        coll.append(d[:,34:39])
            if f==0:
                # Alter one completed landing while holding everything else fixed. Its own prior state is untouched.
                altered=rows.copy(); altered[2,40,0]+=33.
                pk,cc,posterior,*_=m.prepare(s,f,altered,x,h)
                assert np.array_equal(pk[2,:41,3:],pack[2,:41,3:])
                assert np.array_equal(cc["precise"][2,:41],cues["precise"][2,:41])
                assert np.array_equal(cc["precise"][:2],cues["precise"][:2])
                assert np.array_equal(cc["precise"][3:],cues["precise"][3:])
    assert max_target<1e-7 and max_ll<1e-7 and max_prob<1e-9
    sep=z["matched_lag_separation"]
    pos=np.concatenate(pulse);neg=np.concatenate(pulse_minus);trans=np.concatenate(pulse_trans)
    prevmove=1-z["prior_stay_mass"]
    qr=np.divide(z["precision_mass"],prevmove,out=np.zeros_like(prevmove),where=prevmove>1e-7)
    qualifies=prevmove>.75
    med=float(np.median(qr[qualifies]))
    strata={}
    for key,mask in (("gap_over_1",sep>1),("gap_at_most_1",sep<=1),("cue_positive_over5",z["precise_cue"]>5),
                     ("cue_negative_below_minus5",z["precise_cue"]<-5),("likely_stay",prevmove<.25),
                     ("likely_move_high_precision",qualifies&(qr>med)),("likely_move_low_precision",qualifies&(qr<=med))):
        strata[key]=strat(diff,mask)
    cat={}
    for a in m.ARMS:
        pars=[f["models"][a] for p in rec["subjects"] for f in p["folds"]]
        cat[a]={k:dict((str(u),int(c)) for u,c in zip(*np.unique([q[k] for q in pars],return_counts=True))) for k in ("sd","beta","m")}
    out=dict(max_direct_observer_degrees=direct_error,max_replayed_target_degrees=float(max_target),
             max_independent_log_density_error=float(max_ll),max_responsibility_sum_error=float(max_prob),
             max_parent_log_density_error=max(s["max_archive_error"] for s in rec["subjects"]),
             first_row_exact_across_all_models=True,preceding_landing_timing_and_block_independence=True,
             matched_separation=dict(mean=float(sep.mean()),median=float(np.median(sep)),p99=float(np.quantile(sep,.99)),
                                     over1=int((sep>1).sum()),gt_half=int((sep>.5).sum())),
             mean_abs_precision_cue=float(abs(z["precise_cue"]).mean()),precision_cue_quantiles=np.quantile(abs(z["precise_cue"]),[.5,.9,.99]).tolist(),
             high_precision_cutoff_conditional_on_likely_move=med,strata=strata,selection=cat,mean_signed_impulse=
             dict(durable_plus=pos.mean(axis=0).tolist(),durable_minus=neg.mean(axis=0).tolist(),transient_plus=trans.mean(axis=0).tolist()))
    m.write(m.HERE/"checks.json",out)
    print({k:v for k,v in out.items() if k not in ("strata","selection")})
if __name__=="__main__":
    main()
