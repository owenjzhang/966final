"""Width-specific Bayesian displacement and beam-error gains without a threshold."""
from evaluate import *

def dispatch(fn, rows, wide, x):
    terms=np.zeros(len(rows))
    g=np.zeros(7)
    total=0.
    for j,flag in enumerate((False,True)):
        ix=(wide==flag)
        if not np.any(ix): continue
        coords=[0,1,2,3+2*j,4+2*j]
        ll,d,per=evaluate(fn,rows[ix],x[coords])
        total+=ll
        g[coords]+=d
        terms[ix]=per
    return total,g,terms

def run():
    fn=native()
    data=engine.load_data()
    parents=json.loads((HERE/"results.json").read_text())["subjects"]
    archive=np.load(HERE/"heldout.npz")
    trial=np.zeros((30,15,99))
    people=[]
    abs_err=np.abs(engine.circ_diff(data.obs[:,:,:-1],data.paddle[:,:,:-1]))
    max_reconstruction_error=0.
    for i,parent in enumerate(parents):
        assert parent["subject"]==data.ids[i]
        obs,loc=data.obs[i],data.paddle[i]
        actual=engine.circ_diff(loc[:,1:],loc[:,:-1])
        e=engine.circ_diff(obs[:,:-1],loc[:,:-1])
        wide=data.width[i,:,:-1]>90
        np.testing.assert_allclose(data.width[i,:,:-1],np.where(wide,120.,60.))
        ideals={}
        folds=[]
        for f,rec in enumerate(parent["folds"]):
            held=FOLD==f
            assert rec["test_blocks"]==np.flatnonzero(held).tolist()
            sd0=rec["models"]["null"]["noise_sd"]
            p=rec["models"]["underreach"]
            initial=np.array([np.log(p["sigma_resp"]),p["p_stay_lapse"],np.log(reference.kappa_from_sd(p["move_sd_deg"])),p["bayes_gain"],0.])
            best=(-np.inf,None,None)
            for sd in dict.fromkeys([sd0,float(np.clip(.65*sd0,2,60)),float(np.clip(1.5*sd0,2,60)),8.,20.,40.]):
                if sd not in ideals: ideals[sd]=calc_ideal(obs,loc,sd)
                r=rows_for(e,actual,ideals[sd],e)[~held].reshape(-1,5)
                w=wide[~held].ravel()
                # Shared-gain fit provides well-defined gains if width is absent in training.
                _,pooled=fit(fn,r,initial,"linear")
                pooled7=pooled[[0,1,2,3,4,3,4]]
                seeds=[pooled7,initial[[0,1,2,3,4,3,4]]]
                def obj(x):
                    ll,g,_=dispatch(fn,r,w,x)
                    return -ll/len(r),-g/len(r)
                # Frozen/absent group keeps its pooled value even if another start wins.
                bounds=[*BOUNDS,(0.,1.),(0.,1.)]
                for j,flag in enumerate((False,True)):
                    if np.any(w==flag): continue
                    for k in [3+2*j,4+2*j]:
                        bounds[k]=(pooled7[k],pooled7[k])
                        for seed in seeds: seed[k]=pooled7[k]
                for seed in seeds:
                    opt=minimize(obj,seed,bounds=bounds,jac=True,method="L-BFGS-B",options=dict(ftol=2e-11,gtol=1e-6,maxls=40,maxiter=160))
                    for ll,xx in [(-opt.fun*len(r),opt.x),(dispatch(fn,r,w,seed)[0],seed)]:
                        if ll>best[0]: best=ll,sd,xx.copy()
            ll,sd,x=best
            assert ll>=p["train_ll"]-.0001
            rows=rows_for(e,actual,ideals[sd],e)[held].reshape(-1,5)
            terms=dispatch(fn,rows,wide[held].ravel(),x)[2].reshape(3,99)
            trial[i,held]=terms
            response=[np.exp(x[0]),x[1],reference.sd_from_kappa(np.exp(x[2]))]
            for k,b in enumerate(np.flatnonzero(held)):
                aim=loc[b,:-1]+np.where(wide[b],x[5],x[3])*ideals[sd][b]+np.where(wide[b],x[6],x[4])*e[b]
                exact=engine.block_log_likelihood(obs[b],loc[b],np.r_[aim,0],response)
                max_reconstruction_error=max(max_reconstruction_error,float(abs(exact-terms[k]).max()))
            folds.append(dict(fold=f,test_blocks=rec["test_blocks"],noise_sd=sd,sigma_resp=response[0],p_stay_lapse=response[1],move_sd_deg=response[2],bayes_narrow=x[3],beam_narrow=x[4],bayes_wide=x[5],beam_wide=x[6],train_ll=ll,heldout_loss=float(-terms.mean()),training_narrow=int((~wide[~held]).sum()),training_wide=int(wide[~held].sum())))
        people.append(dict(subject=parent["subject"],loss=float(-trial[i].mean()),folds=folds))
        print(i+1,flush=True)
    assert max_reconstruction_error<1e-8
    repair=archive["repair"]
    mask=(abs_err>=20)&(abs_err<=80)
    delta=repair-trial
    summary=dict(control_loss=float(-trial.mean()),repair_over_control=paired(delta.mean(axis=(1,2))),absolute_error_20_to_80_count=int(mask.sum()),absolute_error_20_to_80=paired((delta*mask).sum(axis=(1,2))/mask.sum(axis=(1,2))),max_core_reconstruction_error=max_reconstruction_error)
    (HERE/"width_control_results.json").write_text(json.dumps(dict(summary=summary,subjects=people),allow_nan=False,indent=1)+"\n")
    np.savez_compressed(HERE/"width_control_heldout.npz",subjects=data.ids,control=trial)
    print(summary)
if __name__=="__main__":run()
