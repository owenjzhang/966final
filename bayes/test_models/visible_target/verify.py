"""Independent held-out replay, gradient checks and prespecified diagnostics."""
from evaluate import HERE, BAYES, ARMS, BLOCK, SCORES, inputs, engine, rule, score, native, features, paired, build
import csv
import json
from collections import Counter
import numpy as np
from scipy.special import expit, i0e, logsumexp
from scipy.stats import vonmises

def delta(a,b):
    return (a-b+180)%360-180

def exact_components(r,x,arm):
    p=expit(np.clip(np.einsum("...j,j->...",r[...,1:6],x[:5]),-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
    shift=np.einsum("...j,j->...",r[...,6:9],x[5:8])
    if arm=="smooth" and x[13]>-25:
        shift=shift+expit(x[13]+x[14]*r[...,13])*delta(r[...,9],shift)
    mu=np.sign(shift)*np.sqrt(shift**2+np.exp(2*x[8]))
    w=expit(x[13]) if arm not in ("a2","refit","smooth") and x[13]>-25 else 0.
    scale=np.exp(x[9])*(1+np.abs(mu)/15)**x[12]
    target={"lag":r[...,10],"analog":mu,"ideal_target":r[...,11],"edge":r[...,12],"scaled_beam":r[...,9]*x[15]}.get(arm,r[...,9])
    return [(1-p,0,3283.),(p*(1-w)*expit(-x[11]),mu,3283/(1+scale**2)),
            (p*(1-w)*expit(x[11]),mu,3283/(1+(scale*np.exp(x[10]))**2)),
            (p*w,target,3283/(1+np.exp(2*x[14])))]
def scipymix(comp,y):
    with np.errstate(divide="ignore"):
        return logsumexp([np.log(q)+vonmises.logpdf(np.deg2rad(y-m),k)+np.log(np.pi/180) for q,m,k in comp],axis=0)
def event_prob(comp,beam):
    # Gauss-Legendre integration of the normalized density around the target.
    nodes,weights=np.polynomial.legendre.leggauss(20)
    prob=np.zeros_like(beam)
    for q,m,k in comp:
        c=np.cos(np.deg2rad(beam[...,None]+3*nodes-np.asarray(m)[...,None]))-1
        density=np.exp(np.asarray(k)[...,None]*c)/(360*i0e(np.asarray(k)[...,None]))
        prob+=q*3*(density@weights)
    return prob
def desc(v):
    v=np.asarray(v)
    return dict(median=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)))
def subset_effect(d,mask):
    n=mask.sum(axis=(1,2))
    personal=(d*mask).sum(axis=(1,2))[n>0]/n[n>0]
    return {"n_responses":int(np.sum(mask)),"n_subjects":int((n>0).sum()),"trial_mean":float(d[mask].mean()),
            "subject_weighted":paired(personal)}
def main():
    build()
    data,trials,base,a2,paper=inputs()
    result=json.loads((HERE/"results.json").read_text())
    with np.load(HERE/"heldout.npz") as archive:logs={k:archive[k] for k in archive.files}
    probabilities={name:np.zeros((30,15,99)) for name in ("a2","beam","analog","ideal_target","scaled_beam","smooth")}
    fold_rows=[]; gradient_max=0; replay=0; feature_max=0; norm=0; exact_a2=0; paper_replay=0; masses=0
    assert list(logs["subjects"])==data.ids
    for s,subject in enumerate(result["subjects"]):
        for f,rec in enumerate(subject["folds"]):
            test=BLOCK==f
            r,prior,loc=features(s,rec["noise_sd"])
            r=r[test]
            obs=data.obs[s,test]; paddle=data.paddle[s,test]
            previous=np.concatenate([obs[:,:1],obs[:,:-2]],axis=1)
            beam=delta(obs[:,:-1],paddle[:,:-1]); outcome=delta(paddle[:,1:],paddle[:,:-1])
            feature_max=max(feature_max,np.max(abs(delta(previous,paddle[:,:-1])-r[...,10])),np.max(abs(outcome-r[...,0])),
                            np.max(abs(beam-r[...,9])),np.max(abs(delta(loc[test,:-1],paddle[:,:-1])-r[...,11])))
            orig=np.r_[rule.inner(base,a2["params"][s][f]),-30,0,1]
            rows=(r[...,0].ravel(),r[...,1:6].reshape(-1,5),r[...,6:9].reshape(-1,3),r[...,9].ravel())
            exact_a2=max(exact_a2,np.max(abs(rule.log_density(base,orig[:13],rows)-logs["a2"][s,test].ravel())))
            record={"subject":subject["subject"],"fold":f}
            for name in ("a2",*ARMS):
                x=orig if name=="a2" else np.array(rec["models"][name]["theta"])
                comp=exact_components(r,x,name); ll=scipymix(comp,outcome)
                replay=max(replay,np.max(abs(ll-logs[name][s,test])))
                masses=max(masses,np.max(np.abs(sum(q for q,m,k in comp)-1)))
                assert all(np.min(k)>0 and np.max(k)<=3283 for q,m,k in comp)
                if s==0 and f==0:
                    grid=np.arange(-180,180,.1)
                    # Independent integral for every arm and three different feature rows.
                    for t in (0,35,98):
                        rowcomp=[tuple(np.broadcast_to(a,outcome.shape)[0,t] for a in triplet) for triplet in comp]
                        norm=max(norm,abs(np.exp(scipymix(rowcomp,grid)).sum()*.1-1))
                if name in probabilities:probabilities[name][s,test]=event_prob(comp,beam)
                if s==0 and f==0 and name!="a2":
                    # Off-bound coordinates to exercise interior derivatives including free gain.
                    v=orig.copy();v[13:]=[-1.2, .55 if name=="smooth" else 1.6,.85]
                    rr=r.reshape(-1,14)[:85]; ix=ARMS.index(name); _,grad,_=score(rr,v,ix)
                    for j in range(len(v)):
                        d=np.zeros_like(v); d[j]=1e-6
                        numerical=(score(rr,v+d,ix)[0]-score(rr,v-d,ix)[0])/(2e-6)
                        gradient_max=max(gradient_max,abs(numerical-grad[j])/len(rr))
                record[name+"_nll"]=-ll.mean()
                if name!="beam":record["beam_gain_over_"+name]=(logs["beam"][s,test]-ll).mean()
            for name in ("paper","paper_beam","paper_ideal"):
                # Score baseline with shared engine, then mix against an independently evaluated stay+added target.
                q=paper[s]["folds"][f]; p=q["params"]; sd=q["noise_sd"]
                ideal=np.array([engine.ideal_locations(o,h,engine.constant_noise(sd)) for o,h in zip(obs,data.hit[s,test])])
                old=np.stack([engine.block_log_likelihood(o,y,i,[p[k] for k in engine.PARAM_NAMES]) for o,y,i in zip(obs,paddle,ideal)])
                if name=="paper":ll=old
                else:
                    from scipy.special import erf
                    moving=(1-p["p_stay_lapse"])*erf(abs(beam)/(np.sqrt(2)*p["sigma_resp"]))/erf(180/(np.sqrt(2)*p["sigma_resp"]))
                    a,b=rec["models"][name]["extra_theta"]; w=expit(a) if a>-25 else 0.
                    target=beam if name=="paper_beam" else delta(ideal[:,:-1],paddle[:,:-1])
                    replacement=scipymix([(1-moving,0,3283),(moving,target,3283/(1+np.exp(2*b)))],outcome)
                    ll=np.logaddexp(np.log1p(-w)+old,(np.log(w) if w else -np.inf)+replacement)
                paper_replay=max(paper_replay,np.max(abs(ll-logs[name][s,test])))
                record[name+"_nll"]=-ll.mean()
            fold_rows.append(record)
    assert replay<2e-9 and paper_replay<2e-8 and gradient_max<1e-6 and norm<1e-10 and feature_max<1e-10 and exact_a2<2e-9
    with (HERE/"folds.csv").open("w") as f:
        w=csv.DictWriter(f,fold_rows[0]);w.writeheader();w.writerows(fold_rows)
    refs={"tolerance_zone":np.array([p["heldout_log_loss"] for p in json.loads((BAYES/"models/tolerance_zone/results.json").read_text())["subjects"]])}
    with np.load(BAYES/"test_models/proposal_round/regret_policy/scatter_heldout.npz") as a:
        assert list(a["subjects"])==data.ids
        refs["proposal_round"]=-a["repair"].mean(axis=(1,2))
    previous={k:dict(loss=float(d.mean()),gain=paired(d+logs["beam"].mean(axis=(1,2)))) for k,d in refs.items()}
    ang=abs(delta(logs["beam_error"],logs["ideal"])); landing=abs(delta(logs["beam_error"],logs["a2_anchor"]))
    flags={"all":np.ones_like(ang,dtype=bool),"beam_to_ideal_gt10":ang>10,"beam_to_analog_gt10":landing>10,"both_gt10":(ang>10)&(landing>10)}
    effects={label:{name:subset_effect(logs["beam"]-logs[name],mask) for name in ("a2","analog","lag","ideal_target","smooth","scaled_beam")}
             for label,mask in flags.items()}
    observed=abs(delta(logs["move"],logs["beam_error"]))<=3
    calibration={}
    for label,subset in flags.items():
        mask=subset&(np.abs(logs["beam_error"])>10)
        calibration[label]={"n":int(mask.sum()),"observed":float(observed[mask].mean()),
                            **{name:float(prob[mask].mean()) for name,prob in probabilities.items()}}
    par=lambda name:np.array([[f["models"][name]["theta"] for f in s["folds"]] for s in result["subjects"]])
    beamx=par("beam"); freex=par("scaled_beam"); wt=lambda x:np.where(x[...,13]<-25,0,expit(x[...,13]))
    w=wt(beamx); active=w>.01; fw=wt(freex); eps=np.sqrt(1+np.exp(2*beamx[...,14]))
    comp_gains={name:paired((logs["scaled_beam"]-logs[name]).mean(axis=(1,2))) for name in ("beam","analog","ideal_target","a2")}
    keyboard=rule.keyboard_users(data)
    subgroup={k:paired((logs["beam"]-logs["a2"]).mean(axis=(1,2))[m]) for k,m in (("keyboard",keyboard),("other",~keyboard))}
    def pweights(model):
        return np.array([[f["models"][model]["extra_theta"][0] for f in s["folds"]] for s in result["subjects"]])
    res=dict(qa=dict(max_abs_replay=replay,max_abs_paper_replay=paper_replay,max_abs_core_a2=exact_a2,max_abs_feature=feature_max,
                     max_abs_analytic_vs_numeric_score_gradient=gradient_max,max_abs_normalization=norm,max_abs_sum_weights=masses),
             calibration=calibration,comparisons_conditioned_on_separation=effects,previous_references=previous,scaled_beam_gains=comp_gains,
             beam_weight_across_folds=desc(w),beam_participant_median_weight=desc(np.median(w,axis=1)),n_folds_weight_gt_1pct=int(active.sum()),
             n_folds_weight_zero=int((w==0).sum()),effective_width_when_weight_gt_1pct=desc(eps[active]),scaled_gain_when_weight_gt_1pct=desc(freex[...,15][fw>.01]),
             scaled_weight=desc(fw),paper_beam_weight=desc(expit(pweights("paper_beam"))),keyboard_gains=subgroup,
             separation=dict(ideal=desc(ang),analog=desc(landing)),training_noise_counts=dict(Counter(str(f["noise_sd"]) for s in result["subjects"] for f in s["folds"])))
    (HERE/"checks.json").write_text(json.dumps(res,indent=1))
    print(json.dumps({k:v for k,v in res.items() if k!="comparisons_conditioned_on_separation"},indent=1))
if __name__=="__main__":main()
