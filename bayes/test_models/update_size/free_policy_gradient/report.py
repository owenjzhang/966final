"""Write per-participant and fold-level coefficients and verify every predicted score."""
import csv
from evaluate import *

def write_csv(path,rows):
    with path.open("w",newline="") as out:
        tab=csv.DictWriter(out,fieldnames=list(rows[0]));tab.writeheader();tab.writerows(rows)

def curve(x,q):
    return 2**np.clip(x[0]+x[1]*abs(q)+x[2]*q,-2,2)

def main():
    d,baseline=c.inputs()
    record=json.loads((HERE/"results.json").read_text())
    trial=np.load(HERE/"heldout.npz")
    assert trial["subjects"].tolist()==d.ids
    assert not np.any(trial["q"][...,:2])
    max_replay=0.; max_archive=0.; maxnest=0.; max_common_prior=0.
    individuals=[]; foldrows=[]
    for i,r in enumerate(record["subjects"]):
        rows=[];cache={}
        for f,rec in enumerate(r["folds"]):
            tr,te=c.fold_masks(f);sd=rec["sd"]
            assert rec["test_blocks"]==np.flatnonzero(te).tolist()
            obs=d.obs[i];p=d.paddle[i];w=d.width[i]
            if sd not in cache:cache[sd]=cues(obs,p,w,sd)
            h={k:v[te] for k,v in cache[sd].items()}
            for k,v in h.items():np.testing.assert_array_equal(v,trial[k][i,te])
            ar=baseline[i]["folds"][f]
            score=c.paper_scorer(obs[te],p[te],ar["params"])
            scores={}
            for a in ARM:
                x=rec["theta"][a]
                b=exponent(x,h);m=exponent((*x[:2],0),h) if a=="frozen_report" else None
                ll=score(c.trajectory(obs[te],sd,b,retained=m))
                scores[a]=ll.mean()
                max_replay=max(max_replay,max(abs(ll-trial[a][i,te]).ravel()))
            max_archive=max(max_archive,abs(scores["neutral"]+ar["heldout_log_loss"]))
            z=rec["optimization"];maxnest=max(maxnest,z["exact_unsigned"]-z["exact_free"])
            a,b,k=rec["theta"]["free"];au,bu,_=rec["theta"]["unsigned"]
            row=dict(subject=r["subject"],fold=f,training_blocks=12,heldout_blocks=3,
                     observer_sd=sd,free_miss=a,free_unsigned=b,free_signed=k,
                     blind_miss=au,blind_unsigned=bu,free_beta_q_minus1=curve((a,b,k),-1),
                     free_beta_q_minus_half=curve((a,b,k),-.5),free_beta_q_zero=curve((a,b,k),0),
                     free_beta_q_plus_half=curve((a,b,k),.5),free_beta_q_plus1=curve((a,b,k),1),
                     blind_beta_abs_half=curve((au,bu,0),.5),free_loss=-scores["free"],
                     unsigned_loss=-scores["unsigned"],neutral_loss=-scores["neutral"],
                     free_over_unsigned=scores["free"]-scores["unsigned"])
            foldrows.append(row);rows.append(row)
        avg={k:float(np.mean([row[k] for row in rows])) for k in rows[0] if k not in ("subject","fold","training_blocks","heldout_blocks")}
        individuals.append(dict(subject=r["subject"],**avg))
    write_csv(HERE/"participant_estimates.csv",individuals)
    write_csv(HERE/"fold_estimates.csv",foldrows)
    assert max_replay<1e-9 and max_archive<1e-8 and maxnest<1e-8
    # For each prefix independently rebuild the unperturbed history, replacing only the last beta.
    obs=np.array([345.,9.,70.,41.,355.,35.,97.,169.,144.]); sd=21.
    for sign in (-1,1):
        weight=2**(.25*sign)
        frozen=c.trajectory(obs,sd,weight,retained=1.)
        for j in range(len(obs)):
            beta=np.ones(j+1);beta[-1]=weight
            single=c.trajectory(obs[:j+1],sd,beta)[-1]
            max_common_prior=max(max_common_prior,abs(float(c.circ(single,frozen[j]))))
    assert max_common_prior<1e-8
    pos=np.array([22.,5.,35.,12.,90.,65.,38.,10.,55.])
    widths=np.full_like(pos,60.)
    h=cues(obs,pos,widths,sd)
    assert np.any(abs(h["q"])>0.01)
    rot=cues((obs+120)%360,(pos+120)%360,widths,sd)
    for k in h:np.testing.assert_allclose(rot[k],h[k],rtol=0,atol=2e-6)
    altered=obs.copy();altered[5:]+=121
    h2=cues(altered,pos,widths,sd)
    for k in h:np.testing.assert_array_equal(h[k][:6],h2[k][:6])
    # At a caught beam, an infinitesimal change cannot improve present edge shortfall.
    caught=np.full_like(pos,60.);z=cues(obs,obs,caught,sd);assert (z["q"]==0).all()
    q=trial["q"];benefit=trial["benefit"];raw=trial["raw"];sign=trial["geometric_sign"]
    compare=(abs(raw)>1e-8)&(abs(benefit)>1e-7)
    alternative=cues(d.obs[0],d.paddle[0],d.width[0],baseline[0]["folds"][0]["noise_sd"],.125)
    standard=cues(d.obs[0],d.paddle[0],d.width[0],baseline[0]["folds"][0]["noise_sd"])
    ok=(abs(standard["q"])>1e-8)&(abs(alternative["q"])>1e-8)
    checks=dict(max_trial_replay=max_replay,max_ordinary_archive_difference=max_archive,
        max_nested_train_violation=maxnest,max_shared_prior_reconstruction_error=max_common_prior,
        rotation_and_future_blinding=True,all_catch_zero=True,
        exact_retroactive_counterfactual_comparable=int(compare.sum()),
        exact_counterfactual_sign_agreement=float(np.mean(np.sign(raw[compare])==np.sign(benefit[compare]))),
        half_step_first_subject_common_nonzero=int(ok.sum()),
        half_step_first_subject_sign_agreement=float(np.mean(np.sign(standard["q"][ok])==np.sign(alternative["q"][ok]))),
        previous_misses=int(trial["miss"].sum()),clipped=int((abs(raw)>1).sum()),
        signed_cue_nonzero=int((abs(q)>1e-9).sum()),over_would_benefit_from_less=int(((sign>0)&(q< -1e-9)).sum()),
        under_would_benefit_from_more=int(((sign<0)&(q>1e-9)).sum()))
    (HERE/"checks.json").write_text(json.dumps(checks,indent=1,allow_nan=False)+"\n")
    print(checks)
if __name__=="__main__":main()
