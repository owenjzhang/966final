"""Post-hoc equal-gain posterior challenge to the scaled latest-beam target."""
from evaluate import HERE, ARMS, BLOCK, inputs, rule, features, fit, score, build, paired, distribution
from verify import scipymix, subset_effect, desc, delta
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import numpy as np
from scipy.special import expit

def participant(s):
    data,trials,base,a2,paper=inputs()
    record=json.loads((HERE/"results.json").read_text())["subjects"][s]
    lls=np.empty((15,99)); folds=[]; max_replay=0.; gradient_error=0.
    for f,fold in enumerate(record["folds"]):
        mask=BLOCK==f
        rows,_,_=features(s,fold["noise_sd"])
        seed=np.r_[rule.inner(base,a2["params"][s][f]),-30,0,1]
        null=np.array(fold["models"]["refit"]["theta"])
        value,x,status=fit(rows[~mask],seed,8,null)
        ll=score(rows[mask],x,8)[2].reshape(3,99)
        lls[mask]=ll
        # Rebuild the posterior-centered fourth component independently.
        comp=distribution(rows[mask],x,1)
        comp[-1]=(comp[-1][0],x[15]*rows[mask,:,11],3283/(1+np.exp(2*x[14])))
        replay=scipymix(comp,rows[mask,:,0])
        max_replay=max(max_replay,float(np.max(abs(replay-ll))))
        if s==0 and f==0:
            v=x.copy();v[13:]=[-1.3,1.6,.7];rr=rows[mask].reshape(-1,14)[:170]
            grad=score(rr,v,8)[1];eps=1e-6
            for j in range(16):
                step=np.zeros(16);step[j]=eps
                fd=(score(rr,v+step,8)[0]-score(rr,v-step,8)[0])/(2*eps)
                gradient_error=max(gradient_error,abs(fd-grad[j])/len(rr))
        folds.append(dict(noise_sd=fold["noise_sd"],test_blocks=fold["test_blocks"],theta=x.tolist(),train_penalized_nll=value,heldout_nll=-ll.mean(),status=status))
    return dict(subject=record["subject"],folds=folds),lls,max_replay,gradient_error

def main():
    build()
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(participant,range(30)))
    subjects,ll,replay,gradient=zip(*rows); ll=np.asarray(ll)
    assert max(replay)<2e-9 and max(gradient)<1e-6
    with np.load(HERE/"heldout.npz") as a:
        refs={k:a[k] for k in ("scaled_beam","ideal_target","a2","beam","analog")}
        split=abs(delta(a["beam_error"],a["ideal"]))>10
    gains={k:paired((ll-v).mean(axis=(1,2))) for k,v in refs.items()}
    by_person=[]
    for s,item in enumerate(subjects):
        by_person.append({"subject":item["subject"],"scaled_posterior_nll":-ll[s].mean(),
                          **{"gain_over_"+k:float((ll[s]-v[s]).mean()) for k,v in refs.items()}})
    with (HERE/"followup_participants.csv").open("w") as f:
        writer=csv.DictWriter(f,by_person[0]);writer.writeheader();writer.writerows(by_person)
    fp=np.array([[f["theta"] for f in s["folds"]] for s in subjects])
    weights=np.where(fp[...,13]>-25,expit(fp[...,13]),0)
    out=dict(loss=float(-ll.mean()),gain_scaled_posterior=gains,separation_gt10_vs_scaled_beam=subset_effect(ll-refs["scaled_beam"],split),
             weight=desc(weights),gain_parameter_when_weight_gt_1pct=desc(fp[...,15][weights>.01]),max_abs_replay=max(replay),
             max_abs_gradient=max(gradient),subjects=subjects)
    (HERE/"followup_results.json").write_text(json.dumps(out,indent=1))
    np.savez_compressed(HERE/"followup_heldout.npz",subjects=[s["subject"] for s in subjects],scaled_ideal=ll)
    print({k:v for k,v in out.items() if k!="subjects"})
if __name__=="__main__":main()
