"""Report participant-paired gains and preregistered geometry checks."""
from collections import Counter, defaultdict
from evaluate import ARMS, HERE, WORK, engine, np, json
from scipy.stats import t as student


def stats(vals):
    x=np.asarray(vals,float)
    x=x[np.isfinite(x)]
    n=len(x)
    if n<2:
        return dict(n=n)
    mean=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(n))
    q=student.ppf(.975,n-1)
    return dict(n=n,mean=mean,se=se,ci95=[mean-q*se,mean+q*se],
                p_two_sided=float(2*student.sf(abs(mean/se),n-1)) if se else 1. if mean==0 else 0.,
                better=int((x>1e-10).sum()),worse=int((x< -1e-10).sum()),tie=int((abs(x)<=1e-10).sum()),
                subject_values=x.tolist())


def report(data):
    rows=[json.loads((WORK/f"{i:02}.json").read_text()) for i in range(30)]
    datasets=[np.load(WORK/f"{i:02}.npz") for i in range(30)]
    a={k:np.stack([d[k] for d in datasets]) for k in datasets[0].files}
    for d in datasets:
        d.close()
    assert a["confirmation"].shape==(30,15,99)
    assert all(np.isfinite(v).all() for v in a.values())
    c,e,g,m=(a[k] for k in ("choice_offset","innovation","choice_gate","motor_gate"))
    carry=np.zeros(g.shape,bool)
    carry[:,:,1:]=(abs(g[:,:,:-1])>=.5)&(abs(g[:,:,1:])<=.1)
    conflict=(abs(g)>=.5)&(g*m<0)
    projected=np.sign(e)*engine.circ_diff(data.paddle[:,:,1:],data.paddle[:,:,:-1])
    matched=np.zeros_like(g,np.int8)
    for i in range(30):
        cells=defaultdict(lambda:[[],[]])
        for b,t in zip(*np.nonzero((abs(c[i])>1e-8)&(abs(e[i])>1e-8))):
            key=(int(abs(c[i,b,t])//10),int(abs(e[i,b,t])//10),int(data.width[i,b,t]),int(data.hit[i,b,t]))
            cells[key][int(g[i,b,t]>0)].append((b,t))
        for disagree,agree in cells.values():
            for loc1,loc2 in zip(disagree,agree):
                matched[(i,*loc1)]=-1
                matched[(i,*loc2)]=1
    allarms=(*ARMS,"immediate_common")
    def masked(v,mask):
        count=mask.sum((1,2))
        return np.where(mask,v,0).sum((1,2))/np.where(count>0,count,np.nan)
    def gain(test,base,mask):
        return stats(masked(a[test]-a[base],mask))
    def summary(mask):
        return dict(n_trials=int(mask.sum()),n_by_subject=mask.sum((1,2)).tolist(),
                    gain_confirmation={k:gain("confirmation",k,mask) for k in allarms if k!="confirmation"})
    metrics=dict(n=44550,n_participants=30,mean_nll={k:float(-a[k].mean()) for k in allarms},
                 gains_vs_ordinary={k:gain(k,"ordinary",np.ones_like(carry)) for k in allarms if k!="ordinary"},
                 primary=summary(np.ones_like(carry)),
                 cue_off=summary(carry),motor_conflict=summary(conflict))
    ms={}
    for l,s in ((-1,"contradictory"),(1,"supportive")):
        mask=matched==l
        ms[s]=dict(**summary(mask),mean_abs_innovation=stats(masked(abs(e),mask)),
                   mean_abs_offset=stats(masked(abs(c),mask)),
                   projected_observed_displacement=stats(masked(projected,mask)))
    ms["support_minus_contradict_projected_deg"]=stats(masked(projected,matched==1)-masked(projected,matched==-1))
    metrics["matched_geometry"]=ms
    metrics["selected_amplitudes"]={arm:dict(Counter(str(f["models"][arm]["a"]) for r in rows for f in r["folds"])) for arm in allarms}
    metrics["selected_noise_sd"]={arm:dict(Counter(str(f["models"][arm]["noise_sd"]) for r in rows for f in r["folds"])) for arm in allarms}
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**a,cue_off=carry,motor_conflict=conflict,matched=matched,projected_displacement=projected)
    (HERE/"results.json").write_text(json.dumps(dict(summary=metrics,subjects=rows),indent=1,allow_nan=False)+"\n")
    print(json.dumps(metrics["mean_nll"],indent=1))
