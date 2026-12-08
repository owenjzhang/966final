from collections import Counter,defaultdict
from evaluate import ARMS,BUILD,HERE,c,json,np
from scipy.stats import t as td

def summarize(a,b,mask=True):
    d=a-b
    m=np.broadcast_to(mask,d.shape)
    n=m.sum((1,2))
    v=np.divide(np.where(m,d,0).sum((1,2)),n,out=np.full(len(d),np.nan),where=n>0)
    x=v[np.isfinite(v)]
    out=dict(n_subjects=len(x),n_trials=int(n.sum()),participant_gain=[float(z) if np.isfinite(z) else None for z in v])
    if len(x)<2: return out
    mean=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(len(x)))
    q=td.ppf(.975,len(x)-1)
    return {**out,"mean":mean,"se":se,"ci95":[mean-q*se,mean+q*se],
            "p":float(2*td.sf(abs(mean/se),len(x)-1)) if se else 1.,
            "better":int((x>1e-10).sum()),"worse":int((x< -1e-10).sum()),"tied":int((abs(x)<=1e-10).sum())}

def aggregate(data):
    rows=[json.loads((BUILD/f"{i:02}.json").read_text()) for i in range(30)]
    mats=[np.load(BUILD/f"{i:02}.npz") for i in range(30)]
    a={k:np.stack([m[k] for m in mats]) for k in mats[0].files}
    for m in mats: m.close()
    assert data.ids==[r["subject"] for r in rows]
    assert all(x.shape==(30,15,99) and np.isfinite(x).all() for x in a.values())
    sign=a["sign"]
    matched=np.zeros_like(sign)
    for i in range(30):
        groups=defaultdict(lambda:[[],[]])
        for b,t in zip(*np.nonzero(sign[i])):
            loc=(i,b,t)
            key=(round(float(a["half"][loc])),int(a["motion"][loc]//30),int(a["needed_deg"][loc]//15),
                 int(a["opportunity"][loc]//30))
            groups[key][int(sign[loc]>0)].append((b,t))
        for under,over in groups.values():
            for l,r in zip(under,over):
                matched[i,*l]=-1
                matched[i,*r]=1
    a["matched"]=matched
    off=np.zeros_like(sign,bool)
    off[:,:,1:]=(a["z"][:,:,:-1]>0)&(a["z"][:,:,1:]==0)
    a["cue_off"]=off
    split=dict(over=sign>0,under=sign<0,unexposed=sign==0,opposing=a["opposing_innovation"]>0,
               matched=matched!=0,matched_over=matched>0,matched_under=matched<0,off=off)
    contrast={k:summarize(a["candidate"],a[k]) for k in ARMS if k!="candidate"}
    alternatives={k:summarize(a[k],a["neutral"]) for k in ARMS if k!="neutral"}
    sub={k:{r:summarize(a["candidate"],a[r],m) for r in ("rival","immediate","frozen_immediate","delayed")} for k,m in split.items()}
    power={}
    for k in ("candidate","rival","reverse","free"):
        v=a[k+"_power"]
        power[k]={}
        for s,m in (("over",sign>0),("under",sign<0)):
            power[k][s]=dict(n=int(m.sum()),mean=float(v[m].mean()),median=float(np.median(v[m])),
                             fraction_below=float((v[m]<1.-1e-9).mean()),fraction_above=float((v[m]>1.+1e-9).mean()))
    sep=abs(c.circ(a["candidate_aim"],a["frozen_immediate_aim"]))
    case_counts={k:int(v.sum()) for k,v in {
        "common_over":a["common_sign"]>0,"common_under":a["common_sign"]<0,
        "eligible_over":sign>0,"eligible_under":sign<0,"eligible_z_capped":(sign!=0)&(a["z"]>=1.-1e-9),
        "tiny_opportunity_floored":(sign!=0)&(a["opportunity"]<10.),"selected_direction_opposes_next_innovation":a["opposing_innovation"]>0,
        "matched_pairs_per_side":matched>0,"cue_off":off,"scored":np.ones_like(sign,bool)}.items()}
    counts={k:dict(Counter(str((r["models"][k]["b"],r["models"][k]["k"])) for row in rows for r in row["folds"])) for k in ARMS}
    summary=dict(heldout_nll={k:float(-a[k].mean()) for k in ARMS},candidate_over=contrast,
        each_over_neutral=alternatives,counts=case_counts,subgroups=sub,power=power,selected=counts,
        carryover_target_deg=dict(mean_all=float(sep.mean()),mean_off=float(sep[off].mean()),
                                  at_least_one_degree_off=float((sep[off]>=1.-1e-9).mean())),
        max_baseline_error=max(r["archive_max_error"] for r in rows))
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**a)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=rows),indent=1,allow_nan=False)+"\n")
    print(summary["heldout_nll"])
    print("Candidate vs unsigned:",contrast["rival"])
