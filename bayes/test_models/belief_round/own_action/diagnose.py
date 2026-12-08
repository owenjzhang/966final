"""Reconstruct held-out densities and describe identification on the observed histories."""
import evaluate as m
import transient as tr
import json
from collections import Counter
import numpy as np
from scipy.special import logsumexp, expit
from scipy.stats import wilcoxon

def quant(x):
    return dict(zip(("p10","median","p90"),np.quantile(x,[.1,.5,.9]).tolist()))

def strata(diff,mask):
    n=mask.sum((1,2))
    means=(diff*mask).sum((1,2))[n>0]/n[n>0]
    return dict(n=int(n.sum()),subjects=len(means),**m.paired(means))

def run():
    data,arch=m.e.inputs()
    rec=json.loads((m.HERE/"results.json").read_text())
    held=dict(np.load(m.HERE/"heldout.npz"))
    assert data.ids==held["subjects"].tolist()
    circ=m.e.engine.circ_diff
    diff=held["ll_joint"]-held["ll_action_only"]
    out={"params":{}, "distance":{}, "strata":{}}
    for a in m.ARMS:
        fits=[[f["models"][a] for f in s["folds"]] for s in rec["subjects"]]
        out["params"][a]={}
        for key in ("sd","r","g"):
            v=np.array([[p["theta"][0] if key=="g" else p[key] for p in fs] for fs in fits])
            out["params"][a][key]=dict(fold=quant(v),participants=quant(np.median(v,axis=1)), 
                folds_freq=(dict(Counter(map(str,v.ravel()))) if key=="r" else None))
        dist=abs(circ(held["belief_"+a],held["orthbelief_"+a]))
        out["distance"][a+"_from_own_sd_ortho"]=dict(mean=float(dist.mean()),**quant(dist))
    for a in ("joint","literal_faithful","faithful_recenter"):
        for b in ("action_only","orthodox_faithful"):
            for t in ("belief","landing"):
                d=abs(circ(held[t+"_"+a],held[t+"_"+b]))
                out["distance"][a+"_"+b+"_"+t]=dict(mean=float(d.mean()),over5=float((d>5).mean()),**quant(d))
    first=np.broadcast_to(np.arange(99)==0,diff.shape)
    out["strata"]["first"]=strata(diff,first)
    out["strata"]["later"]=strata(diff,~first)
    prev_displ=np.full(diff.shape,np.nan)
    prev_displ[:,:,1:]=abs(circ(data.paddle[:,:,1:99],data.paddle[:,:,:98]))
    prev_resid=np.full(diff.shape,np.nan)
    prev_resid[:,:,1:]=abs(circ(data.paddle[:,:,1:99],held["landing_action_only"][:,:,:98]))
    out["strata"]["prev_move_at_most_2"]=strata(diff,prev_displ<=2)
    out["strata"]["prev_move_over_2"]=strata(diff,prev_displ>2)
    out["strata"]["prev_residual_over_20"]=strata(diff,prev_resid>20)
    out["strata"]["prev_residual_at_most_20"]=strata(diff,prev_resid<=20)
    ab=abs(circ(held["landing_faithful_recenter"],held["landing_action_only"]))
    fd=held["ll_faithful_recenter"]-held["ll_action_only"]
    out["strata"]["faithful_vs_action_disagree_over5"]=strata(fd,ab>5)
    out["strata"]["faithful_vs_action_disagree_at_most5"]=strata(fd,ab<=5)
    out["signed_rank_primary_p"]=float(wilcoxon(diff.mean((1,2))).pvalue)
    out["leave_one_out_primary"]=list(map(float,[min((diff.sum()/1485-diff.mean((1,2)))/29),max((diff.sum()/1485-diff.mean((1,2)))/29)]))
    er=0.
    max_ortho=0.
    impulses={k:[] for k in ("joint","literal_faithful","action_only","transient_joint_weights")}
    for i,s in enumerate(rec["subjects"]):
        seen=[]
        for f,fold in enumerate(s["folds"]):
            inds=fold["test_blocks"]
            assert inds==[f,f+5,f+10]
            seen+=inds
            obs,pad=data.obs[i,inds],data.paddle[i,inds]
            gate=arch[i]["folds"][f]["params"]
            for a,p in fold["models"].items():
                aim=m.aims(obs,pad,p["sd"],p["r"])
                assert np.max(abs(circ(aim[:,:-1],held["belief_"+a][i,inds])))<1e-9
                feat=m.e.features(obs,pad,aim,gate)
                x=np.array(p["theta"])
                wt=expit(x[4]) if x[4]>-25 else 0.
                comps=[feat[:,:,3]]
                for j,w in enumerate((1-wt,wt)):
                    if w>0:
                        comps.append(feat[:,:,2]+np.log(w)+m.e.vm(feat[:,:,0]-x[j]*feat[:,:,1],3283./(1.+np.exp(2*x[2+j]))))
                ll=logsumexp(np.stack(comps),axis=0)
                er=max(er,np.max(abs(ll-held["ll_"+a][i,inds])))
                if a=="action_only":
                    ref=m.e.engine.ideal_locations(obs[0],data.hit[i,inds[0]],m.e.engine.constant_noise(p["sd"]))
                    max_ortho=max(max_ortho,np.max(abs(circ(ref,aim[0]))))
                if a in ("joint","literal_faithful","action_only"):
                    new=pad.copy()
                    new[:,34]=(new[:,34]+30)%360
                    ch=m.aims(obs,new,p["sd"],p["r"])
                    assert np.array_equal(ch[:,:34],aim[:,:34])
                    impulses[a].append(abs(circ(ch[:,34:40],aim[:,34:40])))
                    if a=="joint":
                        d=abs(circ(tr.targets(obs,new,p["sd"],p["r"]),tr.targets(obs,pad,p["sd"],p["r"])))
                        assert np.max(d[:,35:])==0
                        impulses["transient_joint_weights"].append(d[:,34:40])
            ll=fold["models"]
            assert ll["joint"]["train_ll"]>=max(ll[z]["train_ll"] for z in m.ARMS)-1e-7
        assert sorted(seen)==list(range(15))
    out["impulse_mean_abs"]={a:np.concatenate(v).mean(axis=0).tolist() for a,v in impulses.items()}
    out["impulse_median_abs"]={a:np.median(np.concatenate(v),axis=0).tolist() for a,v in impulses.items()}
    out["checks"]=dict(max_independent_density_abs=float(er),max_orthodox_vs_core_degrees=float(max_ortho),
                       finite_per_arm=int(diff.size),earlier_inputs_causal=True,nested_training_maxima=True)
    assert er<1e-8 and max_ortho<1e-8
    m.e.save_json(m.HERE/"diagnostics.json",out)
    for k,v in out.items():
        if k=="strata":
            print(k,{j:(x["n"],x["gain"]) for j,x in v.items()})
        else:
            print(k,v)

if __name__=="__main__":
    run()
