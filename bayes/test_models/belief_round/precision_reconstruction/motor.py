"""Motor-plan offset with the same parameter count and signed precision cue as recentering."""
import fit as m
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def trace(cue,sd):
    # V after a block's first observation under a diffuse, Gaussian mean prior.
    variance=sd*sd
    post=variance
    out=np.zeros_like(cue)
    for t in range(1,cue.shape[-1]):
        prior=post+225.
        retention=variance/(prior+variance)
        out[:,t]=retention*(out[:,t-1]+cue[:,t])
        post=prior*retention
    return out

def subject(s):
    archive,anc,_=m.archive(); data=m.rich.inputs()[0]
    beam,pad=data.obs[s,:,:-1],data.paddle[s,:,:-1]
    save={k:np.empty_like(pad) for k in ("ll","target","matched_durable_target")}
    selected=json.loads((m.WORK/f"person-{s}.json").read_text())
    folds=[]
    for f,rec in enumerate(archive[s]["folds"]):
        test=np.arange(15)%5==f
        x=np.array(rec["theta"]); hidden=anc[s*5+f]["models"]["paddle"];x[15]=hidden["gain"]
        orig=rec["noise_sd"]
        rows=m.rich.features(s,orig)[0]
        pack,cues,*_=m.prepare(s,f,rows,x,hidden)
        cc=cues["precise"]
        best=dict(train_ll=-np.inf)
        jd=selected["folds"][f]["models"]["precise_durable"]
        for sd in dict.fromkeys((orig,8.,17.,30.)):
            base=rows[...,11].copy() if sd==orig else m.circ(m.targets(beam,cc,sd,0.,True),pad)
            base[:,0]=rows[:,0,11]
            hist=trace(cc,sd)
            for beta in m.BETAS:
                for direct in m.M:
                    tar=m.circ(base+beta*hist+direct*cc,0)
                    ll=m.logs(pack,tar,x,x[15])
                    total=float(ll[~test].sum())
                    if total>best["train_ll"]+1e-8:
                        best=dict(sd=sd,beta=beta,m=direct,train_ll=total,heldout_loss=float(-ll[test].mean()))
                        save["ll"][test]=ll[test]
                        save["target"][test]=tar[test]
                    if (sd,beta,direct)==(jd["sd"],jd["beta"],jd["m"]):
                        save["matched_durable_target"][test]=tar[test]
        folds.append(best)
    np.savez_compressed(m.WORK/f"motor-{s}.npz",**save)
    m.write(m.WORK/f"motor-{s}.json",dict(subject=data.ids[s],folds=folds))

if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(subject,range(30)))
    people=[json.loads((m.WORK/f"motor-{s}.json").read_text()) for s in range(30)]
    vals={k:np.stack([np.load(m.WORK/f"motor-{s}.npz")[k] for s in range(30)]) for k in ("ll","target","matched_durable_target")}
    with np.load(m.HERE/"heldout.npz") as z:
        d=z["ll_precise_durable"]-vals["ll"]
        separation=abs(m.circ(z["target_precise_durable"],vals["matched_durable_target"]))
    np.savez_compressed(m.HERE/"motor_heldout.npz",subjects=[s["subject"] for s in people],**vals)
    out=dict(mean_loss=float(-vals["ll"].mean()),durable_over_motor=m.paired(d.mean((1,2))),matched_target_separation=
             dict(mean=float(separation.mean()),median=float(np.median(separation)),p99=float(np.quantile(separation,.99)),over1=int((separation>1).sum())),subjects=people)
    m.write(m.HERE/"motor_results.json",out)
    print(out["mean_loss"],out["durable_over_motor"],out["matched_target_separation"])
