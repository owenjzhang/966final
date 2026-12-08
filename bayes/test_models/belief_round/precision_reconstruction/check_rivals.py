"""Replay every motor and wide-observer score and verify equal first-response predictions."""
import json
import numpy as np
import fit as m
from motor import trace
from scipy.special import logsumexp
from scipy.stats import vonmises

def run():
    ap,anchors,_=m.archive()
    data=m.rich.inputs()[0]
    narrow=json.loads((m.HERE/"motor_results.json").read_text())["subjects"]
    wide=json.loads((m.HERE/"wider_results.json").read_text())["subjects"]
    lm=dict(np.load(m.HERE/"motor_heldout.npz"))
    lw=dict(np.load(m.HERE/"wider_heldout.npz"))
    with np.load(m.HERE/"heldout.npz") as z:
        null=z["ll_exact"]
    err=first=0.
    for s in range(30):
        for f,r in enumerate(ap[s]["folds"]):
            ids=r["test_blocks"]
            h=anchors[s*5+f]["models"]["paddle"]
            x=np.array(r["theta"]); x[15]=h["gain"]
            features=m.rich.features(s,r["noise_sd"])[0]
            packed,cues,*_=m.prepare(s,f,features,x,h)
            cue=cues["precise"][ids]; pad=data.paddle[s,ids,:-1]; obs=data.obs[s,ids,:-1]
            specs=[("motor",narrow[s]["folds"][f],lm["ll"][s,ids])]
            for name,p in wide[s]["folds"][f].items():
                specs.append((name,p|dict(sd=float(name[-2:])),lw[name][s,ids]))
            for name,p,v in specs:
                beta,sd=p["beta"],p["sd"]
                if name.startswith("motor"):
                    base=m.circ(m.targets(obs,cue,sd,0.,True),pad)
                    tar=m.circ(base+beta*trace(cue,sd),0.)
                else:
                    tar=m.circ(m.targets(obs,cue,sd,beta,name.startswith("durable")),pad)
                tar=m.circ(p.get("scale",1)*tar+p["m"]*cue,0.)
                tar[:,0]=features[ids,0,11]
                alt=features[ids].copy()
                inside=np.clip(tar,-packed[ids,:,1],packed[ids,:,1])
                alt[...,6]=inside;alt[...,7]=tar-inside;alt[...,8]=packed[ids,:,2]*inside;alt[...,11]=tar
                parts=m.rich.distribution(alt,x,8)
                score=logsumexp([packed[ids,:,3+j]+vonmises.logpdf(np.deg2rad(alt[...,0]-mu),k)+np.log(np.pi/180.) for j,(_,mu,k) in enumerate(parts)],axis=0)
                err=max(err,float(np.max(abs(score-v))))
                first=max(first,float(np.max(abs(score[:,0]-null[s,ids,0]))))
    assert err<1e-8 and first<1e-8
    m.write(m.HERE/"rival_checks.json",dict(max_independent_density_error=err,max_first_trial_score_difference=first))
    print(err,first)
if __name__=="__main__":
    run()
