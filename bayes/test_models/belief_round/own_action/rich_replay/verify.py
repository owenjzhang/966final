"""Verify selected predictions and densities from the saved training configuration."""
import run as r
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import vonmises

def main():
    p=r.p;data=p.rich.inputs()[0];ap,anchors,archive=p.archive()
    res=json.loads((r.HERE/"results.json").read_text())
    z=dict(np.load(r.HERE/"heldout.npz"))
    assert list(z["subjects"])==data.ids
    target_error=score_error=first_error=0.
    for s,subject in enumerate(res["subjects"]):
        for f,fold in enumerate(subject["folds"]):
            ids=fold["test_blocks"];assert ids==[f,f+5,f+10]
            rec=ap[s]["folds"][f];x=np.array(rec["theta"]);h=anchors[s*5+f]["models"]["paddle"];x[15]=h["gain"]
            raw=p.rich.features(s,rec["noise_sd"])[0]
            pack=p.prepare(s,f,raw,x,h)[0][ids]
            obs,pad=data.obs[s,ids,:-1],data.paddle[s,ids,:-1]
            for k,par in fold["models"].items():
                fun=r.tr.targets if k.endswith("current") else r.own.aims
                tar=p.circ(fun(obs,pad,par["sd"],par["r"]),pad)
                tar[:,0]=raw[ids,0,11]
                target_error=max(target_error,float(abs(p.circ(tar,z["target_"+k][s,ids])).max()))
                alt=raw[ids].copy()
                ins=np.clip(tar,-pack[...,1],pack[...,1])
                alt[...,6]=ins;alt[...,7]=tar-ins;alt[...,8]=ins*pack[...,2];alt[...,11]=tar
                parts=p.rich.distribution(alt,x,8)
                ll=logsumexp([pack[...,3+j]+vonmises.logpdf(np.deg2rad(alt[...,0]-center),kap)+np.log(np.pi/180.)
                               for j,(_,center,kap) in enumerate(parts)],axis=0)
                score_error=max(score_error,float(abs(ll-z["ll_"+k][s,ids]).max()))
                first_error=max(first_error,float(abs(ll[:,0]-archive[s,ids,0]).max()))
    assert max(target_error,score_error,first_error)<1e-8
    out=dict(responses=44550,models=10,max_target_degrees=target_error,max_scoring_nats=score_error,max_first_row_nats=first_error,
             maximum_archive_error=max(f["archive_replay"] for s in res["subjects"] for f in s["folds"]))
    p.write(r.HERE/"checks.json",out)
    print(out)
if __name__=="__main__":
    main()
