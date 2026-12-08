import verify as v
import json
import numpy as np
from scipy.special import erf,i0e,i1e
from scipy.optimize import brentq
from scipy.stats import vonmises
from pathlib import Path

def main():
    out=v.fit.HERE/"individual"
    rec=json.loads((out/"results.json").read_text())
    obs_ids,data,_=v.fit.old.load("change-point-env")
    held=np.load(out/"heldout.npz")
    cat=np.stack([v.previous.geometry_independent(*(x[...,k] for k in range(3))) for x in data])
    assert np.array_equal(held["ids"],obs_ids)
    maxerr=0.;n=0;max_penalty=0.
    for i,p in enumerate(rec["people"]):
        assert p["id"]==obs_ids[i]
        for f in p["folds"]:
            idx=f["fold"];tr=np.arange(15)%5!=idx
            A=f["models"]["free"]["a"];B=f["models"]["free"]["b"]
            assert f["over"]==np.sum(cat[i,tr]==2) and f["under"]==np.sum(cat[i,tr]==3)
            assert f["over"] or (A==1. and f["identification"]["A"]=="unobserved")
            assert f["under"] or (B==1. and f["identification"]["B"]=="unobserved")
            max_penalty=max(max_penalty,f["models"]["equal"]["train_ll"]-f["models"]["free"]["train_ll"])
            j=idx
            # An independently implemented observer, exhaustive reward search, and
            # independent density on one complete test block of every person-fold.
            x=data[i,j]; cal=v.fit.old.ARCHIVE[i]["folds"][idx]
            sigma,lapse,movesd=cal["decoder"]
            k=brentq(lambda q:i1e(q)/i0e(q)-np.exp(-.5*np.deg2rad(movesd)**2),.001,20000)
            ang=abs((x[:-1,0]-x[:-1,1]+180)%360-180)
            move=(1-lapse)*erf(ang/(sigma*np.sqrt(2)))/erf(180/(sigma*np.sqrt(2)))
            for key,m in f["models"].items():
                a,b=m["a"],m["b"]
                g=(np.log2(a)+np.log2(b))/2
                z=(np.log2(a)-np.log2(b))/2
                aim=v.previous.dense(x[:-1,0],cat[i,j],cal["orthodox_sd"],(0.,g,z),False)
                with np.errstate(divide="ignore"):
                    stay=np.log1p(-move)+vonmises.logpdf(np.deg2rad(x[1:,1]-x[:-1,1]),3283.)
                    go=np.log(move)+vonmises.logpdf(np.deg2rad(x[1:,1]-aim),k)
                ll=np.logaddexp(stay,go)+np.log(np.pi/180.)
                maxerr=max(maxerr,float(np.max(abs(ll-held[key][i,j]))));n+=len(ll)
    assert maxerr<1e-8 and max_penalty<1e-7
    report=dict(independent_dense_grid_log_density_checks=n,max_abs_error=maxerr,
                training_nested_loss_violation=max_penalty,all_training_label_counts_checked=True)
    (out/"checks.json").write_text(json.dumps(report,indent=2)+"\n");print(report)
if __name__=="__main__":main()
