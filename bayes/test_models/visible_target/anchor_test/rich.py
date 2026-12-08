"""Conditional action-anchor sensitivity in the low-loss scaled-posterior model."""
from evaluate import HERE,WORK,model,diff
from functools import cache
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import tempfile
import os
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import vonmises
spec=importlib.util.spec_from_file_location("richmodel",HERE.parent/"evaluate.py")
rich=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rich)
rich.WORK=WORK
rich.engine.BUILD_DIR=WORK
for k in ("TMPDIR","TMP","TEMP","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","JOBLIB_TEMP_FOLDER","MPLCONFIGDIR"):
    os.environ[k]=str(WORK)
tempfile.tempdir=str(WORK)
@cache
def inputs():
    return json.loads((HERE.parent/"followup_results.json").read_text())["subjects"]
def participant(s):
    subject=inputs()[s]
    with np.load(HERE.parent/"followup_heldout.npz") as a:previous=a["scaled_ideal"][s]
    ll={k:np.empty((15,99)) for k in ("paddle","previous_estimate")}
    subset=np.empty((15,99),dtype=bool); rec=[]; replay_error=0.; rep2=0.
    for f,fold in enumerate(subject["folds"]):
        test=np.arange(15)%5==f
        r,prior,_=rich.features(s,fold["noise_sd"])
        x=np.array(fold["theta"]); comp=rich.distribution(r,x,8)
        y=r[...,0]; target=r[...,11]
        anchors={"paddle":np.zeros_like(y),"previous_estimate":prior}
        subset[test]=abs(prior[test])>15
        with np.errstate(divide="ignore"):
            common=logsumexp([np.log(w)+rich.vm_log(y,ctr,k) for w,ctr,k in comp[:3]],axis=0)
            extra=np.log(comp[3][0])
        k=comp[3][2]
        maxll=-np.inf; fr={}
        for arm,anchor in anchors.items():
            assert np.all(anchor[:,0]==0)
            length=diff(target,anchor)
            def score(g):
                center=anchor+g*length
                component=extra+rich.vm_log(y,center,k)
                logs=np.logaddexp(common,component)
                grad=np.exp(component-logs)*k*np.sin(np.deg2rad(y-center))*np.pi/180*length
                return logs,grad
            if arm=="paddle":
                replay_error=max(replay_error,np.max(abs(previous[test]-score(x[15])[0][test])))
            def obj(g):
                logs,grad=score(g[0])
                return -logs[~test].mean(),np.array([-grad[~test].mean()])
            starts=(0.,.35,.7,1.,1.4,1.8,x[15])
            best=(np.inf,0.)
            for start in starts:
                value=obj([start])[0]
                if value<best[0]:best=(value,start)
                op=minimize(obj,[start],jac=True,bounds=[(0.,1.8)],method="L-BFGS-B",
                            options=dict(ftol=1e-14,gtol=1e-10,maxiter=90))
                if op.fun<best[0]:best=(op.fun,op.x[0])
            gain=best[1]; held=score(gain)[0][test];ll[arm][test]=held
            with np.errstate(divide="ignore"):
                independent=logsumexp([np.log(w[test])+vonmises.logpdf(np.deg2rad(y[test]-(np.broadcast_to(ctr,y.shape)[test] if j!=3 else (anchor+gain*length)[test])),np.broadcast_to(kap,y.shape)[test])
                                       for j,(w,ctr,kap) in enumerate(comp)],axis=0)+np.log(np.pi/180)
            rep2=max(rep2,np.max(abs(independent-held)))
            fr[arm]=dict(gain=gain,train_nll=best[0],heldout_nll=-held.mean())
        rec.append(fr)
    return ll,subset,dict(subject=subject["subject"],folds=rec),replay_error,rep2
def main():
    model.engine.library()
    with ProcessPoolExecutor(5) as pool:arr=list(pool.map(participant,range(30)))
    a,sub,rec,replay,rep2=zip(*arr);mask=np.stack(sub);n=mask.sum(axis=(1,2))
    logs={k:np.stack([r[k] for r in a]) for k in a[0]};d=logs["paddle"]-logs["previous_estimate"]
    assert max(replay)<1e-8 and max(rep2)<1e-8
    out=dict(losses={k:-v.mean() for k,v in logs.items()},paddle_gain=model.paired(d.mean(axis=(1,2))),
             separation_gt15=dict(n_responses=int(mask.sum()),n_participants=int(sum(n>0)),subject_weighted=model.paired((d*mask).sum(axis=(1,2))[n>0]/n[n>0])),
             max_parent_replay=max(replay),max_independent_replay=max(rep2),subjects=rec)
    model.save_json(HERE/"rich_results.json",out)
    np.savez_compressed(HERE/"rich_heldout.npz",subjects=[s["subject"] for s in rec],separation_gt15=mask,**logs)
    print({k:v for k,v in out.items() if k!="subjects"})
if __name__=="__main__":main()
