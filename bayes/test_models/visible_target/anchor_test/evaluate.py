"""Compare training-fitted fractional corrections starting at three different anchors."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
import os
import sys
import tempfile
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
WORK=HERE/".work"; WORK.mkdir(exist_ok=True)
PARENT=HERE.parent/"author_gain"
spec=importlib.util.spec_from_file_location("gainmodel",PARENT/"evaluate.py")
model=importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)
model.WORK=WORK
model.engine.BUILD_DIR=WORK
for key in ("TMPDIR","TMP","TEMP","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","JOBLIB_TEMP_FOLDER"):
    os.environ[key]=str(WORK)
tempfile.tempdir=str(WORK)
import numpy as np
from scipy.special import expit,logsumexp
from scipy.stats import vonmises
ARMS=("paddle","previous_estimate","previous_beam")
def diff(x,y):return (x-y+180)%360-180

def fit(train,params):
    # Same seeds, lower-dimensional nested fits and fallback solutions as author_gain/fit_models.
    base=model.initial(params); lean=base.copy(); lean[:2]=.5
    single=model.optimize(train,"single",[base,lean],[base])
    unit=model.optimize(train,"unit_two_widths",[model.with_split(base),model.make(1,1,3,25,.4),model.make(1,1,12,65,.15)],[base])
    seeded=unit.copy();seeded[:2]=single[0]
    return model.optimize(train,"one_gain_two_widths",[unit,seeded,model.with_split(single),model.make(.5,.5,4,35,.25)],[single,unit])

def evaluate_subject(s):
    data,archive=model.inputs(); obs=data.obs[s]; paddle=data.paddle[s]
    with np.load(PARENT/"heldout.npz") as arr:
        assert list(arr["subjects"])==data.ids
        parent=arr["one_gain_two_widths"][s]
    logs={name:np.empty((15,99)) for name in ARMS}; subset=np.zeros((15,99),bool)
    folds=[]; errs=np.zeros(5)
    for f,old in enumerate(archive[s]["folds"]):
        test=np.arange(15)%5==f
        assert np.flatnonzero(test).tolist()==old["test_blocks"]
        obs_sd=old["noise_sd"]; params=old["params"];setting=model.engine.constant_noise(obs_sd)
        belief=np.stack([model.engine.ideal_locations(o,h,setting) for o,h in zip(obs,data.hit[s])])
        gate_rows=model.features(obs,paddle,belief,params)
        current=paddle[:,:-1]; actual=paddle[:,1:]; target=belief[:,:-1]
        anchors={"paddle":current.copy(),"previous_estimate":np.column_stack([current[:,0],belief[:,:-2]]),
                 "previous_beam":np.column_stack([current[:,0],obs[:,:-2]])}
        subset[test]=abs(diff(current[test],anchors["previous_estimate"][test]))>15
        assert not subset[test,0].any()
        # Prefix replay checks that both current and previous Bayesian anchors are available by feedback.
        t=31
        b=np.flatnonzero(test)[0]
        prefix=model.engine.ideal_locations(obs[b,:t+1],data.hit[s,b,:t+1],setting)
        errs[0]=max(errs[0],np.max(abs(diff(prefix[-1],target[b,t]))),abs(diff(prefix[-2],anchors["previous_estimate"][b,t])))
        assert anchors["previous_beam"][b,t]==obs[b,t-1]
        rec={"noise_sd":obs_sd,"test_blocks":old["test_blocks"],"models":{}}
        base=model.initial(params)
        for arm,anchor in anchors.items():
            assert np.all(anchor[:,0]==current[:,0])
            rows=gate_rows.copy()
            rows[...,0]=diff(actual,anchor);rows[...,1]=diff(target,anchor)
            assert np.array_equal(rows[...,2:],gate_rows[...,2:])
            if arm=="paddle":
                unit_ll=model.score(rows,base)[2]
            else:errs[1]=max(errs[1],np.max(abs(model.score(rows,base)[2]-unit_ll)))
            train=np.ascontiguousarray(rows[~test].reshape(-1,4))
            x=fit(train,params)
            logs[arm][test]=model.score(rows[test],x)[2].reshape(3,99)
            assert x[0]==x[1]
            pm=np.exp(gate_rows[test,:,2]);q=expit(x[4]) if x[4]>-25 else 0.
            # Replay using raw absolute current/next paddle angles and the chosen anchor.
            center=anchor[test]+x[0]*diff(target[test],anchor[test])
            k0,k1=3283/(1+np.exp(2*x[2:4]))
            def density(y,ym,ww,pstay):
                with np.errstate(divide="ignore"):
                    terms=[np.log(1-pstay)+vonmises.logpdf(np.deg2rad(y-ym),3283),
                           np.log(pstay*(1-q))+vonmises.logpdf(np.deg2rad(y-ww),k0),
                           np.log(pstay*q)+vonmises.logpdf(np.deg2rad(y-ww),k1)]
                return logsumexp(terms,axis=0)+np.log(np.pi/180)
            independent=density(actual[test],current[test],center,pm)
            errs[2]=max(errs[2],np.max(abs(independent-logs[arm][test])))
            if s==0:
                grid=np.arange(-180,180,.1)
                for idx in (0,15,80):
                    score=density(grid,current[test][0,idx],center[0,idx],pm[0,idx])
                    errs[3]=max(errs[3],abs(np.exp(score).sum()*.1-1))
            rec["models"][arm]={"theta":x.tolist(),"train_log_likelihood":model.score(train,x)[0],"heldout_nll":-logs[arm][test].mean()}
        folds.append(rec)
    errs[4]=np.max(abs(logs["paddle"]-parent))
    return dict(subject=data.ids[s],folds=folds),logs,subset,errs

def main():
    model.engine.library();model.native();model.inputs()
    with ProcessPoolExecutor(5) as pool:
        results=list(pool.map(evaluate_subject,range(30)))
    subjects,arrays,flags,errs=zip(*results)
    logs={k:np.stack([v[k] for v in arrays]) for k in ARMS}; flags=np.stack(flags)
    errors=np.max(errs,axis=0)
    # Outer-fit replay can differ slightly under near-identical float rounding of operationally equivalent angles.
    assert np.all(errors < [1e-8,1e-8,1e-8,1e-8,1e-6]),errors
    comparisons={}; split={}; personal={}
    n=flags.sum(axis=(1,2))
    for a,b in (("paddle","previous_estimate"),("paddle","previous_beam"),("previous_estimate","previous_beam")):
        d=logs[a]-logs[b]; key=a+"_over_"+b
        personal[key]=d.mean(axis=(1,2));comparisons[key]=model.paired(personal[key])
        per=(d*flags).sum(axis=(1,2))[n>0]/n[n>0]
        split[key]=dict(subject_weighted=model.paired(per),trial_weighted=float(d[flags].mean()))
    with (HERE/"participants.csv").open("w") as out:
        writer=csv.writer(out);writer.writerow(["subject",*ARMS,"n_previous_estimate_separation_gt15",*personal])
        for s,item in enumerate(subjects):
            writer.writerow([item["subject"],*[-logs[k][s].mean() for k in ARMS],n[s],*[v[s] for v in personal.values()]])
    gains={}
    for k in ARMS:
        g=np.array([[f["models"][k]["theta"][0] for f in s["folds"]] for s in subjects])
        gains[k]=dict(zip(("q25","median","q75"),np.quantile(g,[.25,.5,.75])))
    qa=dict(zip(("prefix_timing","unit_gain_across_anchors","scipy_trial_replay","normalization","parent_paddle_per_trial"),errors))
    out=dict(losses={k:float(-v.mean()) for k,v in logs.items()},comparisons=comparisons,
             separation_gt15=dict(n_responses=int(flags.sum()),n_participants=int((n>0).sum()),comparisons=split),
             gain_quantiles=gains,checks=qa,subjects=subjects)
    model.save_json(HERE/"results.json",out)
    np.savez_compressed(HERE/"heldout.npz",subjects=[s["subject"] for s in subjects],separation_gt15=flags,**logs)
    print({k:v for k,v in out.items() if k!="subjects"})
if __name__=="__main__":main()
