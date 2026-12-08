"""Within-block exogenous beam impulse by participant and shared stimulus trajectory."""
import os
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
for key in ("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","MPLCONFIGDIR","JOBLIB_TEMP_FOLDER"):
    os.environ[key]=str(WORK)
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
sys.dont_write_bytecode=True
import json
from collections import Counter
import numpy as np
from scipy.stats import t as student
BAYES=HERE.parents[2]
FINAL=BAYES.parent
SOURCE=FINAL.parents[1]/"codex/infer-pred-download/source"
sys.path.insert(0,str(BAYES))
from core import engine
engine.BUILD_DIR=WORK
engine.N_THREADS=1
ENVS=("random-walk-env","change-point-env")
sine=lambda x:np.sin(np.deg2rad(x))
wrap=engine.circ_diff

def read(env):
    bank=json.loads((SOURCE/"tasks/seq-data"/f"seq-data_config-{env}_nseq-100_seed-1.json").read_text())["seqs"]
    key=lambda a:np.array(a,dtype="<f8").tobytes()
    mapping={key(seq["obs"]):i for i,seq in enumerate(bank)}
    assert len(mapping)==100
    ids=[];idx=[];paddles=[]
    for directory in sorted((FINAL/"data"/env).glob("sub-*")):
        blocks=sorted((json.loads(p.read_text()) for p in directory.glob("*_block-*.json")),key=lambda b:b["blockIdx"])
        ids.append(directory.name.removeprefix("sub-"))
        assert [r["blockIdx"] for r in blocks]==list(range(15))
        seq=[]
        for r in blocks:
            assert r["subjectId"]==ids[-1] and r["trialIdx"]==list(range(100))
            i=mapping[key(r["obs"])]
            assert r["hmean"]==bank[i]["hmean"] and r["hsd"]==bank[i]["hsd"]
            seq.append(i)
        assert len(set(seq))==15
        idx.append(seq)
        paddles.append([r["betloc"] for r in blocks])
    a=np.stack([[r[k] for r in bank] for k in ("obs","hmean","hsd")])
    return np.array(ids),np.array(idx),np.array(paddles),a

def inference(y,idx,mask=None):
    selected=np.isfinite(y) if mask is None else mask&np.isfinite(y)
    counts=selected.sum(axis=(1,2))
    assert np.all(counts>0)
    w=selected/counts[:,None,None]/len(counts)
    assert abs(w.sum()-1)<1e-10
    point=float(np.sum(w*y))
    block=np.sum(w*(y-point),axis=2)
    ps=block.sum(axis=1)
    ss=np.bincount(idx.ravel(),weights=block.flatten(),minlength=100)
    nseq=np.unique(idx[selected.any(axis=-1)]).size
    nblock=int(selected.any(axis=-1).sum())
    def var(z,n):
        return np.sum(z*z)*n/(n-1)
    vp,vs,vi=var(ps,len(ps)),var(ss,nseq),var(block,nblock)
    assert vp+vs-vi>0, (vp,vs,vi)
    def interval(v,df):
        h=student.ppf(.975,df)*np.sqrt(v)
        return [float(point-h),float(point+h)]
    df=min(nseq,len(counts))-1
    se=np.sqrt(vp+vs-vi)
    return dict(mean=point,ci95=interval(se**2,df),participant_ci95=interval(vp,len(ps)-1),sequence_ci95=interval(vs,nseq-1),
                p_negative=float(student.cdf(point/se,df)),p_positive=float(student.sf(point/se,df)),
                p_two=float(2*student.sf(abs(point/se),df)),responses=int(selected.sum()),sequences=nseq,
                participants=len(counts),se=float(se),
                participant_estimates=(np.sum(w*y,axis=(1,2))*len(counts)).tolist())

def curves(pad,idx,a):
    obs,mu,sd=a[:,idx]
    eps=wrap(obs,mu); signs=np.sign(eps)
    assert (abs(eps)>0).all() and np.all(abs(eps)<180)
    curve={};aux={}
    for k in range(1,6):
        m=mu[:,:,:-k];h=signs[:,:,:-k]
        after=sine(pad[:,:,k:]-m)
        before=sine(pad[:,:,:-k]-m)
        z=h*(after-before)
        detail=dict(adjusted=inference(z,idx),raw=inference(h*after,idx),placebo=inference(h*before,idx))
        if k==2:
            stable=abs(wrap(mu[:,:,1:-1],m))<=20.
            std=abs(eps[:,:,:-k])/sd[:,:,:-k]
            masks={"stable_next_source":stable,"low_sd":sd[:,:,:-k]==10,"high_sd":sd[:,:,:-k]==30,
                   "small_abs_noise":std<.67449,"large_abs_noise":std>=.67449,"positive_branch":h>0,"negative_branch":h<0}
            for name,mask in masks.items():
                detail[name]=inference(z,idx,mask)
            detail["balanced_sign_mean"]=.5*(detail["positive_branch"]["mean"]+detail["negative_branch"]["mean"])
            aux["primary_block_means"]=z.mean(axis=2)
        curve[str(k)]=detail
    return curve,aux

def ref_aims(env,bank):
    obs=bank[0]
    if env==ENVS[0]:
        aims=np.stack([engine.ideal_locations(o,np.zeros(len(o),np.uint8),engine.main_model()) for o in obs])
    else:
        sys.path.insert(0,str(SOURCE/"analysis"))
        import infer_pred_model, utils
        task=utils.config.load_config_with_name("change-point-env.yaml", "task")
        spec=utils.config.load_config_with_name("change-point.yaml","model/main")
        model=infer_pred_model.get_model(utils.config.create_joint_config(task,spec))
        aims=np.stack([model.compute_ideal_bet_given_obs(o)[:,0] for o in obs])
    p=np.zeros_like(aims)
    p[:,1:]=aims[:,:-1]
    return p

def main(which):
    out={};aux={};stds=[];idsets=[]
    for env in ENVS:
        ids,idx,pad,a=read(env)
        idsets.append(set(ids))
        obs,mu,sd=a
        eps=wrap(obs,mu)
        std=eps/sd
        stds.append(np.round(std.ravel(),10))
        signs=np.sign(eps)
        counts=np.bincount(idx.ravel(),minlength=100)
        y=ref_aims(env,a)[idx] if which=="bayes" else pad
        cur,arr=curves(y,idx,a)
        align=float((signs[:,:-1]*sine(mu[:,1:]-mu[:,:-1])).mean())
        summary=dict(exposure_counts=dict(sorted(Counter(map(int,counts)).items())),
                     sign_positive_fraction=float((signs>0).mean()),
                     lag1_sign_correlation=float(np.corrcoef(signs[:,1:].flatten(),signs[:,:-1].flatten())[0,1]),
                     sign_future_source_sine_alignment=align, unique_standardized_residuals=len(np.unique(stds[-1])),
                     curve=cur)
        out[env]=summary
        aux[env+"_sequence_index"]=idx
        aux[env+"_subjects"]=ids
        for k,v in arr.items():aux[env+"_"+k]=v
        if which=="bayes": aux[env+"_prebeam_aim"]=y
        print(env,[(k,v["adjusted"]["mean"],v["adjusted"]["ci95"]) for k,v in cur.items()],flush=True)
    out["shared_subject_ids"]=len(idsets[0]&idsets[1])
    out["shared_standardized_residuals_rounded_1e10"]=len(np.intersect1d(*stds))
    out["shared_absolute_standardized_residuals_rounded_1e10"]=len(np.intersect1d(np.abs(stds[0]),np.abs(stds[1])))
    (HERE/f"{which}.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/f"{which}.npz",**aux)
if __name__=="__main__":
    assert len(sys.argv)==2 and sys.argv[1] in ("human","bayes")
    main(sys.argv[1])
