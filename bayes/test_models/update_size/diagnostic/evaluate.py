"""Train-only comparison of diagnostic and sign-blind retrospective credit."""
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

HERE=Path(__file__).resolve().parent
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.stats import t as student
import credit

BASE_GRID=(0.,-.5,.5,-1.,1.)
SIGNED=(0.,.5,1.,2.,-.5,-1.,-2.)
ARMS=("candidate","rival","reverse","free","neutral","categorical","transient")


def log_beta(g,conf,b):
    return b[0]*g["miss"] + b[1]*np.minimum(g["size"]/30,2.) + b[2]*conf


def power(x):
    return np.exp2(np.clip(x,-3,3))


def mean_delta(x,mask=None):
    mask=np.ones(x.shape,dtype=bool) if mask is None else np.broadcast_to(mask,x.shape)
    count=mask.sum((1,2))
    vec=np.divide(np.where(mask,x,0.).sum((1,2)),count,out=np.full(len(x),np.nan),where=count>0)
    z=vec[np.isfinite(vec)]
    if not len(z):
        return dict(people=0,trials=0)
    se=z.std(ddof=1)/np.sqrt(len(z)) if len(z)>1 else 0.
    margin=student.ppf(.975,max(1,len(z)-1))*se
    mean=z.mean()
    p=2*student.sf(abs(mean/se),len(z)-1) if se else 1.
    return dict(gain=float(mean),sem=float(se),ci95=[float(mean-margin),float(mean+margin)],p=float(p),
                better=int((z>1e-10).sum()),worse=int((z<-1e-10).sum()),ties=int((abs(z)<=1e-10).sum()),
                trials=int(count.sum()),people=len(z),participant_gains=[float(v) if np.isfinite(v) else None for v in vec])


def one_person(s):
    data,archive=c.inputs()
    obs,paddle,width=(a[s] for a in (data.obs,data.paddle,data.width))
    g=c.features(obs,paddle,width)
    q=credit.probabilities(obs,paddle,g)
    conf=np.maximum(0.,2*q-1)
    sign=g["sign"]
    scores={name:np.empty(sign.shape) for name in ARMS}
    scores.update(q=q,sign=sign,eligible=g["eligible"],candidate_beta=np.empty_like(q),rival_beta=np.empty_like(q),
                  free_beta=np.empty_like(q),candidate_aim=np.empty_like(q),transient_aim=np.empty_like(q))
    prior_action=np.zeros_like(q,dtype=bool)
    prior_action[:,1:]=abs(c.circ(paddle[:,1:-1],paddle[:,:-2]))>1e-9
    scores["prior_action_moved"]=prior_action
    fits=[]
    for f,old in enumerate(archive[s]["folds"]):
        sd=old["noise_sd"]
        train,test=c.fold_masks(f)
        np.testing.assert_array_equal(np.flatnonzero(test),old["test_blocks"])
        score=c.paper_scorer(obs,paddle,old["params"])
        cache={}
        def run(b,k=0.,kind="signed"):
            k=float(k)
            key=(tuple(b),k,"same" if k==0 else kind)
            if key not in cache:
                unsigned=log_beta(g,conf,b)
                weight=conf if kind!="categorical" else 1.
                beta=power(unsigned+k*sign*weight)
                aim=c.trajectory(obs,sd,beta,retained=power(unsigned) if kind=="transient" and k else None)
                lp=score(aim)
                cache[key]=(float(lp[train].sum()),lp,aim,beta)
            return cache[key]
        neutral=run([0.,0.,0.])
        assert abs(-neutral[1][test].mean()-old["heldout_log_loss"])<2e-7
        b=[0.,0.,0.]
        for j in range(len(b)):
            trial=[]
            for v in BASE_GRID:
                h=b.copy()
                h[j]=v
                trial.append(run(h)[0])
            b[j]=BASE_GRID[np.argmax(trial)]
        direction=[run(b,k)[0] for k in SIGNED]
        selected={}
        for arm,which in (("candidate",[i for i,k in enumerate(SIGNED) if k>=0]),
                          ("reverse",[i for i,k in enumerate(SIGNED) if k<=0]),
                          ("free",range(len(SIGNED)))):
            selected[arm]=SIGNED[max(which,key=lambda i:direction[i])]
        cat_scores=[run(b,k,"categorical")[0] for k in SIGNED[:4]]
        selected["categorical"]=SIGNED[np.argmax(cat_scores)]
        selected.update(rival=0.,neutral=0.,transient=selected["candidate"])
        for arm in ARMS:
            if arm=="neutral":
                result=neutral
            else:
                kind=arm if arm in ("categorical","transient") else "signed"
                result=run(b,selected[arm],kind)
            scores[arm][test]=result[1][test]
            if arm in ("candidate","rival","free"):
                scores[arm+"_beta"][test]=result[3][test]
            if arm in ("candidate","transient"):
                scores[arm+"_aim"][test]=result[2][test]
        fits.append(dict(fold=f,test_blocks=old["test_blocks"],noise_sd=sd,response=old["params"],
             b_miss=b[0],b_edge=b[1],b_conf=b[2],selected_k=selected,
             signed_train_log_likelihood=direction,categorical_train_log_likelihood=cat_scores,
             clipped_over_under_factor_at_full_confidence=[float(power(b[0]+b[2]+k)) for k in (selected["candidate"],-selected["candidate"])]))
    # Validation only, evaluated once forecasts have been written.
    folder=c.engine.DATA_DIR/("sub-"+data.ids[s])
    blocks=sorted((json.loads(p.read_text()) for p in folder.glob("*_block-*.json")),key=lambda a:a["blockIdx"])
    np.testing.assert_allclose(np.array([b["obs"] for b in blocks]),obs)
    scores["true_label_correct"]=credit.hidden_check(np.array([b["hmean"] for b in blocks]),paddle,g)
    np.savez_compressed(WORK/f"person-{s}.npz",**scores)
    return dict(subject=data.ids[s],folds=fits)


def summarize(arr,folds):
    diff=arr["candidate"]-arr["rival"]
    q,sign=arr["q"],arr["sign"]
    carry=np.zeros_like(sign,dtype=bool)
    carry[:,:,1:]=(sign[:,:,:-1]!=0)&(sign[:,:,1:]==0)
    later=arr["candidate"]-arr["transient"]
    out=dict(primary=mean_delta(diff))
    for a,b in [("candidate","neutral"),("rival","neutral"),("reverse","rival"),("free","rival"),
                ("candidate","reverse"),("candidate","categorical"),("categorical","rival"),("candidate","transient")]:
        out[a+"_vs_"+b]=mean_delta(arr[a]-arr[b])
    out["dormant_carry"]=mean_delta(later,carry)
    for name,mask in [("over",sign>0),("under",sign<0),("untagged",sign==0),
                      ("high",(sign!=0)&(q>=.75)),("low",(sign!=0)&(q<.75))]:
        if name!="untagged":
            x=q[mask]
            correct=arr["true_label_correct"][mask]
            g={}
            for a in ("candidate","rival","free"):
                beta=arr[a+"_beta"][mask]
                g[a+"_geomean_beta"]=float(np.exp(np.log(beta).mean()))
            out[name+"_credit"]=dict(trials=int(mask.sum()),mean_q=float(x.mean()),
                    hidden_center_agreement=float(correct.mean()),brier=float(np.square(x-correct).mean()),**g)
        out[name+"_gain"]=mean_delta(diff,mask)
    for name,mask in (("intervening_move",arr["prior_action_moved"]),("intervening_stay",~arr["prior_action_moved"])):
        out["carry_"+name]=mean_delta(later,carry&mask)
    for arm in ("candidate","free","reverse","categorical"):
        ks=[f["selected_k"][arm] for p in folds for f in p["folds"]]
        out[arm+"_k_counts"]={str(k):ks.count(k) for k in SIGNED}
    out["mean_loss"]={a:float(-arr[a].mean()) for a in ARMS}
    return out


def check_cue():
    obs=np.array([[350.,41.,319.,92.,30.,285.,25.,104.]])
    pad=np.array([[342.,60.,348.,55.,305.,220.,321.,20.]])
    w=np.full_like(obs,60.)
    g=c.features(obs,pad,w)
    q=credit.probabilities(obs,pad,g)
    alt=credit.probabilities(obs,pad,g,direct=True)
    np.testing.assert_allclose(q,alt,atol=5e-12,rtol=0)
    wrap_obs=np.array([[338.,30.,340.,35.,40.,45.,60.,80.]])
    wrap_pad=np.array([[330.,75.,280.,340.,345.,350.,5.,30.]])
    sign=c.features(wrap_obs,wrap_pad,w)["sign"]
    assert sign[0,2]==1 and np.all(sign[:,:2]==0)
    altered=obs.copy()
    altered[:,4:]+=151
    q2=credit.probabilities(altered,pad,c.features(altered,pad,w))
    np.testing.assert_array_equal(q[:,:5],q2[:,:5])
    shifted=credit.probabilities((obs+37)%360,(pad+37)%360,c.features((obs+37)%360,(pad+37)%360,w))
    np.testing.assert_allclose(q,shifted,atol=3e-12,rtol=0)
    # Exercise a nonzero probability strictly away from the boundary.
    assert np.any((q>0)&(q<1))
    return dict(positive_matrix_max_error=float(np.max(abs(q-alt))),synthetic_posterior_q=q.tolist(),
                future_beam_first_changed=4,unaffected_cue_indices=list(range(5)))


def main():
    checks=check_cue()
    data,archive=c.inputs()
    c.native()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for r in pool.map(one_person,range(len(data.ids))):
            rows.append(r)
            print("finished",len(rows),flush=True)
    collects={}
    for s in range(len(rows)):
        with np.load(WORK/f"person-{s}.npz") as single:
            for k in single.files:
                collects.setdefault(k,[]).append(single[k])
    arrays={k:np.stack(val) for k,val in collects.items()}
    assert all(np.all(np.isfinite(v)) for v in arrays.values())
    checks["neutral_archive_max_person_loss_error"]=float(np.max(abs(-arrays["neutral"].mean((1,2))-
                                         [a["heldout_log_loss"] for a in archive])))
    summary=summarize(arrays,rows)
    np.savez_compressed(HERE/"heldout.npz",subjects=np.array(data.ids),**arrays)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,checks=checks,subjects=rows,
               signed_grid=SIGNED,unsigned_grid=BASE_GRID),indent=1,allow_nan=False)+"\n")
    print("primary",summary["primary"]["gain"],summary["primary"]["sem"])


if __name__=="__main__":
    main()
