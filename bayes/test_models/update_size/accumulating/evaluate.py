"""Assess a signed, decaying history of movement-size errors."""
from pathlib import Path
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import sys
import json
from itertools import product
from functools import lru_cache
import numpy as np
from scipy.stats import t,ttest_1samp,vonmises
from scipy.special import erf
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c
from core import reference

LAM=(0.,.5,.8)
UNSIGNED=(0.,-.5,.5)
SIGNED=(0.,.5,-.5,1.,-1.,2.,-2.)
NAMES=("candidate","rival","reverse","free","neutral","one","one_rival","policy")
MATCHED=("matched_policy","matched_one","matched_unsigned")
FIELDS=("target_candidate","target_policy","target_one","target_matched_policy","target_matched_one","target_matched_unsigned","exponent","unsigned_exponent","signed_trace","sign","miss","quiet","reversal")
GRID=sorted(product(LAM,UNSIGNED,UNSIGNED,SIGNED),key=lambda x:(abs(x[3]),abs(x[1])+abs(x[2]),x[0],x))
EMPTY=(0.,0.,0.,0.)

def trace(x,lam):
    z=np.array(x,float,copy=True)
    for j in range(1,z.shape[-1]):
        z[...,j]+=lam*z[...,j-1]
    return z

def masks(sign):
    quiet=np.zeros(sign.shape,bool)
    rev=np.zeros(sign.shape,bool)
    for j in range(3,sign.shape[1]):
        quiet[:,j]=(sign[:,j]==0)&(sign[:,j-1]==0)&np.any(sign[:,max(0,j-3):j-1]!=0,axis=1)
    for j in range(1,sign.shape[1]):
        prev=np.zeros(sign.shape[0])
        for i in range(max(0,j-5),j):
            prev=np.where(sign[:,i]!=0,sign[:,i],prev)
        rev[:,j]=sign[:,j]*prev<0
    return quiet,rev

def eligible(key,setting):
    lam,b,v,a=setting
    if key=="neutral":return setting==EMPTY
    if key=="rival":return a==0
    if key=="candidate" or key=="policy":return a>=0
    if key=="reverse":return a<=0
    if key=="one":return a>=0 and lam==0
    if key=="one_rival":return a==0 and lam==0
    return True

def variants(g):
    sign=g["sign"]
    other=np.asarray(g["miss"],bool)&(sign==0)
    memory={l:tuple(trace(x,l) for x in (sign,abs(sign),other)) for l in LAM}
    @lru_cache(None)
    def beta(setting,one=False):
        l,b,v,a=setting
        signed,u,m=memory[l]
        logu=b*u+v*m
        ordinary=np.exp2(np.clip(logu,-3,3))
        adaptive=np.exp2(np.clip(logu+a*(sign if one else signed),-3,3))
        return adaptive,ordinary
    return beta,memory

def paired(x):
    x=np.asarray(x)
    mean=x.mean()
    se=x.std(ddof=1)/np.sqrt(len(x))
    h=t.ppf(.975,len(x)-1)*se
    return dict(mean=float(mean),ci95=[float(mean-h),float(mean+h)],positive=int((x>1e-10).sum()),zero=int((abs(x)<=1e-10).sum()),negative=int((x< -1e-10).sum()),p=float(ttest_1samp(x,0).pvalue) if se>0 else 1.,participants=len(x))

def audit_trajectory(obs,paddle,aim,params):
    p=(1-params["p_stay_lapse"])*erf(np.abs(c.circ(obs[:,:-1],paddle[:,:-1]))/(np.sqrt(2)*params["sigma_resp"]))/erf(180/(np.sqrt(2)*params["sigma_resp"]))
    km=reference.kappa_from_sd(params["move_sd_deg"])
    y=paddle[:,1:]
    with np.errstate(divide="ignore"):
        stay=np.log1p(-p)+vonmises.logpdf(np.deg2rad(c.circ(y,paddle[:,:-1])),3283.)
        move=np.log(p)+vonmises.logpdf(np.deg2rad(c.circ(y,aim)),km)
    return np.logaddexp(stay,move)+np.log(np.pi/180)

def test_signals():
    # Current observation receives the cue from the PRECEDING beam, not its own feedback.
    pos=np.array([[350.,350.,20.,20.,20.,20.,20.]])
    obs=np.array([[350.,350.,10.,50.,15.,20.,20.]])
    wid=np.full_like(pos,10.)
    g=c.features(obs,pos,wid)
    assert g["sign"][0,3]==1
    g2=c.features((-obs)%360,(-pos)%360,wid)
    np.testing.assert_array_equal(g2["sign"],g["sign"])
    sign=g["sign"]
    trace1=trace(sign,.5)
    assert trace1[0,3]==1 and trace1[0,4]==.5 and trace1[0,5]==.25
    np.testing.assert_allclose(trace1[:,:4],trace(sign[:,:4],.5))
    later=obs.copy();later[:,4:]+=67
    np.testing.assert_array_equal(c.features(later,pos,wid)["sign"][:,:5],sign[:,:5])
    # Checks propagation after a single cue while the unsigned prior stays ordinary.
    exponent=np.ones((1,6)); exponent[0,3]=2.
    durable=c.trajectory(obs,17.,exponent)
    temporary=c.trajectory(obs,17.,exponent,retained=np.ones_like(exponent))
    assert np.all(abs(c.circ(durable[:,:4],temporary[:,:4]))<1e-9)
    assert np.any(abs(c.circ(durable[:,4:],temporary[:,4:]))>.1)
    return dict(cues=sign[0].tolist(),trace=trace1[0].tolist(),durable_target=durable[0].tolist(),policy_target=temporary[0].tolist())

def run_person(s,data,archive):
    obs,pad,width=data.obs[s],data.paddle[s],data.width[s]
    g=c.features(obs,pad,width)
    beta,memory=variants(g)
    arrays={key:np.zeros(g["sign"].shape) for key in (*NAMES,*MATCHED,*FIELDS)}
    arrays["sign"]=g["sign"]
    arrays["miss"]=g["miss"]
    arrays["quiet"],arrays["reversal"]=masks(g["sign"])
    records=[]
    checks=[0.,0.,0.]
    for f,orig in enumerate(archive["folds"]):
        train,held=c.fold_masks(f)
        sd=orig["noise_sd"]
        score=c.paper_scorer(obs,pad,orig["params"])
        obs_fit=obs[:,:-1]
        # Most settings are screened only; no held-out scores enter the ranking.
        approx={}
        for setting in GRID:
            read,stored=beta(setting)
            for phase in ("learn","policy"):
                if phase=="policy" and setting[3]<0:continue
                if phase=="policy" and setting[3]==0:
                    approx[(phase,setting)]=approx[("learn",setting)]
                    continue
                a=c.kalman_trajectory(obs_fit,sd,read,retained=stored if phase=="policy" else None)
                approx[(phase,setting)]=float(score(a)[train].mean())
        # Pool each arm's screen winners; no candidate is lost from a nested comparison.
        ranked={}
        pool={EMPTY}
        for key in NAMES:
            phase="policy" if key=="policy" else "learn"
            ranked[key]=sorted((v for v in GRID if eligible(key,v)),key=lambda v:-approx[(phase,v)])
            pool.update(ranked[key][:2])
        exact={}
        for setting in sorted(pool,key=GRID.index):
            read,stored=beta(setting)
            for phase in ("learn","policy"):
                if phase=="policy" and setting[3]<0:continue
                if phase=="policy" and setting[3]==0:
                    exact[(phase,setting)]=exact[("learn",setting)]
                    continue
                a=c.trajectory(obs_fit,sd,read,retained=stored if phase=="policy" else None)
                ll=score(a)
                exact[(phase,setting)]=(float(ll[train].mean()),a,ll)
        best={}
        rec={}
        for key in NAMES:
            phase="policy" if key=="policy" else "learn"
            choices=[i for i in GRID if i in pool and eligible(key,i)]
            setting=choices[0]
            for candidate in choices[1:]:
                if exact[(phase,candidate)][0]>exact[(phase,setting)][0]+1e-12:
                    setting=candidate
            value,a,ll=exact[(phase,setting)]
            arrays[key][held]=ll[held]
            if key in ("candidate","one","policy"):
                arrays["target_"+key][held]=a[held]
            best[key]=setting
            rec[key]=dict(decay=setting[0],unsigned_eligible=setting[1],unsigned_other_miss=setting[2],signed_strength=setting[3],
                isolated_over=2**(setting[1]+setting[3]),isolated_under=2**(setting[1]-setting[3]),train_nll=-value,heldout_nll=-ll[held].mean(),
                screened_rank=ranked[key].index(setting)+1,n_exact=len(choices),screen_top_exact_train_gap=value-exact[(phase,ranked[key][0])][0])
        for key in ("candidate","free","reverse"):
            assert rec[key]["train_nll"]<=rec["rival"]["train_nll"]+1e-10
        setting=best["candidate"]
        read,stored=beta(setting)
        b,a,ll=exact[("policy",setting)]
        for name_,target,terms in (("matched_policy",a,ll),):
            arrays[name_][held]=terms[held]
            arrays["target_"+name_][held]=target[held]
        for name_, ex in (("matched_one",beta(setting,one=True)[0]),("matched_unsigned",stored)):
            a=c.trajectory(obs_fit,sd,ex)
            arrays[name_][held]=score(a)[held]
            arrays["target_"+name_][held]=a[held]
        arrays["exponent"][held]=read[held]; arrays["unsigned_exponent"][held]=stored[held]
        arrays["signed_trace"][held]=memory[setting[0]][0][held]
        checks[0]=max(checks[0],abs(rec["neutral"]["heldout_nll"]-orig["heldout_log_loss"]))
        _,a,ll=exact[("learn",setting)]
        checks[1]=max(checks[1],float(abs(audit_trajectory(obs,pad,a,orig["params"])-ll).max()))
        checks[2]=max(checks[2],float(np.max(abs(c.circ(a,c.kalman_trajectory(obs_fit,sd,read))))))
        records.append(dict(fold=f,test_blocks=np.flatnonzero(held).tolist(),settings=rec,noise_sd=sd))
    return arrays,records,checks

def summarize(arrays,people,checks,synthetic):
    out=dict(loss={k:float(-arrays[k].mean()) for k in (*NAMES,*MATCHED)},gain={},subsets={},fits={},checks=dict(archive_fold_error=max(v[0] for v in checks),independent_density_error=max(v[1] for v in checks),max_candidate_target_approx_error_deg=max(v[2] for v in checks),synthetic=synthetic))
    for a,b in (("candidate","rival"),("candidate","neutral"),("candidate","reverse"),("free","candidate"),("free","reverse"),("reverse","rival"),("candidate","one"),("candidate","policy"),("candidate","matched_policy"),("candidate","matched_one"),("candidate","matched_unsigned"),("one","one_rival"),("policy","rival")):
        out["gain"][a+"_over_"+b]=paired((arrays[a]-arrays[b]).mean(axis=(1,2)))
    sign=arrays["sign"]
    subset={"over":sign>0,"under":sign<0,"classified":sign!=0,"quiet":arrays["quiet"],"reversal":arrays["reversal"],"all":np.ones(sign.shape,bool)}
    for name,mask in subset.items():
        count=mask.sum(axis=(1,2))
        def local(x):
            keep=count>0
            return paired((x*mask).sum(axis=(1,2))[keep]/count[keep])
        out["subsets"][name]=dict(n=int(mask.sum()),participants=int((count>0).sum()),gain_over_blind=local(arrays["candidate"]-arrays["rival"]),gain_over_one=local(arrays["candidate"]-arrays["one"]),gain_over_policy=local(arrays["candidate"]-arrays["policy"]),frozen_gain_over_policy=local(arrays["candidate"]-arrays["matched_policy"]),frozen_gain_over_one=local(arrays["candidate"]-arrays["matched_one"]),gap_to_matched_policy_deg=float(abs(c.circ(arrays["target_candidate"],arrays["target_matched_policy"]))[mask].mean()),gap_to_matched_one_deg=float(abs(c.circ(arrays["target_candidate"],arrays["target_matched_one"]))[mask].mean()))
    for key in NAMES:
        fits=[f["settings"][key] for p in people for f in p["folds"]]
        a=np.array([r["signed_strength"] for r in fits])
        out["fits"][key]=dict(positive=int((a>0).sum()),zero=int((a==0).sum()),negative=int((a<0).sum()),decay_counts={str(l):sum(v["decay"]==l for v in fits) for l in LAM},median_exponent_over=float(np.median([r["isolated_over"]for r in fits])),median_exponent_under=float(np.median([r["isolated_under"]for r in fits])),straddle_one=sum(r["isolated_over"]>1 and r["isolated_under"]<1 for r in fits),screen_first_won=sum(r["screened_rank"]==1 for r in fits),max_exact_reranking_gain=max(r["screen_top_exact_train_gap"] for r in fits))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--subjects",type=int,default=30)
    n=p.parse_args().subjects
    data,archive=c.inputs()
    synthetic=test_signals()
    print("Synthetic pulse checks passed",flush=True)
    arr={};people=[];checks=[]
    for s in range(n):
        a,fold,check=run_person(s,data,archive[s])
        people.append(dict(subject=data.ids[s],folds=fold));checks.append(check)
        for k,v in a.items():arr.setdefault(k,[]).append(v)
        print(f"Participant {s+1}/{n}, archive error {check[0]:.2g}",flush=True)
    arrays={k:np.array(v) for k,v in arr.items()}
    assert max(v[0] for v in checks)<1e-7 and max(v[1] for v in checks)<1e-7
    if n<30:return
    summary=summarize(arrays,people,checks,synthetic)
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**arrays)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=people),indent=1,allow_nan=False)+"\n")
    print(summary["gain"]["candidate_over_rival"],flush=True)

if __name__=="__main__":
    main()
