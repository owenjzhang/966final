"""One-update selection of a recently expressed aim versus retrieval from motor history."""
from pathlib import Path
import os
import sys
import json
import tempfile
import importlib.util
HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
for name in ["OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"]:
    os.environ[name]="1"
for name in ["TMPDIR","TMP","TEMP","CLANG_MODULE_CACHE_PATH","XDG_CACHE_HOME","NUMBA_CACHE_DIR"]:
    os.environ[name]=str(WORK)
tempfile.tempdir=str(WORK)
sys.dont_write_bytecode=True
BAYES=HERE.parents[2]
sys.path.insert(0,str(BAYES))
from core import engine,rule
engine.BUILD_DIR=WORK
spec=importlib.util.spec_from_file_location("tolerance",BAYES/"models/tolerance_zone/evaluate.py")
tolerance=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tolerance)

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,i0e,logsumexp
from scipy.stats import t as student,ttest_1samp
from numba import njit
from math import cos,log,exp,pi

ARCHIVE=BAYES/"test_models/visible_target"
ALPHAS=(0,.125,.25,.5,.75,1.)
SCALES=(1.,.5,2.)
ARMS=("archive","momentum","motor","belief","sample")
diff=engine.circ_diff
rad=np.pi/180


def ln(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def vm(y,mu,k):
    return k*(np.cos(rad*(y-mu))-1)-np.log(360*i0e(k))


def plans(target,theta,state,half,gain):
    inside=np.clip(target,-half,half)
    ordinary=(theta[5]+theta[7]*state)*inside+theta[6]*(target-inside)
    ordinary=np.sign(ordinary)*np.hypot(ordinary,np.exp(theta[8]))
    special=gain*target
    variance=np.exp(2*(theta[9]+theta[12]*np.log1p(abs(ordinary)/15)))
    return ordinary,special,3283/(1+variance),3283/(1+np.exp(2*theta[10])*variance)


def decode(y,delta,theta,state,half,gate,fit):
    mu,sp,kn,kw=plans(delta,theta,state,half,fit["gain"])
    ks=3283/(1+np.exp(2*theta[14]))
    pwide=expit(theta[11])
    mixed=np.logaddexp(ln(1-pwide)+vm(y,mu,kn), ln(pwide)+vm(y,mu,kw))
    alt=vm(y,sp,ks)
    stay=vm(y,0,3283.)
    pi0,rho,gap=fit["pi"],fit["rho"],fit["delta"]
    p0=expit(np.clip(gate-pi0*gap,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
    p1=expit(np.clip(gate+(1-pi0)*gap,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
    q=np.full(len(y),pi0)
    prior=np.zeros_like(y)
    post=np.zeros(y.shape+(3,))
    ll=np.empty_like(y)
    for t in range(y.shape[1]):
        prior[:,t]=q
        l0=ln(1-q)+ln(1-p0[:,t])+stay[:,t]
        l1=ln(q)+ln(1-p1[:,t])+stay[:,t]
        l2=ln(1-q)+ln(p0[:,t])+mixed[:,t]
        l3=ln(q)+ln(p1[:,t])+alt[:,t]
        ll[:,t]=logsumexp(np.stack([l0,l1,l2,l3]),axis=0)
        post[:,t,0]=np.exp(np.logaddexp(l0,l1)-ll[:,t])
        post[:,t,1]=np.exp(l2-ll[:,t])
        post[:,t,2]=np.exp(l3-ll[:,t])
        q=(1-rho)*pi0+rho*np.exp(np.logaddexp(l1,l3)-ll[:,t])
    assert np.max(abs(post.sum(axis=-1)-1))<1e-12
    probabilities=np.stack([(1-prior)*(1-p0)+prior*(1-p1),(1-prior)*p0*(1-pwide),
                             (1-prior)*p0*pwide,prior*p1],axis=-1)
    assert np.max(abs(probabilities.sum(axis=-1)-1))<1e-12
    return ll,post,mu,sp,probabilities


def next_cues(sd,x,b,pad,mu,sp,post):
    """Pre-feedback centers relative to old B; prior masses come from the previous response."""
    n=x.shape[1]
    k=np.ones(n)
    var=sd**2
    predictive=np.ones(n)
    for t in range(1,n):
        prior=var+engine.DRIFT_SD**2
        predictive[t]=prior+sd**2
        k[t]=prior/predictive[t]
        var=k[t]*sd**2
    offsets=np.zeros(x.shape+(3,))
    offsets[:,1:,1]=diff(pad[:,:-1]+mu[:,:-1],b[:,:-1])
    offsets[:,1:,2]=diff(pad[:,:-1]+sp[:,:-1],b[:,:-1])
    means=np.zeros_like(offsets)
    means[:,1:]=b[:,:-1,None]+offsets[:,1:]
    residual=diff(x[...,None],means)
    # Wrapped normal predictive evidence for each proposed prior mean.
    terms=[-(residual+360*m)**2/(2*predictive[None,:,None]) for m in range(-3,4)]
    likelihood=logsumexp(terms,axis=0)
    likelihood[:,0]=0
    weights=np.zeros_like(post)
    weights[:,0,0]=1
    weights[:,1:]=post[:,:-1]
    shift=offsets*(1-k)[None,:,None]
    return weights,likelihood,shift


def reweight(weights,likelihood,alpha):
    w=weights.copy()*alpha
    w[...,0]+=1-alpha
    logp=ln(w)+likelihood
    after=np.exp(logp-logsumexp(logp,axis=-1,keepdims=True))
    return w,after


def prepare(delta,theta,state,half,fit,probabilities,y):
    mu,sp,kn,kw=plans(delta,theta,state,half,fit["gain"])
    ks=3283/(1+np.exp(2*theta[14]))
    return np.stack([ln(probabilities[...,0])+vm(y,0,3283.),
                     ln(probabilities[...,1])-np.log(360*i0e(kn)),
                     ln(probabilities[...,2])-np.log(360*i0e(kw)),
                     ln(probabilities[...,3])-np.log(360*i0e(ks)),
                     rad*(y-mu),rad*(y-sp),kn,kw,np.full_like(kw,ks)],axis=-1)


def makepack(rows,weights):
    """Collapse weighted components where possible. Cache all terms independent of momentum."""
    weights=np.moveaxis(weights,-1,0)
    logweights=ln(weights)
    stay=rows[0][...,0]
    coeff=[]
    for row,lw in zip(rows,logweights):
        for j,ang,k in ((1,4,6),(2,4,7),(3,5,8)):
            coeff.append(np.stack([row[...,j]+lw,row[...,ang],row[...,k]],axis=-1))
    out=np.stack(coeff,axis=-2)
    return np.ascontiguousarray(stay),np.ascontiguousarray(out)


@njit
def per_trial(stay,terms,velocity,momentum):
    logp=np.empty_like(stay)
    for b in range(stay.shape[0]):
        for t in range(stay.shape[1]):
            top=stay[b,t]
            z=1.
            for j in range(terms.shape[2]):
                w,angle,k=terms[b,t,j]
                v=w+k*(cos(angle-pi/180*velocity[b,t]*momentum)-1)
                if v>top:
                    z=z*exp(top-v)+1
                    top=v
                else:
                    z+=exp(v-top)
            logp[b,t]=top+log(z)
    return logp


def fit_momentum(pack,v,train):
    parts=[np.ascontiguousarray(x[train]) for x in pack]
    velocity=np.ascontiguousarray(v[train])
    def loss(m):
        return -per_trial(parts[0],parts[1],velocity,m).mean()
    seeds=np.linspace(-.5,.5,9)
    scores=[loss(m) for m in seeds]
    best=min(zip(scores,seeds))
    best_i=np.argmin(scores)
    lo,hi=seeds[max(0,best_i-1)],seeds[min(len(seeds)-1,best_i+1)]
    opt=minimize_scalar(loss,bounds=(lo,hi),method="bounded",options={"xatol":2e-6})
    return min(best,(opt.fun,opt.x))


def paired(a):
    a=np.array(a);mu=float(a.mean())
    if len(a)<2:
        return dict(mean=mu,n=len(a))
    se=float(a.std(ddof=1)/np.sqrt(len(a)))
    rng=float(student.ppf(.975,len(a)-1)*se)
    return dict(mean=mu,se=se,ci95=[mu-rng,mu+rng],p=float(ttest_1samp(a,0).pvalue) if se else 1.,
                n=len(a),better=int((a>1e-8).sum()),tied=int((abs(a)<=1e-8).sum()),worse=int((a< -1e-8).sum()))


def mean_offsets(w,s):
    return np.sum(w*s,axis=-1)


def main():
    data=engine.load_data()
    trials=rule.Trials(data)
    gate=tolerance.gate(trials)[0]
    states=trials.recent_fraction(tolerance.MEMORY)-rule.NEUTRAL_FRACTION
    static=json.loads((ARCHIVE/"followup_results.json").read_text())["subjects"]
    hmm=json.loads((ARCHIVE/"persistent_gain/anchor/fits.json").read_text())
    with np.load(ARCHIVE/"persistent_gain/anchor/heldout.npz") as a:
        assert list(a["subjects"])==data.ids
        expected=a["paddle_persistent"]
    logs={m:np.empty_like(expected) for m in ARMS}
    match=np.zeros_like(expected);target_gap=np.zeros_like(expected);target_gap_fitted=np.zeros_like(expected)
    flag=np.zeros(expected.shape,bool)
    select=[];checks=dict(archive_replay=0., archive_packed_replay=0., identical_readout=0., first_trial=0.,
                          maximum_weight_error=0., intervention_prefix=0.)
    for s,sub in enumerate(data.ids):
        x=data.obs[s,:,:-1];pad=data.paddle[s,:,:-1];y=trials.move[s];state=states[s];half=trials.half[s]
        v=np.zeros_like(y);v[:,1:]=y[:,:-1]
        cache={}
        assert static[s]["subject"]==sub
        for f,record in enumerate(static[s]["folds"]):
            h=hmm[5*s+f]
            test=np.arange(15)%5==f
            assert h["subject"]==sub and h["test_blocks"]==record["test_blocks"]==np.flatnonzero(test).tolist()
            sd=record["noise_sd"];theta=np.array(record["theta"]);fit=h["models"]["paddle"]
            if sd not in cache:
                cache[sd]=np.stack([engine.ideal_locations(o,hh,engine.constant_noise(sd))[:-1] for o,hh in zip(data.obs[s],data.hit[s])])
            b=cache[sd];delta=diff(b,pad)
            eta=np.einsum("bti,i->bt",gate[s],theta[:5])
            base,post,mu,sp,p=decode(y,delta,theta,state,half,eta,fit)
            checks["archive_replay"]=max(checks["archive_replay"],abs(base[test]-expected[s,test]).max())
            def make_row(offset):
                return prepare(diff(delta+offset,0),theta,state,half,fit,p,y)
            unit=np.ones(y.shape+(1,))
            common=makepack([make_row(0)],unit)
            baseline=per_trial(*common,v,0.)
            checks["archive_packed_replay"]=max(checks["archive_packed_replay"],abs(baseline-base).max())
            nll,mom=fit_momentum(common,v,~test)
            init=per_trial(*common,v,mom)
            logs["archive"][s,test]=baseline[test]
            logs["momentum"][s,test]=init[test]
            best={m:(nll,0.,1.,mom) for m in ("motor","belief","sample")}
            held={m:init[test].copy() for m in best}
            selected_shifts={m:np.zeros_like(y[test]) for m in best}
            matched=init[test].copy()
            matched_shift=np.zeros_like(y[test])
            for scale in SCALES:
                weights,evidence,shift=next_cues(scale*sd,x,b,pad,mu,sp,post)
                component_rows=[make_row(shift[...,j]) for j in range(3)]
                if scale==1:
                    hi=np.where(weights>=.1,evidence,-np.inf).max(axis=-1)
                    lo=np.where(weights>=.1,evidence,np.inf).min(axis=-1)
                    flag[s,test]=(hi-lo>np.log(3))[test]
                    cut=34
                    a1,a2,a3=next_cues(sd,x[:,:cut],b[:,:cut],pad[:,:cut],mu[:,:cut],sp[:,:cut],post[:,:cut])
                    checks["intervention_prefix"]=max(checks["intervention_prefix"],abs(a2-evidence[:,:cut]).max(),abs(a3-shift[:,:cut]).max(),abs(a1-weights[:,:cut]).max())
                for alpha in ALPHAS[1:]:
                    prior,after=reweight(weights,evidence,alpha)
                    checks["maximum_weight_error"]=max(checks["maximum_weight_error"],abs(after.sum(axis=-1)-1).max())
                    stored=mean_offsets(after,shift); motor=mean_offsets(prior,shift)
                    # An action decoder can retrieve three already corrected plans directly.
                    retrieved=diff(np.sum(after*(delta[...,None]+shift),axis=-1),0)
                    checks["identical_readout"]=max(checks["identical_readout"],abs(diff(retrieved,delta+stored)).max())
                    checks["first_trial"]=max(checks["first_trial"],abs(stored[:,0]).max(),abs(motor[:,0]).max())
                    packs={"motor":makepack([make_row(motor)],unit),
                           "belief":makepack([make_row(stored)],unit),
                           "sample":makepack(component_rows,after)}
                    for arm in best:
                        candidate=fit_momentum(packs[arm],v,~test)
                        if candidate[0]>=best[arm][0]-1e-11:
                            continue
                        new_m=candidate[1]
                        best[arm]=(candidate[0],alpha,scale,new_m)
                        held[arm]=per_trial(*packs[arm],v,new_m)[test]
                        selected_shifts[arm]=(motor if arm=="motor" else stored)[test]
                        if arm=="belief":
                            matched=per_trial(*packs["motor"],v,new_m)[test]
                            matched_shift=motor[test]
            for arm in best:
                logs[arm][s,test]=held[arm]
            match[s,test]=held["belief"]-matched
            target_gap[s,test]=abs(diff(selected_shifts["belief"],matched_shift))
            target_gap_fitted[s,test]=abs(diff(selected_shifts["belief"],selected_shifts["motor"]))
            select.append(dict(subject=sub,fold=f,test_blocks=h["test_blocks"],reference_sd=sd,momentum_only=float(mom),
                               arms={arm:dict(training_nll=z[0],alpha=z[1],scale=z[2],momentum=z[3]) for arm,z in best.items()}))
    assert all(z<1e-8 for z in checks.values()),checks
    pairs=[("belief","motor"),("belief","archive"),("motor","archive"),("momentum","archive"),("belief","momentum"),
           ("motor","momentum"),("sample","belief"),("sample","motor"),("sample","archive")]
    results=dict(n=expected.size,loss={m:float(-z.mean()) for m,z in logs.items()},
                 comparisons={a+"_over_"+b:paired((logs[a]-logs[b]).mean(axis=(1,2))) for a,b in pairs},
                 matched_score=paired(match.mean(axis=(1,2))),checks=checks,folds=select)
    gain=logs["belief"]-logs["motor"]
    present=np.ones_like(flag);present[:,:,0]=False
    results["subsets"]={}
    for key,mask in [("diagnostic",flag),("ambiguous",present&~flag),("all",np.ones_like(flag))]:
        n=mask.sum(axis=(1,2));good=n>0
        pa=(gain*mask).sum(axis=(1,2))[good]/n[good]
        results["subsets"][key]=dict(n=int(n.sum()),paired=paired(pa),
                trial_weighted=float(gain[mask].mean()),mean_matched_center_gap_deg=float(target_gap[mask].mean()),
                mean_selected_center_gap_deg=float(target_gap_fitted[mask].mean()),fraction_selected_gap_gt3=float((target_gap_fitted[mask]>3).mean()))
    for k in ("motor","belief","sample"):
        xs=[r["arms"][k]["alpha"] for r in select]
        results.setdefault("selection",{})[k]=dict(nonzero=int(sum(a>0 for a in xs)),median_alpha=float(np.median(xs)),
                noise_scale_counts={str(scale):sum(r["arms"][k]["scale"]==scale for r in select) for scale in SCALES})
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**logs,matched_belief_over_motor=match,
                        matched_center_gap=target_gap,selected_center_gap=target_gap_fitted,diagnostic_cue=flag)
    print(json.dumps({k:v for k,v in results.items() if k!="folds"},indent=1))
if __name__=="__main__":
    main()
