"""Does higher inferred movement propensity increase the precision of the next beam?"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import argparse
import json
import sys
import importlib.util
from functools import lru_cache
HERE=Path(__file__).resolve().parent
BAYES=HERE.parents[2]
WORK=HERE/".build"
WORK.mkdir(exist_ok=True)
for key in ("CLANG_MODULE_CACHE_PATH","TMPDIR","NUMBA_CACHE_DIR"):
    os.environ[key]=str(WORK)
import numpy as np
from numba import njit
from scipy.special import expit, i0e
from scipy.stats import t, ttest_1samp, vonmises
sys.path.insert(0,str(BAYES))
from core import engine,rule
engine.BUILD_DIR=WORK
spec=importlib.util.spec_from_file_location("tolerance_mode_encoding",BAYES/"models/tolerance_zone/evaluate.py")
tol=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tol)
VISIBLE=BAYES/"test_models/visible_target"
ANCHOR=VISIBLE/"persistent_gain/anchor"
EXPONENTS=(0., .5, 1., 2., 4., -.5, -1., -2., -4.)
ARMS=("ordinary","durable","transient","reversed","signed","transient_signed","transient_reversed")
DIFF=engine.circ_diff


@njit
def targets(obs,z,sd,a):
    """Differences from the ordinary filter, indexing the current beam at t."""
    dur=np.zeros(obs.shape)
    transient=np.zeros(obs.shape)
    for b in range(obs.shape[0]):
        last=obs[b,0]
        mod=last
        v=sd**2
        va=v*2**(-a*z[b,0])
        for j in range(1,obs.shape[1]):
            r=sd**2*2**(-a*z[b,j])
            vp=v+225
            vap=va+225
            kg=vp/(vp+sd**2)
            km=vap/(vap+r)
            ki=vp/(vp+r)
            innovation=(obs[b,j]-last+180)%360-180
            im=(obs[b,j]-mod+180)%360-180
            tmp=last+ki*innovation
            last+=kg*innovation
            mod+=km*im
            v=(1-kg)*vp
            va=(1-km)*vap
            dur[b,j]=(mod-last+180)%360-180
            transient[b,j]=(tmp-last+180)%360-180
    return dur,transient


def vm(y,center,kappa):
    return kappa*(np.cos(np.deg2rad(y-center))-1)-np.log(360*i0e(kappa))


class Decoder:
    def __init__(self,y,gates,state,half,theta,hmm):
        self.y=y
        self.state=state
        self.half=half
        self.x=theta
        self.gain=hmm["gain"]
        self.pi=hmm["pi"]
        self.rho=hmm["rho"]
        self.delta=hmm["delta"]
        eta=gates@theta[:5]
        self.p0=expit(np.clip(eta-self.pi*self.delta,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        self.p1=expit(np.clip(eta+(1-self.pi)*self.delta,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        self.stay=vm(y,0.,3283)
        self.wide=expit(theta[11])

    def components(self,target):
        x=self.x
        inside=np.clip(target,-self.half,self.half)
        intended=(x[5]+x[7]*self.state)*inside+x[6]*(target-inside)
        analog=np.sign(intended)*np.hypot(intended,np.exp(x[8]))
        var=np.exp(2*(x[9]+x[12]*np.log1p(abs(analog)/15)))
        k1,k2,ke=3283/(1+var),3283/(1+var*np.exp(2*x[10])),3283/(1+np.exp(2*x[14]))
        return analog,self.gain*target,k1,k2,ke

    def emission(self,target,independent=False):
        analog,extra,k1,k2,ke=self.components(target)
        def f(mu,k):
            if independent:
                return vonmises.logpdf(np.deg2rad(self.y-mu),k)+np.log(np.pi/180)
            return vm(self.y,mu,k)
        ordinary=np.logaddexp(np.log1p(-self.wide)+f(analog,k1),np.log(self.wide)+f(analog,k2))
        a=np.logaddexp(np.log1p(-self.p0)+self.stay,np.log(self.p0)+ordinary)
        b=np.logaddexp(np.log1p(-self.p1)+self.stay,np.log(self.p1)+f(extra,ke))
        return a,b

    def mode_history(self,target):
        a,b=self.emission(target)
        priors=np.zeros_like(a)
        priors[:,0]=self.pi
        for j in range(a.shape[1]-1):
            q=priors[:,j]
            with np.errstate(divide="ignore"):
                post=np.exp(np.log(q)+b[:,j]-np.logaddexp(np.log1p(-q)+a[:,j],np.log(q)+b[:,j]))
            priors[:,j+1]=self.rho*post+(1-self.rho)*self.pi
        return priors


def combine(em,q):
    a,b=em
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log1p(-q)+a,np.log(q)+b)


def check():
    o=np.array([[0.,0.,20.,40.,40.,20.],[359.,1.,22.,42.,42.,22.]])
    z=np.zeros_like(o)
    z[:,2]=.5
    d,trans=targets(o,z,17.,2.)
    assert np.all(d[:,2]>0) and np.allclose(d[:,2],trans[:,2])
    assert np.all(abs(d[:,3])>0.1) and np.all(trans[:,3:]==0.)
    flipped=targets((-o)%360,z,17.,2.)[0]
    np.testing.assert_allclose(d,-flipped,atol=1e-10)
    assert np.array_equal(targets(o[:,:4],z[:,:4],17.,2.)[0],d[:,:4])
    for i in range(2):
        assert np.array_equal(targets(o[i:i+1],z[i:i+1],17.,2.)[0][0],d[i])
    for a in (-4,0,4):
        assert np.all(targets(o,0*z,17.,a)[0]==0.)
    return dict(durable_shift=d[0].tolist(),transient_shift=trans[0].tolist())


def paired(v):
    v=np.asarray(v)
    n=len(v)
    mean=v.mean()
    se=v.std(ddof=1)/np.sqrt(n) if n>1 else 0.
    width=t.ppf(.975,n-1)*se if n>1 else 0.
    return dict(mean=mean,ci95=[mean-width,mean+width],p=float(ttest_1samp(v,0).pvalue) if se>0 else 1.,positive=int((v>1e-10).sum()),tied=int((abs(v)<=1e-10).sum()),n=n)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--subjects",type=int,default=30)
    n=parser.parse_args().subjects
    synthetic=check()
    data=engine.load_data(n)
    trials=rule.Trials(data)
    gate=tol.gate(trials)[0]
    states=trials.recent_fraction(tol.MEMORY)-rule.NEUTRAL_FRACTION
    orig=json.loads((VISIBLE/"followup_results.json").read_text())["subjects"]
    hs=json.loads((ANCHOR/"fits.json").read_text())
    with np.load(ANCHOR/"heldout.npz") as ar:
        assert list(ar["subjects"])[:n]==data.ids
        archive=ar["paddle_persistent"][:n]
        beam=ar["beam_persistent"][:n]
    shape=archive.shape
    arrays={k:np.zeros(shape) for k in (*ARMS,*["r17_"+k for k in ARMS],"z","matched_transient","target_durable","target_matched_transient","r17_target_durable","r17_target_matched_transient","r17_matched_transient","previous_residual","previous_moved","q")}
    people=[]
    max_replay=0.
    max_oracle=0.
    for s, name in enumerate(data.ids):
        o=data.obs[s,:,:-1]
        p=data.paddle[s,:,:-1]
        @lru_cache(None)
        def basic(sd):
            ideal=np.array([engine.ideal_locations(ob,h,engine.constant_noise(sd)) for ob,h in zip(data.obs[s],data.hit[s])])
            return DIFF(ideal[:,:-1],p)
        folds=[]
        for f,rc in enumerate(orig[s]["folds"]):
            held=np.arange(15)%5==f
            assert hs[s*5+f]["test_blocks"]==np.flatnonzero(held).tolist() and hs[s*5+f]["subject"]==name
            hmm=hs[s*5+f]["models"]["paddle"]
            decoder=Decoder(trials.move[s],gate[s],states[s],trials.half[s],np.array(rc["theta"]),hmm)
            base=basic(rc["noise_sd"])
            q=decoder.mode_history(base)
            z=np.sign(hmm["delta"])*(q-hmm["pi"])
            assert np.all(z[:,0]==0)
            replay=combine(decoder.emission(base),q)
            max_replay=max(max_replay,float(abs(replay[held]-archive[s,held]).max()))
            assert max_replay<1e-8,max_replay
            # Check eligibility strictly precedes the scored response.
            original_y=decoder.y
            decoder.y=original_y.copy()
            decoder.y[:,19:]+=51
            saved_stay=decoder.stay
            decoder.stay=vm(decoder.y,0.,3283)
            np.testing.assert_allclose(decoder.mode_history(base)[:,:20],q[:,:20],atol=1e-12)
            decoder.stay=saved_stay
            decoder.y=original_y
            analog,extra,*_=decoder.components(base)
            # A posterior over modes conditional only on moving, prior to seeing the landing.
            mix=q*decoder.p1/((1-q)*decoder.p0+q*decoder.p1)
            predicted=analog+mix*DIFF(extra,analog)
            last_resid=np.zeros_like(q)
            last_resid[:,1:]=DIFF(trials.move[s,:,:-1],predicted[:,:-1])
            arrays["previous_residual"][s,held]=last_resid[held]
            arrays["previous_moved"][s,held]=trials.moved_last[s,held]
            arrays["q"][s,held]=q[held]
            arrays["z"][s,held]=z[held]
            best={}
            for sd in dict.fromkeys((rc["noise_sd"],8.,17.,30.)):
                for a in EXPONENTS:
                    dur,tran=targets(o,z,sd,a)
                    shifted={}
                    for mode,change in (("durable",dur),("transient",tran)):
                        tg=DIFF(basic(sd)+change,0.)
                        logs=combine(decoder.emission(tg),q)
                        shifted[mode]=(tg,logs)
                    candidates={"signed":"durable","transient_signed":"transient"}
                    if a==0:
                        candidates["ordinary"]="durable"
                    if a>=0:
                        candidates.update(durable="durable",transient="transient")
                    if a<=0:
                        candidates.update(reversed="durable",transient_reversed="transient")
                    for name_, key in candidates.items():
                        tg,logs=shifted[key]
                        ll=logs[~held].mean()
                        names=[name_]+(["r17_"+name_] if sd==17. else [])
                        for arm in names:
                            if arm not in best or ll>best[arm]["train"]+1e-12:
                                best[arm]=dict(train=ll,sd=sd,a=a,heldout_nll=-logs[held].mean())
                                arrays[arm][s,held]=logs[held]
                                if arm in ("durable","r17_durable"):
                                    prefix="r17_" if arm.startswith("r17_") else ""
                                    arrays[prefix+"matched_transient"][s,held]=shifted["transient"][1][held]
                                    arrays[prefix+"target_durable"][s,held]=tg[held]
                                    arrays[prefix+"target_matched_transient"][s,held]=shifted["transient"][0][held]
            b=best["durable"]
            dg=targets(o,z,b["sd"],b["a"])[0]
            oracle=combine(decoder.emission(DIFF(basic(b["sd"])+dg,0.),True),q)
            max_oracle=max(max_oracle,float(np.amax(abs(oracle[held]-arrays["durable"][s,held]))))
            folds.append(dict(fold=f,test_blocks=np.flatnonzero(held).tolist(),archive_sd=rc["noise_sd"],models=best))
        people.append(dict(subject=name,folds=folds))
        print(f"Finished {s+1}/{n}",flush=True)
    assert max_oracle<1e-8
    if n<30:
        print("replay",max_replay,"oracle",max_oracle)
        return
    arrays.update(archive=archive,archive_beam=beam)
    out_keys=(*ARMS,*["r17_"+k for k in ARMS],"matched_transient","archive","archive_beam")
    result=dict(loss={k:-arrays[k].mean() for k in out_keys},comparisons={},subsets={},fits={},checks=dict(max_replay=max_replay,max_independent=max_oracle,synthetic=synthetic))
    def difference(a,b):return paired((arrays[a]-arrays[b]).mean(axis=(1,2)))
    for a,b in (("durable","transient"),("durable","archive"),("durable","archive_beam"),("durable","ordinary"),("transient","ordinary"),("signed","transient_signed"),("signed","durable"),("durable","reversed"),("reversed","transient_reversed"),("durable","matched_transient"),("r17_durable","r17_transient"),("r17_durable","r17_ordinary")):
        result["comparisons"][a+"_over_"+b]=difference(a,b)
    z=arrays["z"]
    afterpulse=np.zeros_like(z,dtype=bool)
    afterpulse[:,:,1:]=(abs(z[:,:,:-1])>=.10)&(abs(z[:,:,1:])<=.05)
    resid=arrays["previous_residual"]
    moved=arrays["previous_moved"]>0
    separation=abs(DIFF(arrays["target_durable"],arrays["target_matched_transient"]))
    sep17=abs(DIFF(arrays["r17_target_durable"],arrays["r17_target_matched_transient"]))
    for k,mask in (("pulse_then_neutral",afterpulse),("prior_positive_residual",moved&(resid>0)),("prior_negative_residual",moved&(resid<0)),("all",np.ones_like(afterpulse))):
        counts=mask.sum(axis=(1,2))
        def sub(v):
            good=counts>0
            return paired((v*mask).sum(axis=(1,2))[good]/counts[good])
        result["subsets"][k]=dict(n=int(mask.sum()),gain=sub(arrays["durable"]-arrays["transient"]),frozen_gain=sub(arrays["durable"]-arrays["matched_transient"]),mean_target_separation_deg=separation[mask].mean(),target_ties=int((separation[mask]<1e-9).sum()),target_gt1=int((separation[mask]>1).sum()), fixed17_mean_separation_deg=sep17[mask].mean(), fixed17_target_gt1=int((sep17[mask]>1).sum()), fixed17_frozen_gain=sub(arrays["r17_durable"]-arrays["r17_matched_transient"]))
    for arm in ("durable","transient","signed","reversed","r17_durable","r17_transient","r17_signed"):
        values=[f["models"][arm] for per in people for f in per["folds"]]
        result["fits"][arm]=dict(positive=sum(v["a"]>0 for v in values),negative=sum(v["a"]<0 for v in values),zero=sum(v["a"]==0 for v in values),median_sd=np.median([v["sd"]for v in values]))
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**arrays)
    (HERE/"results.json").write_text(json.dumps(dict(summary=result,subjects=people),indent=1,allow_nan=False)+"\n")
    print(json.dumps(result,indent=1))

if __name__=="__main__":
    main()
