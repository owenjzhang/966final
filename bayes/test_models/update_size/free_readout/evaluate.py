"""Continuous population profile with ordinary retained memory and weighted immediate readout."""
from pathlib import Path
from functools import lru_cache
import os,sys,subprocess,ctypes,json
HERE=Path(__file__).resolve().parent
WORK=HERE/".work";WORK.mkdir(exist_ok=True)
for name in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erf,i0e
from scipy.stats import t,ttest_1samp
DURABLE=HERE.parent/"pooled_ab"
BAYES=HERE.parents[2]
AS=np.ascontiguousarray

@lru_cache(None)
def native():
    src=HERE/"snapshot.cpp";library=WORK/"snapshot.dylib"
    sources=[src,HERE.parent/"common.cpp",BAYES/"core/learner.hpp"]
    if not library.exists() or library.stat().st_mtime<max(p.stat().st_mtime for p in sources):
        subprocess.run([*c.engine.COMPILE,"-fno-access-control","-I",str(BAYES/"core"),str(src),"-o",str(library)],check=True,
                       env=dict(os.environ,TMPDIR=str(WORK),CLANG_MODULE_CACHE_PATH=str(WORK/"clang")))
    lib=ctypes.CDLL(str(library))
    floating=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS");ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    lib.capture.argtypes=[floating,ints,ctypes.c_int,ctypes.c_int,ctypes.c_double,floating]
    lib.aims.argtypes=[floating,floating,ctypes.c_int,ctypes.c_double,ctypes.c_double,floating]
    return lib


class Profile:
    def __init__(self,fold,person=None):
        data,archive=c.inputs()
        groups={};self.cache={};self.unitscore=None
        for s in (range(len(data.ids)) if person is None else [person]):
            for f in (range(5) if fold is None else [fold]):
                train,test=c.fold_masks(f)
                blocks=test if fold is None else train
                old=archive[s]["folds"][f];o=data.obs[s,blocks];p=data.paddle[s,blocks]
                tag=c.features(o,p,data.width[s,blocks])["sign"]
                selected=tag!=0; n=int(selected.sum())
                if not n:continue
                sd=old["noise_sd"];dest=p[:,1:][selected];a=p[:,:-1][selected]
                beam=AS(o[:,:-1][selected]%360)
                snap=np.empty((n,721))
                assert native().capture(AS(o[:,:-1]%360),AS(tag,np.int32),len(o),o.shape[-1]-1,sd,snap)==n
                pp=old["params"];sigma=pp["sigma_resp"]
                pos=(1-pp["p_stay_lapse"])*erf(abs(c.circ(beam,a))/(sigma*np.sqrt(2)))/erf(180/(sigma*np.sqrt(2)))
                ls=np.log1p(-pos)+3283*(np.cos(np.deg2rad(c.circ(dest,a)))-1)-np.log(360*i0e(3283))
                kappa=c.move_kappa(pp["move_sd_deg"])
                with np.errstate(divide="ignore"):
                    lm=np.log(pos)-np.log(360*i0e(kappa))
                groups.setdefault(sd,[]).append((snap,beam,dest,ls,lm,np.full(n,kappa),tag[selected]))
        self.rows={s:[AS(np.concatenate(cols)) for cols in zip(*entries)] for s,entries in groups.items()}

    def evaluate(self,log2):
        x=float(log2)
        if x in self.cache:return self.cache[x]
        out=np.zeros(2)
        for sd,(snap,beam,dest,ls,lm,k,tag) in self.rows.items():
            target=np.empty_like(beam)
            assert not native().aims(snap,beam,len(beam),sd,2**x,target)
            ll=np.logaddexp(ls,lm+k*(np.cos(np.deg2rad(c.circ(dest,target)))-1))
            out+=[ll[tag==1].sum(),ll[tag==-1].sum()]
        self.cache[x]=out
        return out

    def fit(self):
        coarse=np.linspace(-4,4,33)
        results={}
        for name,weight in [("A",np.array([1,0])),("B",np.array([0,1])),("C",np.array([1,1]))]:
            def ll(x):return float(self.evaluate(x)@weight)
            values=np.array([ll(x) for x in coarse]);best=int(values.argmax())
            if best==0 or best==len(coarse)-1:raise RuntimeError("Widen boundary check")
            # Dense local scans and derivative-free refinement on the piecewise-constant aim grid.
            fine=np.linspace(coarse[best-1],coarse[best+1],51)
            fs=np.array([ll(x) for x in fine]);checks=[(float(fs.max()),float(fine[fs.argmax()])),(ll(0.),0.)]
            for i in np.argsort(fs)[-3:]:
                left,right=fine[max(0,i-1)],fine[min(len(fine)-1,i+1)]
                opt=minimize_scalar(lambda x:-ll(x),bounds=(left,right),method="bounded",options={"xatol":4e-6})
                checks.append((-opt.fun,opt.x))
            value,z=max(checks)
            results[name]=float(2**z)
        return results


def paired(d,mask=None):
    if mask is None:mask=np.ones_like(d,bool)
    count=mask.sum(axis=(1,2));good=count>0
    x=(d*mask).sum(axis=(1,2))[good]/count[good]
    m=x.mean();se=x.std(ddof=1)/len(x)**.5 if len(x)>1 else 0;h=t.ppf(.975,len(x)-1)*se
    return dict(mean=m,ci95=[m-h,m+h],p=float(ttest_1samp(x,0).pvalue) if se>0 else 1.,wins=int((x>1e-10).sum()),
                ties=int((abs(x)<=1e-10).sum()),losses=int((x< -1e-10).sum()),participants=len(x),n=int(mask.sum()),trial_weighted=d[mask].mean())


def main():
    data,archive=c.inputs()
    durable=json.loads((DURABLE/"cv.json").read_text())["folds"]
    with np.load(DURABLE/"heldout.npz") as a:
        assert list(a["subjects"])==data.ids
        old={k:a[k] for k in ("ab","shared","unity")}
    desc=Profile(None).fit()
    fits=[]
    val={m:np.empty_like(old["ab"]) for m in ("ab","shared","unity","durable_params_immediate","durable_replayed")}
    gap=np.zeros_like(old["ab"])
    tag=c.features(data.obs,data.paddle,data.width)["sign"]
    snapshots=0.
    for f in range(5):
        pars=Profile(f).fit();fits.append(pars);_,test=c.fold_masks(f)
        for s in range(30):
            ref=archive[s]["folds"][f]
            assert list(np.flatnonzero(test))==ref["test_blocks"]
            o=data.obs[s,test];p=data.paddle[s,test];g=tag[s,test];sd=ref["noise_sd"]
            score=c.paper_scorer(o,p,ref["params"])
            durable_aim=None
            for arm,coef in [("ab",pars),("shared",dict(A=pars["C"],B=pars["C"])),("unity",dict(A=1.,B=1.)),
                             ("durable_replayed",durable[f]),("durable_params_immediate",durable[f])]:
                beta=np.where(g>0,coef["A"],np.where(g<0,coef["B"],1.))
                aim=c.trajectory(o,sd,beta,retained=None if arm=="durable_replayed" else 1.)
                val[arm][s,test]=score(aim)
                if arm=="durable_replayed":durable_aim=aim
                if arm=="durable_params_immediate":gap[s,test]=abs(c.circ(aim,durable_aim))
                if arm=="ab" and s in (1,15,26):
                    yes=g!=0;buf=np.empty((int(yes.sum()),721))
                    assert native().capture(AS(o[:,:-1]%360),AS(g,np.int32),len(o),99,sd,buf)==yes.sum()
                    for polarity,key in [(1,"A"),(-1,"B")]:
                        chosen=g[yes]==polarity
                        if not chosen.any(): continue
                        q=np.empty(chosen.sum())
                        assert not native().aims(AS(buf[chosen]),AS(o[:,:-1][yes][chosen]%360),len(q),sd,coef[key],q)
                        snapshots=max(snapshots,float(abs(c.circ(q,aim[g==polarity])).max()))
    checks=dict(snapshot_target_degrees=snapshots,unity_max_abs=float(abs(val["unity"]-old["unity"]).max()),
                durable_replay_max_abs=float(abs(val["durable_replayed"]-old["ab"]).max()),
                immediate_off_trigger=float(abs(val["ab"]-val["unity"])[tag==0].max()))
    assert max(checks.values())<1e-8,checks
    age=np.full(tag.shape,-1,int)
    for j in range(tag.shape[-1]):
        if j:age[:,:,j]=np.where(age[:,:,j-1]>=0,age[:,:,j-1]+1,-1)
        age[:,:,j]=np.where(tag[:,:,j]!=0,0,age[:,:,j])
    masks=dict(all=np.ones_like(tag,bool),current=age==0,first_later=age==1,later_2_to_5=(age>=2)&(age<=5),
               later_6_plus=age>=6,no_prior=age<0,all_no_current=age!=0,all_later=age>0)
    pairs={"immediate_ab_over_shared":val["ab"]-val["shared"],"immediate_ab_over_unity":val["ab"]-old["unity"],
           "immediate_shared_over_unity":val["shared"]-old["unity"],"durable_over_immediate":old["ab"]-val["ab"],
           "durable_over_same_exponents_immediate":old["ab"]-val["durable_params_immediate"],
           "durable_shared_over_immediate_shared":old["shared"]-val["shared"]}
    result=dict(descriptive=desc,folds=fits,loss={k:float(-a.mean()) for k,a in val.items()},
                durable_loss={k:float(-a.mean()) for k,a in old.items()},checks=checks,
                comparisons={k:paired(z) for k,z in pairs.items()},timing={name:dict(n=int(mask.sum()),
                    estimated_contrast=paired(pairs["durable_over_immediate"],mask),
                    identical_exponents=paired(pairs["durable_over_same_exponents_immediate"],mask),
                    mean_target_gap_deg=float(gap[mask].mean())) for name,mask in masks.items()})
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**val,age=age,matched_target_gap=gap)
    print(json.dumps({k:v for k,v in result.items() if k not in ("timing",)},indent=1))
if __name__=="__main__":main()
