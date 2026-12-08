"""Compare state-specific observation histories and equally flexible motor memories."""
import os
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
for k in ("TMPDIR","TMP","TEMP","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","NUMBA_CACHE_DIR"):
    os.environ[k]=str(WORK)
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
sys.dont_write_bytecode=True
import json
from functools import cache
import numpy as np
from numba import njit
from scipy.special import i0e,expit
from scipy.stats import t as student
BAYES=HERE.parents[2]
sys.path.insert(0,str(BAYES))
from core import engine,rule
from models.tolerance_zone import evaluate as tol
engine.BUILD_DIR=WORK
engine.N_THREADS=1
VT=BAYES/"test_models/visible_target"
ANCHOR=VT/"persistent_gain/anchor"
LAM=(0.,.25,.5,.75,1.)
ARMS=("archive","common","dual","immediate","motor","durable","constant","delayed","rival","matched_discard")
D=engine.circ_diff
def vm(y,m,k):
    return k*(np.cos(np.deg2rad(y-m))-1)-np.log(360*i0e(k))

@njit
def forward(a,b,pi,rho):
    n,T=a.shape
    out=np.empty((n,T))
    pred=np.empty((n,T))
    for block in range(n):
        q=pi
        for j in range(T):
            pred[block,j]=q
            if q<=0:
                value=a[block,j]
                post=0.
            elif q>=1:
                value=b[block,j]
                post=1.
            else:
                l0=np.log1p(-q)+a[block,j]
                l1=np.log(q)+b[block,j]
                value=np.logaddexp(l0,l1)
                post=np.exp(l1-value)
            out[block,j]=value
            q=(1-rho)*pi+rho*post
    return out,pred

@njit
def shifts(obs,activity,sd,strength):
    """Causal durable and one-update mean perturbations about unmodified Kalman."""
    lasting=np.zeros_like(obs)
    current=np.zeros_like(obs)
    vobs=sd*sd
    for b in range(len(obs)):
        first=obs[b,0];mean=first;changed=first;v=vobs
        w0=1-strength*(1-activity[b,0])
        vc=vobs/w0 if w0>0 else np.inf
        for j in range(1,obs.shape[1]):
            beam=obs[b,j]
            w=1-strength*(1-activity[b,j])
            p=v+225.;pc=vc+225.
            g=p/(p+vobs)
            gc=0. if w<=0 else (1. if np.isinf(pc) else pc/(pc+vobs/w))
            now=0. if w<=0 else p/(p+vobs/w)
            err=(beam-mean+180)%360-180
            original=mean+g*err
            changed+=gc*((beam-changed+180)%360-180)
            current[b,j]=(mean+now*err-original+180)%360-180
            lasting[b,j]=(changed-original+180)%360-180
            if w>0:
                vc=vobs/w*gc
            else:
                vc=pc
            v=vobs*g
            mean=original
    return lasting,current

@njit
def motor_centers(base,pad,inact,strength):
    result=base.copy()
    for b in range(len(pad)):
        last=pad[b,0]+base[b,0]
        for j in range(1,pad.shape[1]):
            planned=pad[b,j]+base[b,j]
            last=planned+strength*inact[b,j]*((last-planned+180)%360-180)
            result[b,j]=((last-pad[b,j]+180)%360)-180
    return result

class Decoder:
    def __init__(self,y,gate,state,half,pad,x,hmm):
        self.y=y
        self.pad=pad
        self.state=state
        self.half=half
        self.x=x
        self.pi=hmm["pi"]
        self.rho=hmm["rho"]
        self.gain=hmm["gain"]
        d=hmm["delta"]
        eta=np.einsum("bti,i->bt",gate,x[:5])
        p0=expit(np.clip(eta-self.pi*d,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        p1=expit(np.clip(eta+(1-self.pi)*d,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        stay=vm(y,0,3283.)
        self.stays=[np.log1p(-p)+stay for p in (p0,p1)]
        self.moves=[np.log(p) for p in (p0,p1)]
        self.wide=expit(x[11])
        self.ke=3283/(1+np.exp(2*x[14]))
    def a(self,target,motor=None):
        x=self.x
        inside=np.clip(target,-self.half,self.half)
        planned=(x[5]+x[7]*self.state)*inside+x[6]*(target-inside)
        analog=np.sign(planned)*np.hypot(planned,np.exp(x[8]))
        var=np.exp(2*(x[9]+x[12]*np.log1p(abs(analog)/15)))
        mu=analog if motor is None else motor_centers(analog,self.pad,*motor)
        k1=3283/(1+var);k2=3283/(1+var*np.exp(2*x[10]))
        moving=np.logaddexp(np.log1p(-self.wide)+vm(self.y,mu,k1),np.log(self.wide)+vm(self.y,mu,k2))
        return np.logaddexp(self.stays[0],self.moves[0]+moving)
    def b(self,target,motor=None):
        center=self.gain*target
        if motor is not None:
            center=motor_centers(center,self.pad,*motor)
        return np.logaddexp(self.stays[1],self.moves[1]+vm(self.y,center,self.ke))
    def decode(self,a,b):
        return forward(a,b,self.pi,self.rho)

def summary(d):
    n=len(d)
    if n<=1: return {"n":n}
    d=np.array(d)
    mean=float(d.mean())
    se=d.std(ddof=1)/np.sqrt(n)
    w=student.ppf(.975,n-1)*se
    return dict(mean=mean,ci95=[mean-w,mean+w],p=float(2*student.sf(abs(mean/se),n-1)) if se else 1.,
                positive=int((d>1e-10).sum()),tied=int((abs(d)<=1e-10).sum()),n=n)

def masks(q):
    return_m=np.zeros_like(q,dtype=bool)
    cueoff=np.zeros_like(return_m)
    for act in (q,1-q):
        for j in range(1,q.shape[1]):
            quiet=act[:,max(0,j-3):j].min(axis=1)<=.3
            return_m[:,j]|=(act[:,j]>=.7)&quiet
            recent=act[:,max(0,j-5):j].min(axis=1)<=.6
            cueoff[:,j]|=(act[:,j]>=.9)&(act[:,j-1]>=.9)&recent
    return return_m,cueoff

def main(fine=False):
    grid_lambda=(0.,.025,.05,.1,.15,.25,.5,.75,1.) if fine else LAM
    prefix="fine_" if fine else ""
    data=engine.load_data()
    trials=rule.Trials(data)
    gate=tol.gate(trials)[0]
    state=trials.recent_fraction(tol.MEMORY)-rule.NEUTRAL_FRACTION
    orig=json.loads((VT/"followup_results.json").read_text())["subjects"]
    hmm=json.loads((ANCHOR/"fits.json").read_text())
    ref=np.load(ANCHOR/"heldout.npz")
    assert data.ids==list(ref["subjects"])
    arrays={k:np.empty((30,15,99)) for k in (*ARMS,"q","ret","cueoff","gap","magnitude","mode_gap","ordinary_sd","correction_sd")}
    fits=[]
    max_replay=0.
    for s,sid in enumerate(data.ids):
        obs=data.obs[s,:,:-1]; pad=data.paddle[s,:,:-1]
        @cache
        def exact(sd):
            return D(np.stack([engine.ideal_locations(o,h,engine.constant_noise(sd))[:-1] for o,h in zip(data.obs[s],data.hit[s])]),pad)
        folds=[]
        for f,base in enumerate(orig[s]["folds"]):
            held=np.arange(15)%5==f
            assert sid==orig[s]["subject"]==hmm[5*s+f]["subject"]
            assert base["test_blocks"]==hmm[5*s+f]["test_blocks"]==np.flatnonzero(held).tolist()
            pars=hmm[5*s+f]["models"]["paddle"]
            dec=Decoder(trials.move[s],gate[s],state[s],trials.half[s],pad,np.array(base["theta"]),pars)
            sd0=base["noise_sd"]
            grid=list(dict.fromkeys([sd0,3.,8.,17.,30.,45.]))
            ae={sd:dec.a(exact(sd)) for sd in grid}
            be={sd:dec.b(exact(sd)) for sd in grid}
            log,q=dec.decode(ae[sd0],be[sd0])
            max_replay=max(max_replay,float(abs(log[held]-ref["paddle_persistent"][s,held]).max()))
            assert max_replay<1e-8
            arrays["archive"][s,held]=log[held]
            best_common=(-np.inf,None)
            for sd in grid:
                ll,_=dec.decode(ae[sd],be[sd]);ll=float(ll[~held].sum())
                if ll>best_common[0]+1e-9: best_common=(ll,sd)
            common=best_common[1]
            common_ll,cq=dec.decode(ae[common],be[common])
            arrays["common"][s,held]=common_ll[held]
            best=(best_common[0],common,common)
            for a_sd in grid:
                for b_sd in grid:
                    if a_sd==b_sd:continue
                    l,_=dec.decode(ae[a_sd],be[b_sd])
                    train=float(l[~held].sum())
                    if train>best[0]+1e-9:best=(train,a_sd,b_sd)
            train0,sa,sb=best
            at=exact(sa);bt=exact(sb)
            dual,q=dec.decode(ae[sa],be[sb])
            arrays["dual"][s,held]=dual[held]
            ret,off=masks(q)
            for k,val in (("q",q),("ret",ret),("cueoff",off),("mode_gap",abs(D(at,bt)))):
                arrays[k][s,held]=val[held]
            arrays["ordinary_sd"][s,held]=sa;arrays["correction_sd"][s,held]=sb
            # Each family includes the exactly identical zero-strength candidate.
            kinds=("immediate","motor","durable","constant","delayed")
            choices={k:(train0,0.,dual) for k in kinds}
            delayed=np.full_like(q,dec.pi);delayed[:,7:]=q[:,:-7]
            frozen=np.full_like(q,dec.pi)
            immediate={0.:dual};gaps={0.:np.zeros_like(q)}
            magnitudes={0.:np.zeros_like(q)}
            for strength in grid_lambda[1:]:
                for key,ctrl in (("durable",q),("constant",frozen),("delayed",delayed)):
                    da,ia=shifts(obs,1-ctrl,sa,strength)
                    db,ib=shifts(obs,ctrl,sb,strength)
                    forecasts={key:dec.decode(dec.a(D(at+da,0)),dec.b(D(bt+db,0)))[0]}
                    if key=="durable":
                        forecasts["immediate"]=dec.decode(dec.a(D(at+ia,0)),dec.b(D(bt+ib,0)))[0]
                        forecasts["motor"]=dec.decode(dec.a(at,(q,strength)),dec.b(bt,(1-q,strength)))[0]
                        immediate[strength]=forecasts["immediate"]
                        gaps[strength]=(1-q)*abs(D(da,ia))+q*abs(D(db,ib))
                        magnitudes[strength]=(1-q)*abs(da)+q*abs(db)
                    for name,log in forecasts.items():
                        train=float(log[~held].sum())
                        if train>choices[name][0]+1e-9: choices[name]=(train,strength,log)
            rival=max(("immediate","motor"),key=lambda k:choices[k][0])
            choices["rival"]=choices[rival]
            ld=choices["durable"][1]
            arrays["matched_discard"][s,held]=immediate[ld][held]
            arrays["gap"][s,held]=gaps[ld][held]
            arrays["magnitude"][s,held]=magnitudes[ld][held]
            for k,(loss,l,ll) in choices.items():
                arrays[k][s,held]=ll[held]
            folds.append(dict(test_blocks=np.flatnonzero(held).tolist(),archived_sd=sd0,common=common,ordinary_sd=sa,
                              correction_sd=sb,pi=dec.pi,rho=dec.rho,selected_rival=rival,train_ll_archived=float(dec.decode(ae[sd0],be[sd0])[0][~held].sum()),
                              train_ll_common=best_common[0],train_ll_dual=train0,
                              choices={k:dict(strength=v[1],train_ll=v[0]) for k,v in choices.items()}))
        fits.append(dict(subject=sid,folds=folds))
        print(f"completed {s+1}/30",flush=True)
    assert all(np.isfinite(a).all() for a in arrays.values())
    def paired(a,b):return summary((arrays[a]-arrays[b]).mean(axis=(1,2)))
    pairs=[("common","archive"),("dual","common"),("dual","archive"),("durable","rival"),("durable","dual"),
           ("immediate","dual"),("motor","dual"),("durable","immediate"),("durable","motor"),
           ("durable","matched_discard"),("constant","dual"),("delayed","dual"),("durable","constant"),("durable","delayed")]
    diagnostic={}
    for key in ("ret","cueoff"):
        m=arrays[key].astype(bool)
        n=m.sum(axis=(1,2))
        def subset(v):
            return (v*m).sum(axis=(1,2))[n>0]/n[n>0]
        ds={}
        for a,b in [("durable","rival"),("durable","matched_discard")]:
            ds[a+"_over_"+b]=summary(subset(arrays[a]-arrays[b]))
        diagnostic[key]=dict(responses=int(n.sum()),people=int((n>0).sum()),gap=float(subset(arrays["gap"]).mean()) if n.any() else None,
                             occupancy=float(subset(np.maximum(arrays["q"],1-arrays["q"])).mean()) if n.any() else None,contrasts=ds)
    mean_d={"gap":float(arrays["gap"].mean()),"mean_shift":float(arrays["magnitude"].mean()),
            "mode_gap_deg":float(arrays["mode_gap"].mean()),"mode_gap_over_5":int((arrays["mode_gap"]>5).sum()),
            "q_median":float(np.median(arrays["q"]))}
    out=dict(folds=fits,replay=max_replay,diagnostics=diagnostic,overall_magnitudes=mean_d,
             mean_losses={k:float(-arrays[k].mean()) for k in ARMS},
             contrasts={a+"_over_"+b:paired(a,b) for a,b in pairs})
    (HERE/(prefix+"results.json")).write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/(prefix+"heldout.npz"),subjects=data.ids,**arrays)
    print(json.dumps({k:v for k,v in out.items() if k!="folds"},indent=1))
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--fine"])
    main(bool(sys.argv[1:]))
