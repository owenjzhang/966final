"""Exact circular observation warps compared to endpoint and history-conditioned motor warps."""
import os,sys,json,ctypes,subprocess
from pathlib import Path
from functools import cache
HERE=Path(__file__).resolve().parent
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
for k in ("TMPDIR","TMP","TEMP","CLANG_MODULE_CACHE_PATH","NUMBA_CACHE_DIR","XDG_CACHE_HOME"):os.environ[k]=str(WORK)
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):os.environ[k]="1"
sys.dont_write_bytecode=True
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import i0e,i1e,expit
from scipy.stats import t as student
BAYES=HERE.parents[2]
sys.path.insert(0,str(BAYES))
from core import engine,rule
from models.tolerance_zone import evaluate as tol
engine.BUILD_DIR=WORK;engine.N_THREADS=1
VT=BAYES/"test_models/visible_target"
ANCHOR=VT/"persistent_gain/anchor"
AMPS=(0.,.5,1.,2.,4.,8.)
NAMES=("archive","neutral","motor","immediate","durable","matched_discard","rotated_immediate","rotated_durable")
RAD=np.pi/180.
D=engine.circ_diff
def harmonic(x,phase=0.):return -np.sin(4*RAD*(x-phase))
def features_angle(x):return [harmonic(x),np.cos(4*RAD*x)]
@cache
def native():
    header=BAYES/"core/learner.hpp"; cpp=HERE/"probe.cpp";dll=WORK/"probe.dylib"
    if not dll.exists() or dll.stat().st_mtime<max(header.stat().st_mtime,cpp.stat().st_mtime):
        src=header.read_text()
        assert src.count("class Learner {")==1
        (WORK/"learner_probe.hpp").write_text(src.replace("class Learner {","class Learner {\n    friend class OrientationProbe;"))
        subprocess.run([*engine.COMPILE,"-I",str(WORK),"-I",str(BAYES/"core"),str(cpp),"-o",str(dll)],check=True)
    f=ctypes.CDLL(str(dll)).current_only;ar=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    f.argtypes=(ar,ar,ctypes.c_int,ctypes.c_double,ar);f.restype=None
    return f

@cache
def target(o_bytes,sd,a=0.,phase=0.,durable=True):
    obs=np.frombuffer(o_bytes,dtype=np.float64);altered=(obs+a*harmonic(obs,phase))%360
    if durable or a==0:
        return engine.ideal_locations(altered,np.zeros(len(obs),np.uint8),engine.constant_noise(sd))
    out=np.empty(len(obs));native()(obs,altered,len(obs),sd,out)
    return out

@njit
def filter_scores(rows,x,pi,rho):
    n,T,_=rows.shape
    logs=np.empty((n,T));prior=np.empty_like(logs)
    posts=np.empty(T);sc0=np.empty(T);sc1=np.empty(T)
    grad=np.zeros(8)
    for b in range(n):
        q=pi
        for j in range(T):
            f=rows[b,j]
            s0=f[10]*x[0]+f[11]*x[1];s1=f[12]*x[2]+f[13]*x[3]
            for l in range(4,8):
                s0+=f[10+l]*x[l];s1+=f[10+l]*x[l]
            d0=f[0]-s0*RAD;d1=f[1]-s1*RAD
            c0=np.cos(d0)-1.;c1=np.cos(d1)-1.
            n0=f[4]+f[7]*c0;w0=f[5]+f[8]*c0;m1=f[6]+f[9]*c1
            f0=np.logaddexp(f[2],np.logaddexp(n0,w0));f1=np.logaddexp(f[3],m1)
            prior[b,j]=q
            if q<=0.:logs[b,j]=f0;post=0.
            elif q>=1.:logs[b,j]=f1;post=1.
            else:
                v=np.logaddexp(np.log1p(-q)+f0,np.log(q)+f1);logs[b,j]=v;post=np.exp(np.log(q)+f1-v)
            posts[j]=post
            sc0[j]=(np.exp(n0-f0)*f[7]+np.exp(w0-f0)*f[8])*np.sin(d0)*RAD
            sc1[j]=np.exp(m1-f1)*f[9]*np.sin(d1)*RAD
            q=(1-rho)*pi+rho*post
        sm=posts[-1]
        for j in range(T-1,-1,-1):
            f=rows[b,j]
            u=(1-sm)*sc0[j];v=sm*sc1[j]
            grad[0]+=u*f[10];grad[1]+=u*f[11];grad[2]+=v*f[12];grad[3]+=v*f[13]
            for l in range(4,8):grad[l]+=(u+v)*f[10+l]
            if j>0:
                qpred=prior[b,j]
                if qpred<=0:sm=0.
                elif qpred>=1:sm=1.
                else:sm=posts[j-1]*((rho+(1-rho)*pi)*sm/qpred+(1-rho)*(1-pi)*(1-sm)/(1-qpred))
    return logs,prior,grad

class Decoder:
    def __init__(self,y,gates,state,half,pad,x,hmm):
        self.y=y;self.state=state;self.half=half;self.pad=pad;self.x=x;self.h=hmm
        self.pi=hmm["pi"];self.rho=hmm["rho"];self.gain=hmm["gain"]
        eta=np.einsum("...i,i->...",gates,x[:5]);d=hmm["delta"];pi=self.pi
        self.p0=expit(np.clip(eta-pi*d,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        self.p1=expit(np.clip(eta+(1-pi)*d,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        self.w=expit(x[11]);self.ke=3283/(1+np.exp(2*x[14]))
        self.stay=3283*(np.cos(RAD*y)-1)-np.log(360*i0e(3283.))
        self.prev=np.c_[pad[:,:1],pad[:,:-1]]
    def rows(self,absolute):
        tar=D(absolute,self.pad);x=self.x
        inside=np.clip(tar,-self.half,self.half);plan=(x[5]+x[7]*self.state)*inside+x[6]*(tar-inside)
        a=np.sign(plan)*np.hypot(plan,np.exp(x[8]));b=self.gain*tar
        var=np.exp(2*(x[9]+x[12]*np.log1p(abs(a)/15)))
        k0=3283/(1+var);kw=3283/(1+var*np.exp(2*x[10]));ke=np.full_like(k0,self.ke)
        norm=lambda k:np.log(360*i0e(k))
        fs=[*features_angle(self.pad+a),*features_angle(self.pad+b),*features_angle(self.pad),*features_angle(self.prev)]
        return np.stack([(self.y-a)*RAD,(self.y-b)*RAD,np.log1p(-self.p0)+self.stay,np.log1p(-self.p1)+self.stay,
                         np.log(self.p0*(1-self.w))-norm(k0),np.log(self.p0*self.w)-norm(kw),np.log(self.p1)-norm(ke),k0,kw,ke,*fs],axis=-1)
    def score(self,rows,x):
        return filter_scores(rows,x,self.pi,self.rho)
    def mean_sine(self,r,x,q):
        a=self.y-r[...,0]/RAD;b=self.y-r[...,1]/RAD
        g=np.einsum("...i,i->...",r[...,14:18],x[4:])
        a+=r[...,10]*x[0]+r[...,11]*x[1]+g;b+=r[...,12]*x[2]+r[...,13]*x[3]+g
        R=lambda k:i1e(k)/i0e(k)
        return ((1-q)*self.p0*((1-self.w)*R(r[...,7])+self.w*R(r[...,8]))*np.sin(RAD*a)
                +q*self.p1*R(r[...,9])*np.sin(RAD*b))
    def fit(self,rows,train,seed):
        data=rows[train]
        def obj(x):
            ll,_,g=self.score(data,x)
            return -ll.sum()+.5*np.sum(x*x)/25,-g+x/25
        fit=minimize(obj,seed,jac=True,method="L-BFGS-B",bounds=[(-12.,12.)]*8,options=dict(ftol=1e-13,gtol=5e-6,maxiter=120,maxls=35))
        return -float(fit.fun),fit.x

def paired(a):
    n=len(a)
    if n<2:return {"people":n}
    m=np.mean(a);se=np.std(a,ddof=1)/np.sqrt(n);h=student.ppf(.975,n-1)*se
    return dict(mean=float(m),ci95=[m-h,m+h],p=float(2*student.sf(abs(m/se),n-1)) if se else 1.,
                improved=int((a>1e-10).sum()),tied=int((abs(a)<=1e-10).sum()),people=n)

def main(fixed=False):
    prefix="fixed17_" if fixed else ""
    native();data=engine.load_data();tr=rule.Trials(data);gate=tol.gate(tr)[0];states=tr.recent_fraction(tol.MEMORY)-rule.NEUTRAL_FRACTION
    orig=json.loads((VT/"followup_results.json").read_text())["subjects"];hmm=json.loads((ANCHOR/"fits.json").read_text())
    arc=np.load(ANCHOR/"heldout.npz");assert data.ids==list(arc["subjects"]);shape=arc["paddle_persistent"].shape
    saved={a:np.empty(shape) for a in (*NAMES,"matched_shift","directional_shift","previous_torque","current_torque","paddle_torque","observed","pred_durable","pred_immediate","pred_motor","pred_matched_discard")}
    folds=[];max_replay=0.;z=np.zeros(8)
    for s,person in enumerate(data.ids):
        obs=data.obs[s,:,:-1];pad=data.paddle[s,:,:-1];prev=np.c_[obs[:,:1],obs[:,:-1]]
        torque=harmonic(prev);torque[:,0]=0.
        for name,vals in (("previous_torque",torque),("current_torque",harmonic(obs)),("paddle_torque",harmonic(pad)),("observed",np.sign(torque)*np.sin(tr.move[s]*RAD))):saved[name][s]=vals
        bytes_=[np.ascontiguousarray(row).tobytes() for row in obs]
        for f,rec in enumerate(orig[s]["folds"]):
            held=np.arange(15)%5==f;train=~held
            h=hmm[5*s+f];assert h["subject"]==person and h["test_blocks"]==np.flatnonzero(held).tolist()
            dec=Decoder(tr.move[s],gate[s],states[s],tr.half[s],pad,np.array(rec["theta"]),h["models"]["paddle"])
            def aims(sd,a=0.,phase=0.,dur=True):
                return np.stack([target(b,sd,a,phase,dur) for b in bytes_])
            def calc(sd,a=0.,phase=0.,dur=True):return dec.rows(aims(sd,a,phase,dur))
            common=(-np.inf,None,None)
            for sd in dict.fromkeys((rec["noise_sd"],8.,17.,30.)):
                row=calc(sd);ll,_,_=dec.score(row,z);v=ll[train].sum()
                if sd==rec["noise_sd"]:
                    max_replay=max(max_replay,float(abs(ll[held]-arc["paddle_persistent"][s,held]).max()))
                    assert max_replay<1e-8
                    saved["archive"][s,held]=ll[held]
                if v>common[0]+1e-10:common=(v,sd,row)
            _,sd,neutral=common
            if fixed:
                sd=17.;neutral=calc(sd)
            saved["neutral"][s,held]=dec.score(neutral,z)[0][held]
            ol,x=dec.fit(neutral,train,z)
            best={k:(ol,0.,x,neutral) for k in ("motor","immediate","durable","rotated_immediate","rotated_durable")}
            for off,label in ((0.,""),(22.5,"rotated_")):
                for durable,name in ((False,"immediate"),(True,"durable")):
                    prevx=x
                    for a in AMPS[1:]:
                        row=calc(sd,a,off,durable)
                        v,b=dec.fit(row,train,prevx);prevx=b
                        if v>best[label+name][0]+1e-9:best[label+name]=v,a,b,row
            v,a,b,row=best["durable"]
            ir=neutral if a==0 else calc(sd,a,0.,False)
            best["matched_discard"]=(v,a,b,ir)
            da=aims(sd,a,0.,True);ia=aims(sd,a,0.,False) if a else da
            gap=D(da,ia)
            saved["matched_shift"][s,held]=abs(gap[held])
            saved["directional_shift"][s,held]=(np.sign(torque)*gap)[held]
            for name,(v,a,b,row) in best.items():
                ll,q,_=dec.score(row,b);saved[name][s,held]=ll[held]
                if "pred_"+name in saved:
                    saved["pred_"+name][s,held]=(np.sign(torque)*dec.mean_sine(row,b,q))[held]
            folds.append(dict(person=person,fold=f,sd=sd,archived_sd=rec["noise_sd"],
                              fits={k:dict(amp=v[1],motor_deg=v[2].tolist(),training_penalized_ll=v[0]) for k,v in best.items() if k!="matched_discard"}))
        print(f"finished {s+1}/30",flush=True)
    assert all(np.isfinite(v).all() for v in saved.values())
    p=saved["previous_torque"];c=saved["current_torque"];m=saved["paddle_torque"]
    conflict=(abs(p)>.5)&(abs(c)>.5)&(abs(m)>.5)&(p*c<0)&(p*m<0)
    off=(abs(c)<=.2)&(abs(p)>=.7)
    keyboard=rule.keyboard_users(data)
    masks=dict(all=np.ones(shape,bool),conflict=conflict,cueoff=off,late=np.broadcast_to(np.arange(99)>=10,shape),
               keyboard=np.broadcast_to(keyboard[:,None,None],shape),others=np.broadcast_to(~keyboard[:,None,None],shape))
    contrasts={}
    for name,mask in masks.items():
        n=mask.sum(axis=(1,2)); idx=n>0
        def av(v):return np.sum(v*mask,axis=(1,2))[idx]/n[idx]
        differences=[("durable","immediate"),("durable","matched_discard"),("motor","neutral"),("immediate","motor"),("durable","motor"),("rotated_durable","rotated_immediate"),("durable","rotated_durable"),("neutral","archive")]
        contrasts[name]=dict(n=int(n.sum()),people=int(idx.sum()),contrasts={a+"_over_"+b:paired(av(saved[a]-saved[b])) for a,b in differences},
                             shifts={k:float(av(saved[k]).mean()) for k in ("matched_shift","directional_shift","observed","pred_motor","pred_immediate","pred_durable","pred_matched_discard")})
    def circ_hist(v):return np.histogram(v%360,bins=np.arange(0,361,45))[0].tolist()
    result=dict(means={k:float(-saved[k].mean()) for k in NAMES},groups=contrasts,folds=folds,archive_replay=max_replay,
                orientation_octants=dict(beam=circ_hist(data.obs[:,:,:-1]),paddle=circ_hist(data.paddle[:,:,:-1]),first_paddle=circ_hist(data.paddle[:,:,0])),
                first_paddle_zero=int(np.isclose(data.paddle[:,:,0]%360,0).sum()),keys=int(keyboard.sum()))
    (HERE/(prefix+"results.json")).write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/(prefix+"heldout.npz"),subjects=data.ids,keyboard=keyboard,**saved)
    print(json.dumps({k:v for k,v in result.items() if k not in ("folds","groups")},indent=1))
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--fixed17"])
    main(bool(sys.argv[1:]))
