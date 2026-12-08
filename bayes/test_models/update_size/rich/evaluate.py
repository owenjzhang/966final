"""Compare durable over/under evidence weighting against one-report action updates."""
import os,sys,json
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
WORK=HERE/".work";WORK.mkdir(exist_ok=True)
for key in ("TMPDIR","TMP","TEMP","CLANG_MODULE_CACHE_PATH","NUMBA_CACHE_DIR","XDG_CACHE_HOME"):
    os.environ[key]=str(WORK)
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):os.environ[key]="1"
sys.dont_write_bytecode=True
import numpy as np
from numba import njit
from scipy.special import expit,i0e,i1e
from scipy.stats import t as student
sys.path.insert(0,str(HERE.parent));import common as c
BAYES=HERE.parents[2];sys.path.insert(0,str(BAYES))
from core import rule,engine
from models.tolerance_zone import evaluate as tol
VT=BAYES/"test_models/visible_target";ANC=VT/"persistent_gain/anchor"
GRID=(1.,.5,2.,.25,4.);MOTOR=(0.,-.125,.125,-.25,.25,-.5,.5)
ARMS=("archive","unsigned","ordered","reversed","free","bracket","reciprocal","literal","immediate",
      "gain","missed_beam","momentum","rival","conjunction","matched_discard")
D=engine.circ_diff
rad=np.pi/180.

@njit
def forward(a,b,pi,rho):
    ll=np.empty_like(a);priors=np.empty_like(a)
    for i in range(len(a)):
        q=pi
        for j in range(a.shape[1]):
            priors[i,j]=q
            if q<=0: ll[i,j]=a[i,j];post=0.
            elif q>=1:ll[i,j]=b[i,j];post=1.
            else:
                ll[i,j]=np.logaddexp(np.log1p(-q)+a[i,j],np.log(q)+b[i,j])
                post=np.exp(np.log(q)+b[i,j]-ll[i,j])
            q=rho*post+(1-rho)*pi
    return ll,priors

def vm(y,center,k):return k*(np.cos(rad*(y-center))-1)-np.log(360*i0e(k))
class Decoder:
    def __init__(self,y,gates,state,half,pad,x,h):
        self.y=y;self.x=x;self.state=state;self.half=half;self.pad=pad
        self.pi=h["pi"];self.rho=h["rho"];self.gain=h["gain"]
        eta=np.einsum("...i,i->...",gates,x[:5]);delta=h["delta"]
        self.p0=expit(np.clip(eta-self.pi*delta,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        self.p1=expit(np.clip(eta+(1-self.pi)*delta,-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
        stay=vm(y,0,3283.)
        self.stay0=np.log1p(-self.p0)+stay;self.stay1=np.log1p(-self.p1)+stay
        self.w=expit(x[11]);self.ke=3283/(1+np.exp(2*x[14]))
    def parts(self,aim):
        target=D(aim,self.pad)
        x=self.x;within=np.clip(target,-self.half,self.half)
        plan=(x[5]+x[7]*self.state)*within+x[6]*(target-within)
        a=np.sign(plan)*np.hypot(plan,np.exp(x[8]));extra=self.gain*target
        var=np.exp(2*(x[9]+x[12]*np.log1p(abs(a)/15)))
        return a,extra,3283/(1+var),3283/(1+var*np.exp(2*x[10]))
    def decode(self,parts,offset0=0.,offset1=0.,moment=False):
        a,b,k0,kw=parts;a=a+offset0;b=b+offset1
        move=np.logaddexp(np.log1p(-self.w)+vm(self.y,a,k0),np.log(self.w)+vm(self.y,a,kw))
        f0=np.logaddexp(self.stay0,np.log(self.p0)+move)
        f1=np.logaddexp(self.stay1,np.log(self.p1)+vm(self.y,b,self.ke))
        ll,q=forward(f0,f1,self.pi,self.rho)
        if not moment:return ll
        r0=(1-self.w)*i1e(k0)/i0e(k0)+self.w*i1e(kw)/i0e(kw)
        rr=(1-q)*self.p0*r0*np.sin(rad*a)+q*self.p1*i1e(self.ke)/i0e(self.ke)*np.sin(rad*b)
        return ll,rr
def paired(v):
    n=len(v)
    if n<2:return dict(n=n)
    v=np.asarray(v);m=float(v.mean());se=v.std(ddof=1)/np.sqrt(n);w=student.ppf(.975,n-1)*se
    return dict(mean=m,ci95=[m-w,m+w],p=float(2*student.sf(abs(m/se),n-1)) if se else 1.,
                better=int((v>1e-10).sum()),tied=int((abs(v)<=1e-10).sum()),n=n)

def main(fixed17=False):
    data,_=c.inputs();tr=rule.Trials(data);gates=tol.gate(tr)[0];states=tr.recent_fraction(tol.MEMORY)-rule.NEUTRAL_FRACTION
    archived=json.loads((VT/"followup_results.json").read_text())["subjects"]
    hfit=json.loads((ANC/"fits.json").read_text());ref=np.load(ANC/"heldout.npz")
    assert list(ref["subjects"])==data.ids
    shape=ref["paddle_persistent"].shape
    keys=(*ARMS,"sign","intervening","current_error","torque_conflict","matched_gap","signed_aim_gap","observed",
          "pred_unsigned","pred_ordered","pred_rival","pred_matched_discard","ordinary_target","ordered_target","unsigned_target")
    saved={k:np.empty(shape) for k in keys};records=[];maxnull=0.
    for s,sid in enumerate(data.ids):
        o=data.obs[s];p=data.paddle[s];g=c.features(o,p,data.width[s]);sign=g["sign"]
        other=np.asarray(g["miss"],bool)&(sign==0)
        prev=np.c_[o[:,:1],o[:,:-2]]
        saved["sign"][s]=sign;saved["intervening"][s]=np.abs(np.c_[np.zeros(15),tr.move[s,:,:-1]])>1e-9
        saved["current_error"][s]=g["current_error"]
        @lru_cache(None)
        def trajectory(sd,u,v,b,retain=0.):
            beta=np.where(sign>0,u,np.where(sign<0,v,np.where(other,b,1.)))
            keep=np.where(sign!=0,retain,np.where(other,b,1.)) if retain else None
            return c.trajectory(o,sd,beta,retained=keep)
        folds=[]
        for f,raw in enumerate(archived[s]["folds"]):
            train,test=c.fold_masks(f)
            assert raw["test_blocks"]==np.flatnonzero(test).tolist()==hfit[s*5+f]["test_blocks"]
            h=hfit[s*5+f]["models"]["paddle"]
            dec=Decoder(tr.move[s],gates[s],states[s],tr.half[s],p[:,:-1],np.array(raw["theta"]),h)
            sd=17. if fixed17 else raw["noise_sd"]
            neutral=trajectory(sd,1.,1.,1.)
            if fixed17:
                oldn=trajectory(raw["noise_sd"],1.,1.,1.)
            else:oldn=neutral
            replay=dec.decode(dec.parts(oldn))[test]
            maxnull=max(maxnull,float(abs(replay-ref["paddle_persistent"][s,test]).max()));assert maxnull<1e-8,maxnull
            best={}
            def offer(name,pars,ll):
                val=float(ll[train].sum())
                if name not in best or val>best[name][0]+1e-9:
                    best[name]=(val,tuple(pars),ll)
            def score(aim):return dec.decode(dec.parts(aim))
            offer("archive",(1.,1.,1.),score(neutral))
            for b in (1.,.5,2.):
                for u in GRID:
                    ll=score(trajectory(sd,u,u,b));offer("unsigned",(u,u,b),ll)
            baseline=best["unsigned"];u0,_,b0=baseline[1]
            ut=trajectory(sd,u0,u0,b0);bp=dec.parts(ut)
            for name in ("ordered","reversed","free","reciprocal","immediate"):
                best[name]=baseline
            for u in GRID:
                for v in GRID:
                    pair=(u,v,b0);ll=score(trajectory(sd,*pair))
                    offer("free",pair,ll)
                    if u>=v:
                        offer("ordered",pair,ll)
                        offer("immediate",pair,score(trajectory(sd,*pair,retain=u0)))
                    if u<=v:offer("reversed",pair,ll)
                    if u>=1>=v:offer("bracket",pair,ll)
            for gain in (0.,.5,1.):
                params=(u0*2**gain,u0*2**(-gain),b0)
                offer("reciprocal",params,score(trajectory(sd,*params)))
            pair=(2.,.5,b0);offer("literal",pair,score(trajectory(sd,*pair)))
            # Report-only terms preserve the signed-neutral memory and the original conditional widths.
            ordinary=D(neutral,p[:,:-1])
            to_missed=(D(prev,p[:,:-1]+bp[0]),D(prev,p[:,:-1]+bp[1]))
            step=g["prior_move"]
            motor_inputs={"gain":(ordinary,ordinary),"missed_beam":to_missed,"momentum":(step,step)}
            for name,(d0,d1) in motor_inputs.items():
                for u in MOTOR:
                    for v in MOTOR:
                        gain=np.where(sign>0,u,np.where(sign<0,v,0.))
                        offer(name,(u,v),dec.decode(bp,gain*d0,gain*d1))
            rival=max(("unsigned","immediate","gain","missed_beam","momentum"),key=lambda n:best[n][0])
            best["rival"]=best[rival]
            immediate=trajectory(sd,*best["immediate"][1],retain=u0)
            ip=dec.parts(immediate)
            offer("conjunction",("none",0.,0.),best["immediate"][2])
            for label,(aa,bb) in {"missed_beam":(D(prev,p[:,:-1]+ip[0]),D(prev,p[:,:-1]+ip[1])),"momentum":(step,step)}.items():
                for uu in MOTOR:
                    for vv in MOTOR:
                        cc=np.where(sign>0,uu,np.where(sign<0,vv,0.))
                        v0=cc*aa;v1=cc*bb
                        v0[:,1:]+=.5*v0[:,:-1].copy()
                        v1[:,1:]+=.5*v1[:,:-1].copy()
                        offer("conjunction",(label,uu,vv),dec.decode(ip,v0,v1))
            params=best["ordered"][1]
            full=trajectory(sd,*params);current=trajectory(sd,*params,retain=u0)
            matched=score(current);offer("matched_discard",params,matched)
            for key in ARMS:saved[key][s,test]=best[key][2][test]
            # Compare intended signed correction caused by the current change in evidence power
            # versus returning toward the last missed beam (both in current action coordinates).
            a=D(current,ut);repair=D(prev,ut)
            conflict=(sign!=0)&(abs(a)>1e-8)&(abs(repair)>1e-8)&(a*repair<0)
            saved["torque_conflict"][s,test]=conflict[test]
            for k,x in (("matched_gap",abs(D(full,current))),("signed_aim_gap",a),
                        ("ordinary_target",ordinary),("ordered_target",D(full,p[:,:-1])),("unsigned_target",D(ut,p[:,:-1]))):
                saved[k][s,test]=x[test]
            orient=np.sign(ordinary)
            saved["observed"][s,test]=(orient*np.sin(rad*tr.move[s]))[test]
            for name,tgt in (("unsigned",ut),("ordered",full),("matched_discard",current),("rival",ut)):
                if name=="rival" and rival in motor_inputs:
                    over,under=best[rival][1];g0=np.where(sign>0,over,np.where(sign<0,under,0.))
                    d0,d1=motor_inputs[rival];_,moment=dec.decode(bp,g0*d0,g0*d1,True)
                else:
                    if name=="rival" and rival=="immediate":tgt=trajectory(sd,*best[rival][1],retain=u0)
                    _,moment=dec.decode(dec.parts(tgt),moment=True)
                saved["pred_"+name][s,test]=(orient*moment)[test]
            folds.append(dict(fold=f,test_blocks=raw["test_blocks"],sd=sd,rival=rival,
                              fit={k:dict(theta=v[1],train_ll=v[0]) for k,v in best.items()}))
        records.append(dict(subject=sid,folds=folds));print(f"done {s+1}/30",flush=True)
    assert all(np.isfinite(a).all() for a in saved.values())
    sign=saved["sign"];moved=saved["intervening"]>0
    follow=np.zeros_like(sign,bool);follow[:,:,1:]=(sign[:,:,:-1]!=0)&(sign[:,:,1:]==0)
    masks=dict(all=np.ones(shape,bool),affected=sign!=0,over=sign>0,under=sign<0,carryover=follow,
               affected_move=(sign!=0)&moved,affected_stay=(sign!=0)&~moved,conflict=saved["torque_conflict"]>0)
    band=(abs(saved["current_error"])>=10)&(abs(saved["current_error"])<=40)
    masks.update(over_10_40=(sign>0)&band,under_10_40=(sign<0)&band)
    pairs=[("ordered","unsigned"),("reversed","unsigned"),("free","unsigned"),("ordered","reversed"),("ordered","rival"),
           ("ordered","immediate"),("ordered","matched_discard"),("ordered","conjunction"),("ordered","gain"),("ordered","missed_beam"),("ordered","momentum"),
           ("unsigned","archive"),("bracket","archive"),("reciprocal","unsigned"),("literal","archive")]
    report={}
    for k,m in masks.items():
        n=m.sum(axis=(1,2));ok=n>0
        av=lambda v:(v*m).sum(axis=(1,2))[ok]/n[ok]
        report[k]=dict(responses=int(n.sum()),people=int(ok.sum()),compares={a+"_over_"+b:paired(av(saved[a]-saved[b])) for a,b in pairs},
                       calibration={key:float(av(saved[key]).mean()) if ok.any() else None for key in ("observed","pred_unsigned","pred_ordered","pred_rival","pred_matched_discard","matched_gap")})
    out=dict(archive_replay=maxnull,participants=records,losses={k:float(-saved[k].mean()) for k in ARMS},groups=report)
    prefix="fixed17_" if fixed17 else ""
    (HERE/(prefix+"results.json")).write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/(prefix+"heldout.npz"),subjects=data.ids,**saved)
    print(out["losses"],flush=True)
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--fixed17"])
    main(bool(sys.argv[1:]))
