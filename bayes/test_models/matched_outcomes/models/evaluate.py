"""Two matched continuous-location models with one focal evidence perturbation."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy import stats

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
sys.path.insert(0, str(BAYES))
from core import engine
sys.path.insert(0, str(BAYES/"test_models"/"belief_round"/"replication"))
import importlib.util
spec = importlib.util.spec_from_file_location("replication", sys.path[0]+"/evaluate.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)
D = np.pi/180
TOL = 1e-9
diff = engine.circ_diff
ENV = rep.ENVIRONMENTS

def masks(x):
    obs,pad,w = np.moveaxis(x,-1,0)
    err = diff(obs,pad)
    margin = abs(err)-w/2
    mask = (abs(margin)>TOL)&(abs(margin)<=5+TOL)
    return err,margin,mask

def organize(x):
    blocks = x.reshape(-1,100,3)
    _, seq = np.unique(blocks[:,:,0],axis=0,return_inverse=True)
    order = np.random.default_rng(312064).permutation(seq.max()+1)
    fold = (np.argsort(order)%5)[seq]
    err,margin,near = masks(blocks)
    pairs = []
    for s in np.unique(seq):
        bb = np.where(seq==s)[0]
        for t in range(98):
            for a in bb[near[bb,t]&(margin[bb,t]>0)]:
                for b in bb[near[bb,t]&(margin[bb,t]<0)]:
                    if a//15!=b//15 and blocks[a,t,2]==blocks[b,t,2] and err[a,t]*err[b,t]>0:
                        pairs.append((s,t,a,b))
    s,t,a,b = np.array(pairs).T
    strata, groups, counts = np.unique(np.column_stack((s,t)),axis=0,return_inverse=True,return_counts=True)
    key = np.repeat(s,2)*100+np.repeat(t,2)
    flat = np.column_stack((a,b)).ravel()*99+np.repeat(t+1,2)
    wt = np.repeat(.5/counts[groups],2)
    return seq,fold,dict(pair=np.array(pairs),row=flat,weight=wt,key=key,
                         n_strata=len(strata),n_pairs=len(pairs))

def obs_features(x,env,amplitude=0.5,noise_scale=1.):
    """Separate one-beam branches. Older branch at j was tilted only at j−1."""
    n,t,_=x.shape
    grid=rep.GRID
    sd=noise_scale*np.array(engine.MAIN_LEVELS)[None,:,None]
    state=np.full((n,2,len(grid)),1/(2*len(grid)))
    older=state.copy()
    kernel=np.exp(-.5*(diff(grid,0)/engine.DRIFT_SD)**2)
    kernel=np.fft.rfft(kernel/kernel.sum())
    def advance(state):
        switched=state*15/16+state[:,::-1]/16
        if env==ENV[1]:
            return switched*15/16+switched.mean(axis=2,keepdims=True)/16
        return np.fft.irfft(np.fft.rfft(switched,axis=2)*kernel,n=len(grid),axis=2)
    def normalize(a):
        return a/a.sum(axis=(1,2),keepdims=True)
    _,margin,near=masks(x)
    cue=np.sign(margin)*near
    out=np.empty((n,t,3))
    for j in range(t):
        delta=diff(grid[None,None,:],x[:,j,0,None,None])
        ll=sum(np.exp(-.5*((delta+k)/sd)**2) for k in (-360.,0.,360.))/sd
        current=ll**(1+amplitude*cue[:,j,None,None])
        plain=normalize(ll*state)
        immediate=normalize(current*state)
        stored=normalize(current*older)
        projection=np.sin(D*(grid[None,:]-x[:,j,1,None]))/D
        for k,posterior in enumerate((plain,immediate,stored)):
            out[:,j,k]=(posterior.sum(axis=1)*projection).sum(axis=1)
        state=advance(plain)
        older=advance(immediate)
    return out

def features(x,env,noise_scale=1.):
    blocks=x.reshape(-1,100,3)
    moments=np.concatenate([obs_features(batch,env,noise_scale=noise_scale) for batch in np.array_split(blocks,10)])
    obs,pad,width=np.moveaxis(blocks,-1,0)
    err,margin,near=masks(blocks)
    lag=rep.lag
    main,imm,stored=np.moveaxis(moments,-1,0)
    movement=diff(np.roll(pad,-1,axis=1),pad)
    old_movement=lag(movement)
    old_err=lag(err)
    signed_edge=np.sign(err)*near*np.sign(margin)
    old_imm=lag(imm-main)
    narrow=(width==60).astype(float)
    beamturn=diff(obs,lag(obs))
    beamturn[:,0]=0
    one=np.ones_like(err)
    limit=lambda e: np.clip(e,-90,90)
    # Common motor centers in degrees. 20° and 10° convert bounded inputs to
    # comparable angular scales. The shared immediate moment coefficient is ≥0.
    bg=[10*one,imm,limit(err),20*np.tanh(err/20),limit(err)*narrow,
        limit(old_movement),limit(old_err),limit(beamturn),
        10*signed_edge,10*np.sign(err)*near,10*signed_edge*narrow,10*lag(signed_edge)]
    gate=[one,abs(imm)/20,abs(limit(err))/20,np.tanh(abs(err)/20),narrow,
          (margin>0).astype(float),near.astype(float),abs(old_movement)>1e-6,
          abs(limit(old_movement))/20,abs(limit(beamturn))/20,abs(narrow-lag(narrow))]
    # Distinguish the direction of last error and both sides of the same edge.
    # Separate finite impulse response terms allow fitted motor carryover/decay.
    old_side=np.sign(old_err)
    old_cue=lag(signed_edge)
    ext=[one*3,5*old_side,5*old_cue,old_side*np.clip(lag(margin),-5,5),
         5*old_side*lag(narrow),limit(old_movement)/4,limit(err)/4,
         old_imm,old_imm*np.minimum(abs(err)/60,2),
         old_imm*np.minimum(abs(old_movement)/30,2),lag(old_imm),stored-imm]
    # Heteroscedasticity uses current shared immediate target distance.
    distance=np.log1p(abs(imm)/15)
    stack=lambda a:np.stack(a,axis=-1)[:,:-1].reshape(-1,len(a))
    return stack(bg),stack(gate),stack(ext),movement[:,:-1].ravel(),distance[:,:-1].ravel(),moments

def wc(y,mu,logscale):
    """Wrapped Cauchy per degree. Derivatives are with respect to mean and log scale."""
    a=np.exp(logscale)*D
    ang=(y-mu)*D
    # Equivalent to cosh(a)-cos(ang), with reduced cancellation.
    denom=2*(np.sinh(.5*a)**2+np.sin(.5*ang)**2)
    ell=np.log(np.sinh(a))-np.log(360.)-np.log(denom)
    dmu=np.sin(ang)*D/denom
    dlog=a*(1/np.tanh(a)-np.sinh(a)/denom)
    return ell,dmu,dlog

def mat(a,b):
    # Explicit sums also avoid spurious Accelerate floating-point exception flags.
    return np.einsum("ij,j->i",a,b)
    
def background(bg,gate,y,distance,train):
    move=abs(y)>1e-6
    gate_beta=rep.fit(gate[train],move[train].astype(float))
    idx=train&move
    X=bg[idx]; Y=y[idx]; V=distance[idx]
    k=X.shape[1]
    bounds=[(-3,3)]*k+[(np.log(.35),np.log(45)),(-1,1)]
    bounds[1]=(0,3)
    prior=np.zeros(k); prior[1]=.6
    def objective(theta):
        mu=mat(X,theta[:k])
        val,du,ds=wc(Y,mu,theta[k]+theta[k+1]*V)
        penalty=theta[:k]-prior
        value=-val.sum()+.5*np.sum(penalty**2)+theta[-1]**2
        grad=np.r_[-mat(X.T,du)+penalty,-ds.sum(),-np.sum(V*ds)+2*theta[-1]]
        return value,grad
    opt=minimize(objective,np.r_[prior,np.log(8),0.],jac=True,method="L-BFGS-B",bounds=bounds,
                 options=dict(maxiter=500,ftol=1e-12,gtol=1e-5))
    if not opt.success: raise RuntimeError(opt.message)
    t=opt.x
    return mat(bg,t[:k]), t[k]+t[k+1]*distance, mat(gate,gate_beta), t, gate_beta

def fitext(X,y,mu,ls,w):
    def objective(b):
        val,du,_=wc(y,mu+mat(X,b),ls)
        return -np.sum(w*val)+.5*np.sum(b*b), -mat(X.T,w*du)+b
    k=X.shape[1]
    opt=minimize(objective,np.zeros(k),jac=True,method="BFGS",options=dict(gtol=1e-6,maxiter=200))
    if np.max(abs(opt.jac))>1e-4:raise RuntimeError((opt.message,opt.jac))
    return opt.x

def predict(y,mu,ls,gate):
    return np.where(abs(y)>1e-6,rep.logp(1,gate)+wc(y,mu,ls)[0],rep.logp(0,gate))

def fit_env(env,noise_scale=1.):
    ids,x,checks=rep.load(env)
    seq,fold,match=organize(x)
    print(env,match["n_strata"],match["n_pairs"],flush=True)
    bg,gate,X,y,v,mom=features(x,env,noise_scale)
    idx=match["row"]
    pairs=match["pair"]; w=match["weight"]; m=len(idx)
    pid=idx//(99*15); sq=seq[idx//99]; fobs=fold[idx//99]
    a=x.reshape(-1,100,3)
    orig_side=np.sign(diff(a[idx//99,idx%99-1,0],a[idx//99,idx%99-1,1]))
    beamdir=np.sign(diff(a[idx//99,idx%99-1,0],a[idx//99,idx%99,1]))
    narm=2
    ctr=np.full((m,narm),np.nan)
    ls=np.full(m,np.nan); logit=np.full(m,np.nan)
    base=np.full(m,np.nan); coefs=[]; bg_params=[]; gate_params=[]
    # Per-fold background for *all* training matches comes only from that
    # outer fold's training blocks. Test pairs and repeated paths are excluded.
    for f in range(5):
        base_f=np.empty(m); scale_f=np.empty(m); gate_f=np.empty(m)
        bp=[]; gp=[]
        for p in range(len(ids)):
            span=slice(p*1485,(p+1)*1485)
            train=np.repeat(fold[p*15:(p+1)*15]!=f,99)
            assert np.any(train) and train.sum()>=99
            b,s,g,u,h=background(bg[span],gate[span],y[span],v[span],train)
            sel=pid==p; ix=idx[sel]-p*1485
            base_f[sel],scale_f[sel],gate_f[sel]=b[ix],s[ix],g[ix]
            bp.append(u);gp.append(h)
        bg_params.append(bp);gate_params.append(gp)
        test=fobs==f; train=(~test)&(abs(y[idx])>1e-6)
        ls[test]=scale_f[test];logit[test]=gate_f[test];base[test]=base_f[test]
        bets=[]
        for arm in range(2):
            xx=X[idx,:X.shape[1]-1+arm]
            b=fitext(xx[train],y[idx[train]],base_f[train],scale_f[train],w[train])
            ctr[test,arm]=base_f[test]+mat(xx[test],b)
            bets.append(b)
        coefs.append(np.array([np.r_[bets[0],0.],bets[1]]))
    yy=y[idx]
    score=predict(yy[:,None],ctr,ls[:,None],logit[:,None])
    assert np.isfinite(score).all() and np.allclose(w.sum(),match["n_strata"])
    np.savez_compressed(HERE/(env+("-high-noise" if noise_scale!=1 else "")+".npz"),ids=ids,sequence=seq,block_fold=fold,pairs=pairs,
                        row=idx,weight=w,subject=pid,seq=sq,key=match["key"],fold=fobs,
                        outcome=yy,base=base,logscale=ls,logit=logit,center=ctr,design=X[idx],
                        logp=score,coefs=coefs,bg_coefs=bg_params,gate_coefs=gate_params,
                        old_side=orig_side,beamdir=beamdir,raw_moments=mom)
    print(env,"fits complete",flush=True)

if __name__=="__main__":
    for scale in (1.,1.4):
        for env in ENV: fit_env(env,scale)
