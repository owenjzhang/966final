"""Independent width fits of recurrent and current-only reward–volatility models."""
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from scipy.stats import t as student
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from core import engine
WORK = HERE / ".work" / "cache"
engine.BUILD_DIR = WORK
FOLDS = np.arange(15) % 5
diff = engine.circ_diff


def lag(x, n=1):
    y = np.zeros_like(x)
    y[..., n:] = x[..., :-n]
    return y


def trace(x):
    y = np.zeros_like(x, dtype=float)
    for j in range(x.shape[-1]):
        y[..., j] = .2*x[..., j] + (.8*y[..., j-1] if j else 0)
    return y


def run_filter(obs, loc, width, miss, sd, switch, odds, persistent, bins=120, variable_noise=False):
    shape = obs.shape
    obs, loc, width, miss = (x.reshape(-1,shape[-1]) for x in (obs,loc,width,miss))
    grid = np.arange(bins)*360/bins
    unit = np.exp(1j*np.deg2rad(grid))
    dd = diff(grid, 0)
    drift = np.array([sd,sd] if variable_noise else [8.,32.])
    beam_sd = np.array([8.,32.] if variable_noise else [sd,sd])
    kernel = np.exp(-.5*(dd[None,:]/drift[:,None])**2)
    kernel /= kernel.sum(axis=1,keepdims=True)
    fft_kernel = np.fft.rfft(kernel)
    attenuation = np.real(np.einsum("sg,g->s",kernel,unit))
    trans = np.array([[1-switch,switch],[switch,1-switch]])
    if variable_noise:
        atten_weight = trans @ (attenuation * np.exp(-.5*np.deg2rad(beam_sd)**2))
    else:
        atten_weight = (trans @ attenuation) * np.exp(-.5*np.deg2rad(sd)**2)
    prior = np.full((len(obs),2,bins), .5/bins)
    out = np.empty((4,*obs.shape))
    for j in range(obs.shape[-1]):
        e = diff(obs[:,j,None],grid)
        like = sum(np.exp(-.5*((e+k)/sd)**2) for k in (-360,0,360))
        center = diff(loc[:,j,None],grid)
        half = width[:,j,None]/2
        catch = sum(ndtr((center+k+half)/sd) - ndtr((center+k-half)/sd)
                    for k in (-360,0,360))
        p_miss = (1 - (prior.sum(axis=1)*catch).sum(axis=1)).clip(0,1)
        if variable_noise:
            # Relative likelihoods of unequal-width emissions include their density constants.
            scaled = beam_sd[None,:,None]
            obsdiff = e[:,None,:]
            like_by_state = sum(np.exp(-.5*((obsdiff+k)/scaled)**2)
                                for k in (-360,0,360)) * (16/scaled)
            c = center[:,None,:]
            r = half[:,None,:]
            prob = sum(ndtr((c+k+r)/scaled)-ndtr((c+k-r)/scaled) for k in (-360,0,360))
            p_miss = (1-(prior*prob).sum(axis=(1,2))).clip(0,1)
            post = prior*like_by_state
        else:
            post = like[:,None,:]*prior
        z = post.sum(axis=(1,2))
        post /= z[:,None,None]
        tilted = post.copy()
        tilted[:,1] *= np.power(odds, miss[:,j]-p_miss)[:,None]
        tilted /= tilted.sum(axis=(1,2),keepdims=True)
        moment = np.einsum("bsg,g,s->b",tilted,unit,atten_weight)
        out[:, :, j] = [np.rad2deg(np.sqrt(-2*np.log(np.abs(moment).clip(1e-12,1)))),
                         np.angle(moment,deg=True)%360, -np.log(z), p_miss]
        mem = tilted if persistent else post
        switched = np.einsum("ab,pat->pbt",trans,mem)
        prior = np.fft.irfft(np.fft.rfft(switched)*fft_kernel,n=bins).clip(0)
        prior /= prior.sum(axis=(1,2),keepdims=True)
    return out.reshape((4,*shape))


def settings():
    return [(sd,h,k,a) for sd in (15,30) for h in (.05,.20)
            for k in (1,2,4) for a in ([False] if k==1 else [False,True])]


def all_filters(d, variable_noise=False):
    # The same cached path is used only inside one evaluation, and is recomputed each run.
    x = (d.obs[:,:,:-1],d.paddle[:,:,:-1],d.width[:,:,:-1],1-d.hit[:,:,:-1])
    return {p:run_filter(*x,*p,variable_noise=variable_noise) for p in settings()}


def base_width(d,i):
    w=(d.width[i,:,:-1]>90).astype(float)
    m=(1-d.hit[i,:,:-1]).astype(float)
    e=np.abs(diff(d.obs[i,:,:-1],d.paddle[i,:,:-1]))/60
    edge=e-d.width[i,:,:-1]/120
    step=diff(d.paddle[i,:,:-1],lag(d.paddle[i,:,:-1]))
    step[:,0]=0
    sw=w!=lag(w)
    sw[:,0]=False
    moved=(np.abs(step)>2).astype(float)
    time=np.broadcast_to(np.linspace(0,1,99),w.shape)
    cols=[np.ones_like(w),w,m,w*m,e,np.minimum(e,1),np.maximum(edge,0),w*e,
          moved,sw,np.minimum(np.abs(step)/60,2),time,np.sqrt(time)]
    for v in (w,m,w*m,e,sw.astype(float),moved):
        cols += [lag(v),lag(v,2),trace(v)]
    return cols


def shared_width(base, neutral):
    surprise=np.minimum(neutral[2],9)/3
    unexpected=(neutral[3]-.5)*2
    return np.stack(base+[surprise,lag(surprise),trace(surprise),unexpected,
                          lag(unexpected),trace(unexpected)],axis=-1)


def width_design(common, filter_out):
    return np.concatenate([common, ((filter_out[0]-35)/10)[...,None]],axis=-1)


def dir_design(d,i,filter_out):
    loc=d.paddle[i,:,:-1]
    aim=diff(filter_out[1],loc)/45
    beam=diff(d.obs[i,:,:-1],loc)/45
    prev=diff(loc,lag(loc))/45
    prev[:,0]=0
    m=1-d.hit[i,:,:-1]
    w=d.width[i,:,:-1]>90
    return np.stack([np.ones_like(aim),beam,beam*w,beam*m,np.sign(beam),
                     prev,lag(beam),trace(beam),aim],axis=-1)


def fit(X,y,start=None):
    # Common weak Gaussian penalty (including the intercept) regularizes rare widths.
    lam=np.ones(X.shape[1]); lam[0]=.1
    def objective(b):
        z=np.einsum("ni,i->n",X,b)
        return (np.logaddexp(0,(1-2*y)*z).sum()+.5*(lam*b) @ b,
                np.einsum("ni,n->i",X,expit(z)-y) + lam*b)
    b = np.zeros(X.shape[1]) if start is None else start.copy()
    # Last feature (dispersion or clockwise signed ideal displacement) is monotone.
    bounds=[(None,None)]*(len(b)-1)+[(0,None)]
    res=minimize(objective,b,method="L-BFGS-B",jac=True,bounds=bounds,
                 options={"ftol":1e-12,"maxiter":550,"maxls":30,"gtol":2e-5})
    if not res.success:
        raise ValueError(res.message)
    return res.x,res.fun


def log_scores(X,y,b):
    return -np.logaddexp(0,(1-2*y)*np.einsum("...i,i->...",X,b))


def paired(a,mask):
    n=mask.sum(axis=(1,2))
    vals=(a*mask).sum(axis=(1,2))[n>0]/n[n>0]
    mu=vals.mean()
    se=vals.std(ddof=1)/np.sqrt(len(vals))
    ci=student.ppf(.975,len(vals)-1)*se
    return dict(n=int(n.sum()),people=len(vals),gain=float(mu),se=float(se),
                ci=[float(mu-ci),float(mu+ci)],p=float(2*student.sf(abs(mu)/se,len(vals)-1)) if se else 1.,
                better=int((vals>1e-10).sum()),worse=int((vals< -1e-10).sum()),
                tied=int((np.abs(vals)<=1e-10).sum()),per_person=vals.tolist())


def main():
    d=engine.load_data()
    assert d.obs.shape==(30,15,100)
    np.testing.assert_allclose(d.width,np.where(d.width>90,120,60),rtol=0,atol=1e-10)
    filters=all_filters(d)
    print("Generated filter trajectories",flush=True)
    y=(d.width[:,:,1:]>90).astype(float)
    change=diff(d.paddle[:,:,1:],d.paddle[:,:,:-1])
    eligible=(abs(change)>2)&(abs(change)<180-1e-8)
    direction=(change>0).astype(float)
    arms=("neutral","transient","recurrent")
    width_ll={a:np.full(y.shape,np.nan) for a in arms}
    dir_ll={a:np.full(y.shape,np.nan) for a in arms}
    fits=[]
    for i,subject in enumerate(d.ids):
        base=base_width(d,i)
        common={(sd,h):shared_width(base,filters[(sd,h,1,False)][:,i])
                for sd in (15,30) for h in (.05,.20)}
        matrices={p:width_design(common[p[:2]],v[:,i]) for p,v in filters.items()}
        subj=[]
        for f in range(5):
            test=FOLDS==f
            scores={}
            coeff={}
            for p,X in matrices.items():
                ref=coeff.get((*p[:2],1,False))
                coeff[p],scores[p]=fit(X[~test].reshape(-1,X.shape[-1]),y[i,~test].ravel(),ref)
            choice={a:min((p for p in filters if p[2]==1 or
                       (a!="neutral" and p[3]==(a=="recurrent"))),key=scores.get) for a in arms}
            D=dir_design(d,i,filters[choice["neutral"]][:,i])
            train_mask=(~test[:,None])&eligible[i]
            b,_=fit(D[train_mask],direction[i][train_mask])
            records={}
            for a in arms:
                p=choice[a]
                X=matrices[p]
                width_ll[a][i,test]=log_scores(X[test],y[i,test],coeff[p])
                Dx=dir_design(d,i,filters[p][:,i])
                dir_ll[a][i,test]=log_scores(Dx[test],direction[i,test],b)
                records[a]=dict(setting=p,penalized_train_loss=float(scores[p]),
                        width_coeff=coeff[p].tolist(),width_score=float(width_ll[a][i,test].sum()))
            subj.append(dict(fold=f,test_blocks=np.flatnonzero(test).tolist(),arms=records,
                             direction_coeff=b.tolist()))
        fits.append(dict(subject=subject,folds=subj))
        print(i+1,flush=True)
    full=np.ones_like(y,dtype=bool)
    m=(1-d.hit[:,:,:-1]).astype(bool)
    after=(~m)&lag(m)
    summary={"primary":paired(width_ll["recurrent"]-width_ll["transient"],full),
             "recurrent_vs_off":paired(width_ll["recurrent"]-width_ll["neutral"],full),
             "transient_vs_off":paired(width_ll["transient"]-width_ll["neutral"],full),
             "catch_after_miss":paired(width_ll["recurrent"]-width_ll["transient"],after),
             "direction":paired(dir_ll["recurrent"]-dir_ll["transient"],eligible),
             "width_loss":{a:float(-v.mean()) for a,v in width_ll.items()},
             "direction_loss":{a:float(-np.mean((v*eligible).sum(axis=(1,2))/eligible.sum(axis=(1,2)))) for a,v in dir_ll.items()},
             "wide_count":int(y.sum())}
    assert np.isfinite(np.stack(list(width_ll.values()))).all()
    np.savez_compressed(HERE/"heldout.npz",subjects=d.ids,wide=y.astype(bool),eligible=eligible,
           after_miss_catch=after,clockwise=direction.astype(bool),**width_ll,
           **{"direction_"+a:v for a,v in dir_ll.items()})
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=fits),indent=1,allow_nan=False)+"\n")
    print({k:v.get("gain",v) if isinstance(v,dict) else v for k,v in summary.items()},flush=True)
if __name__=="__main__":
    main()
