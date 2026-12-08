"""Independent dense-grid observer and fitted held-out score verification."""
import evaluate as e
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import norm

def independent_observer(x, env, beta, store, scale=1.):
    g = np.arange(120)*3.
    sep = (g[:,None]-g[None,:]+180)%360-180
    if env=="change-point-env":
        trans = (15/16)*np.eye(len(g))+np.full((len(g),len(g)),1/(16*len(g)))
    else:
        trans = norm.pdf(sep,scale=15)
        trans /= trans.sum(axis=1,keepdims=True)
    var = np.array([[15/16,1/16],[1/16,15/16]])
    p = np.full((120,2),1/240)
    out=[]
    for beam,pad,width in x:
        d=(beam-g+180)%360-180
        likelihood=sum(norm.pdf(d[:,None]+k,scale=np.array([10,30])*scale) for k in (-360,0,360))
        r=abs((beam-pad+180)%360-180)/(width/2)
        cue=max(1-abs(r-1)/.25,0)*(.5 if r>1 else -.5)*(1 if width==60 else .75)
        plain=p*likelihood
        tilt=p*likelihood**(1+beta*cue)
        tilt=tilt/tilt.sum()
        out.append(np.dot(tilt.sum(axis=1), np.sin(np.radians(g-pad)))*180/np.pi)
        p=tilt if store else plain/plain.sum()
        p=np.einsum('ij,jk,kl->il',trans.T,p,var,optimize=False)
    return np.array(out)

def independent_fit(x,y):
    precision=np.repeat(.25,x.shape[-1])
    precision[0]=.04
    def objective(b):
        z=np.einsum('ij,j->i',x,b)
        value=np.logaddexp(0,(1-2*y)*z).sum()+np.dot(b,precision*b)/2
        grad=np.einsum('ij,i->j',x,expit(z)-y)+precision*b
        return value,grad
    opt=minimize(objective,np.zeros(len(precision)),jac=True,method="L-BFGS-B",
                 options=dict(gtol=1e-9,ftol=1e-15,maxiter=3000,maxcor=30))
    assert opt.success
    return opt.x

def run(env):
    ids,data,_=e.load(env)
    model=e.observer(data[0,:2],env,1)
    eps=.0001
    errors=[]
    for i in range(2):
        x=data[0,i]
        mean=independent_observer(x,env,0,True)
        imm=(independent_observer(x,env,eps,False)-independent_observer(x,env,-eps,False))/(2*eps)
        store=(independent_observer(x,env,eps,True)-independent_observer(x,env,-eps,True))/(2*eps)
        errors.append(np.abs(np.stack((mean,imm,store),axis=1)-model[i]).max(axis=0))
    dense_err=np.max(errors,axis=0)
    assert np.all(dense_err<2e-6)
    with np.load(e.ROOT/(env+'.npz')) as a:
        scores=a['held_logp']
        choice=a['scale_choices']
        assert np.isfinite(scores).all() and scores.max()<=0
        assert np.array_equal(ids,a['ids'])
    summary=json.loads((e.ROOT/(env+'.json')).read_text())
    gain=(scores[:,:,:,1]-scores[:,:,:,0]).mean(axis=(1,2))
    assert np.allclose(gain,summary['participant_gains'],atol=1e-14,rtol=0)
    scale=e.SCALES[choice[0,0]]
    X,M,Z,Y,*_=e.features(data[0],e.observer(data[0],env,scale))
    train=np.arange(15)%5!=0
    ismove=(np.abs(Y)>1e-6)
    signed=ismove & (np.abs(np.abs(Y)-180)>1e-6)
    y=(Y>0).astype(float)
    mask=train[:,None]&signed
    bm=independent_fit(M[train].reshape(-1,M.shape[-1]),ismove[train].flatten().astype(float))
    mscore=e.logp(ismove[~train], np.einsum('ijk,k->ij',M[~train],bm))
    errors=[]
    for i,x in enumerate([X,np.concatenate((X,Z),axis=2)]):
        b=independent_fit(x[mask],y[mask])
        ds=e.logp(y[~train],np.einsum('ijk,k->ij',x[~train],b))
        errors.append(np.abs(mscore+ds*signed[~train]-scores[0,~train,:,i]).max())
    assert max(errors)<1e-4
    return dict(dense_mean_immediate_total_errors=dense_err.tolist(),
                first_person_first_fold_independent_optimizer_max_logp_error=list(errors),
                all_heldout_dimensions=list(scores.shape),participant_averages_verified=True)
if __name__=="__main__":
    checks={env:run(env) for env in e.ENVIRONMENTS}
    (e.ROOT/"verification.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks)
