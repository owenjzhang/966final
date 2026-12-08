"""Verify matching, causal Bayesian branches, response-density normalization and fit replay."""
import json
import numpy as np
from scipy import stats
import evaluate as e
from report import quantized

def direct(block,env,noise,cutoff,old=True,immediate=True):
    """Dense forward filter. Change the likelihood only at the named focal times."""
    g=np.arange(120)*3
    if env==e.ENV[1]:
        transition=np.eye(len(g))*15/16+np.full((len(g),len(g)),1/(16*len(g)))
    else:
        transition=stats.norm.pdf(e.diff(g[:,None],g[None,:]),scale=15)
        transition/=transition.sum(axis=1,keepdims=True)
    var=np.array([[15,1],[1,15]])/16
    p=np.full((len(g),2),1/(len(g)*2))
    for t,(obs,pad,width) in enumerate(block[:cutoff+1]):
        d=e.diff(obs,g)[:,None]; sd=np.array([10.,30.])*noise
        density=sum(stats.norm.pdf(d+k,scale=sd) for k in (-360,0,360))
        margin=abs(e.diff(obs,pad))-width/2
        if (old and t==cutoff-1 or immediate and t==cutoff) and e.TOL<abs(margin)<=5+e.TOL:
            density=density**(1+.5*np.sign(margin))
        post=p*density
        post/=post.sum()
        if t==cutoff:
            return np.sum(post.sum(axis=1)*np.sin((g-pad)*e.D))/e.D
        p=np.einsum('ig,ij,jk->gk',transition,post,var)

def run(env,noise):
    ids,x,_=e.rep.load(env); blocks=x.reshape(-1,100,3)
    seq,fold,m=e.organize(x)
    with np.load(e.HERE/(env+('-high-noise' if noise!=1 else '')+'.npz')) as h:
        assert np.array_equal(h['pairs'],m['pair'])
        pair=h['pairs']; obs,pp,width=np.moveaxis(blocks,-1,0)
        s,t,a,b=pair.T
        assert np.array_equal(obs[a],obs[b]) and np.all(a//15!=b//15)
        err,margin,near=e.masks(blocks)
        assert np.all(width[a,t]==width[b,t]) and np.all(near[a,t]&near[b,t])
        assert np.all(err[a,t]*err[b,t]>0) and np.all((margin[a,t]>0)&(margin[b,t]<0))
        assert np.all(fold[a]==fold[b])
        assert np.all(h['fold']==fold[h['row']//99])
        assert (np.bincount(h['key'],h['weight'])[np.unique(h['key'])]==1.).all() or np.allclose(
            np.bincount(h['key'],h['weight'])[np.unique(h['key'])],1)
        for k in range(5):
            assert not set(seq[fold==k])&set(seq[fold!=k])
        y=e.diff(pp[h['row']//99,h['row']%99+1],pp[h['row']//99,h['row']%99])
        assert np.array_equal(y,h['outcome'])
        ls=h['logscale']; mu=h['center']; logit=h['logit']
        # Independent SciPy PDF for each nonzero response.
        pr=1/(1+np.exp(-logit))
        dd=((y[:,None]-mu)*e.D)%(2*np.pi)
        ll=stats.wrapcauchy.logpdf(dd,np.exp(-np.exp(ls[:,None])*e.D))+np.log(e.D)
        act=np.where(abs(y[:,None])>1e-6,np.log(pr[:,None])+ll,np.log1p(-pr[:,None]))
        score_err=float(abs(act-h['logp']).max())
        assert score_err<1e-8
        calc=h['base'][:,None]+np.einsum('ijk,ik->ij',h['coefs'][h['fold']],h['design'])
        replay=float(abs(calc-mu).max())
        assert replay<1e-10
        # Reproduce a full participant/fold's gate, center and scatter with saved fits.
        bg,g,X,yy,v,mm=e.features(x[:1],env,noise)
        row=h['row']; first=h['subject']==0
        inds=row[first]; fs=h['fold'][first]
        bc=h['bg_coefs'][fs,0]; gc=h['gate_coefs'][fs,0]
        nuisance_error=max(abs(np.sum(bg[inds]*bc[:,:-2],axis=1)-h['base'][first]).max(),
                           abs(bc[:,-2]+bc[:,-1]*v[inds]-ls[first]).max(),
                           abs(np.sum(g[inds]*gc,axis=1)-logit[first]).max())
        assert nuisance_error<1e-9 and np.allclose(X[inds],h['design'][first])
        # Nonzero effects on matched rows; two samples per cohort, early and late.
        errors=[]
        for j in np.linspace(0,len(a)-1,6).astype(int):
            for blocknum in (a[j],b[j]):
                block=blocks[blocknum]; k=t[j]+1
                mat=h['raw_moments'][blocknum,k]
                dense=np.array([direct(block,env,noise,k,False,False),
                                direct(block,env,noise,k,False,True),
                                direct(block,env,noise,k,True,True)])
                errors.append(np.max(abs(dense-mat)))
        dense_err=float(max(errors))
        assert dense_err<1e-8
        raw=h['raw_moments']; assert np.allclose(raw[:,0,1],raw[:,0,2])
        z=e.obs_features(blocks[:2],env,0.,noise)
        null_err=float(max(abs(z[:,:,0]-z[:,:,1]).max(),abs(z[:,:,1]-z[:,:,2]).max()))
        rep_err=float(abs(z[:,:,0]-e.rep.observer(blocks[:2],env,noise)[:,:,0]).max())
        assert null_err<1e-9 and rep_err<1e-8
        fake=blocks[:2].copy()
        fake[:,51:,0]=(fake[:,51:,0]+83)%360
        fake[:,51:,1]=(fake[:,51:,1]+23)%360
        fake[:,51:,2]=180-fake[:,51:,2]
        assert np.allclose(raw[:2,:51],e.obs_features(fake,env,noise_scale=noise)[:,:51])
        # Integral of the continuous move kernel and its 360 one-degree location bins.
        bins=np.arange(-180,180)
        bins_err=max(abs(np.exp(quantized(bins,v,np.log(w),.5)).sum()-1.)
                     for v,w in ((0.,.35),(179.98,5.),(-123.43,35.)))
        eq=np.arange(-180,180,.01)
        int_err=max(abs(.01*np.exp(e.wc(eq,v,np.log(w))[0]).sum()-1)
                    for v,w in ((0.,.35),(179.98,5.),(-123.43,35.)))
        assert bins_err<1e-10 and int_err<1e-9
        return dict(max_dense_error_deg=dense_err,neutral_replication_deg=rep_err,
                    zero_perturbation_deg=null_err,independent_logp_discrepancy=score_err,
                    centers_replayed_deg=replay,nuisance_replayed=nuisance_error,
                    probability_integral_error=float(int_err),probability_bins_error=float(bins_err),
                    matching_and_disjoint_sequence_splits=True,future_and_reset_checks=True)

if __name__=='__main__':
    out={env+('-high-noise' if noise!=1 else ''):run(env,noise) for noise in (1.,1.4) for env in e.ENV}
    (e.HERE/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
