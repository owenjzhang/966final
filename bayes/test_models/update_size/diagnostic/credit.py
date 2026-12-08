"""One-step smoothing for credit assigned to the previous source position."""
import numpy as np

GRID = np.arange(360.)
SD = np.array([10.,30.])
HAZARD = 1/16


def circ(a,b):
    return (a-b+180.)%360.-180.


def supported(projected, distance, sign):
    """Latent source gives the same strictly same-arc verdict as the beam."""
    return (((sign>0)&(projected>1e-9)&(projected<distance-1e-9)) |
            ((sign<0)&(projected>distance+1e-9)&(projected<180.-1e-9)))


def probabilities(obs,paddle,g,direct=False):
    """q[j] concerns source j-2 and uses observations only through j-1."""
    blocks,n=obs.shape
    q=np.zeros((blocks,n-1))
    prior=np.full((blocks,2,360),1./720)
    kernel=np.exp(-.5*(circ(GRID,0.)/15.)**2)
    kernel/=kernel.sum()
    spectrum=np.fft.rfft(kernel)
    matrix=kernel[((GRID[:,None]-GRID).astype(int))%360] if direct else None
    def diffuse(v):
        if direct:
            with np.errstate(all="ignore"):
                return v @ matrix
        out=np.fft.irfft(np.fft.rfft(v,axis=-1)*spectrum,n=360,axis=-1)
        return np.maximum(0,out)
    def switch(v):
        return (1-HAZARD)*v+HAZARD*v[:,::-1,:]
    last_post=None
    for t in range(n-2):
        z=circ(obs[:,t,None,None],GRID)/SD[None,:,None]
        like=np.exp(-.5*z*z)/SD[None,:,None]
        if t:
            post_old=last_post*switch(diffuse(like))
            post_old/=post_old.sum((1,2),keepdims=True)
            d=g["prior_move"][:,t+1,None]
            sign=g["sign"][:,t+1,None]
            direction=np.sign(d)*circ(GRID,paddle[:,t-1,None])
            category=supported(direction,abs(d),sign)
            q[:,t+1]=(post_old.sum(1)*category).sum(1)
        current=prior*like
        last_post=current/current.sum((1,2),keepdims=True)
        prior=switch(diffuse(last_post))
    assert np.isfinite(q).all() and np.all((q>=0)&(q<1+1e-12))
    return np.clip(q,0,1)


def hidden_check(hidden,paddle,g):
    """For verification only. Hidden states are not inputs to probabilities()."""
    sign=g["sign"][:,2:]
    d=g["prior_move"][:,2:]
    old_center=paddle[:,:-3]
    old_source=hidden[:,:-3]
    assert old_source.shape==d.shape
    correct=np.zeros_like(g["sign"],dtype=bool)
    correct[:,2:]=supported(np.sign(d)*circ(old_source,old_center),abs(d),sign)
    return correct
