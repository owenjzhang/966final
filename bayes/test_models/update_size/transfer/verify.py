"""Independent dense reward grid, timing and normalized held-out replay for the transfer."""
import run as r
import json
import numpy as np
from functools import lru_cache
from scipy.special import ndtr
from scipy.stats import vonmises
from scipy.integrate import simpson
from scipy.special import erf,i0e,i1e
from scipy.optimize import brentq

def geometry_independent(obs,pad,w):
    out=np.zeros((len(obs),99),np.int8)
    for b in range(len(obs)):
        for j in range(1,99):
            t=j-1
            wrap=lambda v:(v+180)%360-180
            miss=abs(wrap(obs[b,t]-pad[b,t]))>=w[b,t]/2
            if not miss: continue
            out[b,j]=1
            if t==0: continue
            d,u=(wrap(v-pad[b,t-1]) for v in (pad[b,t],obs[b,t]))
            if d*u<=0 or min(abs(d),abs(u))<=1e-9 or max(abs(d),abs(u))>=180-1e-9: continue
            if abs(abs(d)-abs(u))<=1e-9: continue
            out[b,j]=2 if abs(d)>abs(u) else 3
    return out
@lru_cache(None)
def payoff(sd):
    angle=(np.arange(3600)/10+180)%360-180
    out=[]
    for w,points in [(60,10),(120,5)]:
        lo=angle-w/2;hi=angle+w/2
        p=ndtr(hi/sd)-ndtr(lo/sd)
        left=(lo< -180); right=(hi>180)
        p[left]=(ndtr(hi[left]/sd)-ndtr(-180/sd))+(ndtr(180/sd)-ndtr((lo[left]+360)/sd))
        p[right]=(ndtr((hi[right]-360)/sd)-ndtr(-180/sd))+(ndtr(180/sd)-ndtr(lo[right]/sd))
        out.append((points+10)*p-10)
    return np.fft.rfft(out,axis=1)
def dense(obs,cat,sd,coef,imm):
    h,g,z=coef
    q=2**np.array([0.,h,g+z,g-z])
    retained=2**np.array([0.,h,g,g]) if imm else q
    prior=np.full(360,1/360)
    result=[]
    for x,c in zip(obs,cat):
        e=(x-np.arange(360)+180)%360-180
        ll=-.5*(e/sd)**2
        def future(beta):
            posterior=prior*np.exp(beta*(ll-ll.max()))
            posterior/=posterior.sum()
            return (15/16)*posterior+1/(360*16)
        pred=future(q[c])
        fine=np.zeros(3600);fine[::10]=pred
        ev=np.fft.irfft(payoff(sd)*np.fft.rfft(fine),n=3600,axis=-1)
        result.append(ev.T.argmax()//2/10)
        prior=future(retained[c])
        assert abs(prior.sum()-1)<1e-12 and min(prior)>=1/(360*16)
    return np.array(result)

def replay(stage):
    result=json.loads((r.HERE/(stage+"_results.json")).read_text())
    ids,data,_=r.load("change-point-env")
    arrays=np.load(r.HERE/(stage+"_heldout.npz"))
    worst=0.;max_aim=0.;max_integral=0.;n=0
    seen_examples=[]
    for i in range(30):
        obs,pad,width=np.moveaxis(data[i],-1,0)
        cat=geometry_independent(obs,pad,width)
        assert np.array_equal(cat,r.category(obs,pad,width))
        for f in range(5):
            fold=r.ARCHIVE[i]["folds"][f]
            b=np.array(fold["test_blocks"])
            sd=fold["orthodox_sd"];sigma,lapse,ms=fold["decoder"]
            k=brentq(lambda v:i1e(v)/i0e(v)-np.exp(-.5*np.deg2rad(ms)**2),.001,20000.)
            err=np.abs((obs[b,:-1]-pad[b,:-1]+180)%360-180)
            pp=(1-lapse)*erf(err/(np.sqrt(2)*sigma))/erf(180/(np.sqrt(2)*sigma))
            for arm,rec in result["folds"][i][f].items():
                coef=tuple(rec[v] for v in ("h","g","z"))
                imm=arm.startswith("immediate")
                aim=r.trajectory(obs[b,:-1],cat[b],sd,*[int(v*4) for v in coef],transient=imm)
                if i==0 and f==0:
                    d=dense(obs[b[0],:30],cat[b[0],:30],sd,coef,imm)
                    max_aim=max(max_aim,float(np.max(np.abs((d-aim[0,:30]+180)%360-180))))
                    ang=np.linspace(0,2*np.pi,36001)
                    prob=pp[0,8]
                    density=(1-prob)*vonmises.pdf(ang,3283.,loc=np.deg2rad(pad[b[0],8]))+prob*vonmises.pdf(ang,k,loc=np.deg2rad(aim[0,8]))
                    max_integral=max(max_integral,abs(simpson(density,x=ang)-1.))
                with np.errstate(divide="ignore"):
                    t1=np.log1p(-pp)+vonmises.logpdf(np.deg2rad(pad[b,1:]-pad[b,:-1]),3283.)
                    t2=np.log(pp)+vonmises.logpdf(np.deg2rad(pad[b,1:]-aim),k)
                l=np.logaddexp(t1,t2)+np.log(np.pi/180.)
                worst=max(worst,float(np.max(abs(arrays[arm][i,b]-l))))
                n+=l.size
    obs=np.array([[350,30,110,50,80],[10,90,110,50,80.]])
    pad=np.array([[350,70,65,10,80],[10,40,45,10,80.]])
    cat=r.category(obs,pad,np.full_like(obs,60))
    assert cat[0,2]==2 and cat[1,2]==3 and not np.any(cat[:,:2]>=2)
    changed=obs.copy();changed[:,2:]+=75
    assert np.array_equal(r.category(changed,pad,np.full_like(obs,60))[:,:3],cat[:,:3])
    neutral=r.trajectory(obs[:,:4],cat,22,0,0,0)
    model=r.trajectory(obs[:,:4],cat,22,0,0,4)
    assert np.allclose(model[:,:2],neutral[:,:2]) and np.all(abs(model[:,2]-neutral[:,2])>.05)
    for i in range(2):
        seen_examples.append(dict(previous_paddle=pad[i,0],current_paddle=pad[i,1],current_beam=obs[i,1],next_beam=obs[i,2],category=int(cat[i,2]),beta=[2,.5][i],ordinary_next_target=neutral[i,2],weighted_next_target=model[i,2]))
    assert worst<1e-8 and max_aim<1e-8 and max_integral<1e-8
    return dict(n_replayed=n,max_abs_density_error=worst,max_target_difference_dense_grid_deg=max_aim,max_density_normalization_error=max_integral,all_44550_geometry_codes_verified=True,worked_sequences=seen_examples)
if __name__=="__main__":
    import sys
    stage=sys.argv[1]
    out=replay(stage)
    (r.HERE/(stage+"_checks.json")).write_text(json.dumps(out,indent=2)+"\n")
    print(out)
