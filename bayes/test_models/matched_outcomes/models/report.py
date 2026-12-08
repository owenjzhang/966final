"""Crossed design summaries and calibrated response recovery."""
import evaluate as e
import json
import numpy as np
from scipy.special import expit
from scipy import stats

def avg(x,w):
    return np.average(x,weights=w,axis=0)

def intervals(val,w,ids,seq,n=10000):
    """Matched-row bootstrap of fixed predictions, clustered by participant and sequence.

    Product multinomial counts weight the row's participant and whole beam path.
    Cluster-only intervals inspect each variance source separately.
    """
    rng=np.random.default_rng(402105)
    ids=np.unique(ids,return_inverse=True)[1]
    seq=np.unique(seq,return_inverse=True)[1]
    nr,ns=ids.max()+1,seq.max()+1
    def table(y):
        return np.bincount(ids*ns+seq,weights=w*y,minlength=nr*ns).reshape(nr,ns)
    exposure=table(np.ones(len(w))); total=table(val)
    A=rng.multinomial(nr,np.full(nr,1/nr),n)
    B=rng.multinomial(ns,np.full(ns,1/ns),n)
    def ratio(a,b):
        return np.einsum('ki,ij,kj->k',a,total,b)/np.einsum('ki,ij,kj->k',a,exposure,b)
    out={}
    for name,a,b in (('crossed',A,B),('people',A,np.ones_like(B)),('sequences',np.ones_like(A),B)):
        arr=ratio(a,b)
        out[name]=np.quantile(arr,[.025,.975]).tolist()
    return dict(mean=float(avg(val,w)),**out)

def pair_interval(delta,h,n=10000):
    # Product of resampled counts of both participants and the whole stimulus
    # path. Preserves each pair mean and the original within-event weights.
    rng=np.random.default_rng(974011)
    si=h['subject'].reshape(-1,2)
    seq=np.unique(h['seq'][::2],return_inverse=True)[1]
    w=h['weight'][::2]*2
    people=int(si.max()+1); paths=int(seq.max()+1)
    value=delta.reshape(-1,2).mean(axis=1)
    estimates=[]
    for _ in range(n//100):
        a=rng.multinomial(people,np.full(people,1/people),100)
        b=rng.multinomial(paths,np.full(paths,1/paths),100)
        weight=a[:,si[:,0]]*a[:,si[:,1]]*b[:,seq]*w
        estimates.extend(np.sum(weight*value,axis=1)/weight.sum(axis=1))
    return np.quantile(estimates,[.025,.975]).tolist()

def quantized(y,mu,ls,gate):
    # CDF of the wrapped Cauchy, continuously extended from [−π, π].
    def F(d):
        ang=e.diff(d,0)*e.D
        local=np.arctan2(np.tan(ang/2),np.tanh(np.exp(ls)*e.D/2))/np.pi
        return local+np.floor((d+180)/360)
    center=np.floor(y+.5)
    p=expit(gate)
    return np.log((center==0)*(1-p) + p*(F(center+.5-mu)-F(center-.5-mu)))

def summary(h):
    y=h['outcome']; mu=h['center']; w=h['weight']; p=expit(h['logit']); ls=h['logscale']
    seq=h['seq']; sid=h['subject']; f=h['fold']; score=h['logp']
    ci=lambda v,ww=w:intervals(v,ww,sid,seq)
    move=abs(y)>1e-6
    src=h['pairs']; delta=score[:,1]-score[:,0]
    phi=np.angle((1-p[:,None])+p[:,None]*np.exp(-np.exp(ls[:,None])*e.D+1j*mu*e.D))/e.D
    score2=quantized(y[:,None],mu,ls[:,None],h['logit'][:,None])
    comp=h['coefs'][f,1,-1]*h['design'][:,-1]
    direction=h['old_side']
    dcenter=e.diff(mu[:,1],mu[:,0])
    pairw=w[::2]*2
    axis=direction[::2]
    assert np.all(axis==direction[1::2])
    res=dict(strata=len(set(h['key'])),pairs=len(src),unique_responses=len(set(h['row'])),sequences=len(set(seq)),
             people=len(set(sid)),fold_strata=[len(set(h['key'][f==k])) for k in range(5)],
             move_rate=avg(move,w),predicted_move_rate=avg(p,w),mean_scale_degrees=avg(np.exp(ls),w),
             loss=(-avg(score,w)).tolist(),gain=ci(delta),conditional_move_gain=ci(delta,w*move),
             one_degree_binned_loss=(-avg(score2,w)).tolist(),binned_gain=ci(score2[:,1]-score2[:,0]),
             mean_abs_error_expected_direction=avg(abs(e.diff(y[:,None],phi)),w).tolist(),
             subscores_by_focal_outcome={key:avg(delta[ix],w[ix]) for key,ix in [('miss',slice(0,None,2)),('catch',slice(1,None,2))]},
             folds_stored_coefficients=h['coefs'][:,1,-1].tolist(),
             weighted_stored_coefficient=avg(h['coefs'][f,1,-1],w),
             mean_absolute_stored_component_deg=avg(abs(comp),w),
             mean_absolute_net_moving_center_change_deg=avg(abs(dcenter),w),
             mean_abs_allchoice_direction_change_deg=avg(abs(e.diff(phi[:,1],phi[:,0])),w),
             stored_miss_minus_catch_deg=avg(axis*(comp[::2]-comp[1::2]),pairw),
             net_miss_minus_catch_deg=avg(axis*(dcenter[::2]-dcenter[1::2]),pairw),
             raw_mean_abs_focal_sensitivity_deg=avg(abs(h['design'][:,-1]),w),
             gate_brier=avg((p-move)**2,w),counts_unique=dict(moved=int(np.count_nonzero(move[np.unique(h['row'],return_index=True)[1]]))),
             positive_person_mean=int(sum(avg(delta[sid==i],w[sid==i])>0 for i in np.unique(sid))))
    res['gain_paired_inclusion_ci95']=pair_interval(delta,h)
    res['moving_interval_coverage']={}
    for level in (.5,.9):
        half=2*np.arctan(np.tanh(np.exp(ls)*e.D/2)*np.tan(np.pi*level/2))/e.D
        covered=abs(e.diff(y[:,None],mu))<=half[:,None]
        res['moving_interval_coverage'][str(level)]=avg(covered,w*move).tolist()
    res['gate_calibration_by_probability_quartile']=[]
    for ix in np.array_split(np.argsort(p),4):
        res['gate_calibration_by_probability_quartile'].append([float(avg(p[ix],w[ix])),float(avg(move[ix],w[ix]))])
    # How much of the extra predictor can the motor covariates mimic, without using behavior?
    X=h['design']; z=X[:,-1]; pred=np.zeros(len(z))
    for k in range(5):
        train=f!=k; test=~train; sw=np.sqrt(w[train])
        co=np.linalg.lstsq(X[train,:-1]*sw[:,None],z[train]*sw,rcond=None)[0]
        pred[test]=e.mat(X[test,:-1],co)
    res['heldout_motor_r2_for_stored_signal']=float(1-avg((z-pred)**2,w)/avg((z-avg(z,w))**2,w))
    return res

def recovery(h, runs=120):
    # Draw one outcome per observed member. Copies of a member keep its value.
    rng=np.random.default_rng(970428)
    _,ix,inv=np.unique(h['row'],return_index=True,return_inverse=True)
    X=h['design']; w=h['weight']; f=h['fold']; ls=h['logscale']; b=h['base']; gate=h['logit']
    # Matched motor fit and background for generating data are out-of-fold.
    motor_mu=h['center'][:,0]
    ans={}
    for true in (0.,1.,3.):
        slopes=[]; gains=[]
        for j in range(runs):
            moved=rng.random(len(ix))<expit(gate[ix])
            # Ratio transform of a standard Cauchy is a wrapped Cauchy draw.
            rot=2*np.arctan(np.tanh(np.exp(ls[ix])*e.D/2)*rng.standard_cauchy(len(ix)))/e.D
            y=np.where(moved,e.diff(motor_mu[ix]+true*X[ix,-1]+rot,0),0.)[inv]
            score=np.empty((len(w),2)); slope=np.empty(len(w))
            for k in range(5):
                test=f==k; train=(~test)&(abs(y)>1e-6)
                for arm,n in enumerate((X.shape[1]-1,X.shape[1])):
                    beta=e.fitext(X[train,:n],y[train],b[train],ls[train],w[train])
                    mu=b[test]+e.mat(X[test,:n],beta)
                    score[test,arm]=e.predict(y[test],mu,ls[test],gate[test])
                    if arm:slope[test]=beta[-1]
            slopes.append(avg(slope,w)); gains.append(avg(score[:,1]-score[:,0],w))
        def desc(z):
            return dict(mean=float(np.mean(z)),median=float(np.median(z)),
                        q025_q975=np.quantile(z,[.025,.975]).tolist(),fraction_positive=float(np.mean(np.array(z)>0)))
        ans[str(true)]=dict(runs=runs,slope=desc(slopes),heldout_gain=desc(gains))
    return ans

if __name__=='__main__':
    out={}
    for suffix in ('','-high-noise'):
        for env in e.ENV:
            name=env+suffix
            with np.load(e.HERE/(name+'.npz')) as h:
                out[name]=summary(h)
                print(name,json.dumps(out[name]),flush=True)
    (e.HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    out={}
    for env in e.ENV:
        with np.load(e.HERE/(env+'.npz')) as h:
            out[env]=recovery(h)
            print(env,'conditional recovery',out[env],flush=True)
    (e.HERE/'recovery.json').write_text(json.dumps(out,indent=2)+'\n')
