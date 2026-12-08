"""Locked cross-environment test of past threshold-dependent likelihood weighting."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy import stats
from scipy.linalg import solve
from scipy.linalg.blas import dgemv, dsyrk

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[3] / "data"
GRID = np.arange(0, 360, 3)
ENVIRONMENTS = ("random-walk-env", "change-point-env")
SCALES = (.7, 1., 1.4)

def wrap(x):
    return (x + 180) % 360 - 180

def load(env):
    dr = DATA / env
    ids = [r["sub_id"] for r in csv.DictReader((dr / "subjects.csv").open())]
    out = np.empty((len(ids), 15, 100, 3))
    errs = []
    for i, sid in enumerate(ids):
        for b in range(15):
            f, = (dr / ("sub-" + sid)).glob(f"*_block-{b+1}.json")
            rec = json.loads(f.read_text())
            assert rec["subjectId"] == sid and rec["blockIdx"] == b
            assert rec["trialIdx"] == list(range(100))
            obs, pad, width = (np.array(rec[k]) for k in ("obs", "betloc", "betwid"))
            assert np.all(np.isclose(width, 60) | np.isclose(width, 120))
            narrow = np.isclose(width, 60)
            hit = np.abs(wrap(obs-pad)) <= width/2
            errs.append(110 + np.where(hit, np.where(narrow, 10, 5), -10).sum() - rec["score"])
            out[i,b] = np.stack((obs, pad, np.rint(width)), axis=-1)
    assert len(set(ids)) == 30 and np.isfinite(out).all() and not any(errs)
    return ids, out, {"blocks": len(errs), "starting_points_per_block": 110, "reward_mismatches": int(np.count_nonzero(errs)), "max_point_discrepancy": int(max(abs(np.array(errs))))}

def edge(x):
    obs, pad, width = x.T if x.ndim == 2 else np.moveaxis(x, -1, 0)
    e = wrap(obs-pad)
    ratio = abs(e)/(width/2)
    w = np.maximum(1-abs(ratio-1)/.25, 0)
    signed_step = (ratio > 1).astype(float)-.5
    cue = w * signed_step * np.where(width == 60, 1., .75)
    return e, ratio, w, cue

def observer(data, env, scale, beta=0.):
    """Returns moment and derivatives (current only, recurrent), without future input."""
    n, t, _ = data.shape
    _, _, _, cue = edge(data)
    state = np.full((n,2,len(GRID)), 1/(2*len(GRID)))
    tangent = np.zeros_like(state)
    phase = np.exp(1j*np.deg2rad(GRID))
    walk = np.exp(-.5*(wrap(GRID)/15)**2)
    kernel = np.fft.rfft(walk/walk.sum())
    sd = np.array([10.,30.])[None,:,None]*scale
    result = np.empty((n,t,3))
    def advance(z):
        nxt = z*(15/16) + z[:,::-1,:]/16
        if env == "change-point-env":
            return nxt*(15/16)+nxt.mean(axis=2, keepdims=True)/16
        return np.fft.irfft(np.fft.rfft(nxt,axis=2)*kernel,n=len(GRID),axis=2)
    for j in range(t):
        delta = wrap(GRID[None,None,:]-data[:,j,0,None,None])
        # Normalized density over the noise states; include the two neighboring wraps.
        normal = sum(np.exp(-.5*((delta+k)/sd)**2) for k in (0.,-360.,360.))/sd
        logl = np.log(np.maximum(normal, 1e-290))
        dz = logl*cue[:,j,None,None]
        tilted = np.exp(logl+beta*dz)
        post = state*tilted
        z = post.sum(axis=(1,2),keepdims=True)
        post /= z
        imm = post * (dz - (post*dz).sum(axis=(1,2),keepdims=True))
        old = tangent*tilted/z
        total = imm + old - post*old.sum(axis=(1,2),keepdims=True)
        project = (phase[None,:]*np.exp(-1j*np.deg2rad(data[:,j,1,None]))).imag
        for k, a in enumerate((post, imm, total)):
            result[:,j,k] = (a.sum(axis=1)*project).sum(axis=1)*180/np.pi
        state = advance(post)
        tangent = advance(total)
    return result

def lag(x):
    return np.concatenate((np.zeros_like(x[:,:1]),x[:,:-1]),axis=1)

def history(x):
    older = np.zeros_like(x)
    for j in range(1, x.shape[1]):
        older[:,j] = x[:,j-1] + .5*older[:,j-1]
    return older

def features(x, moments):
    obs,pad,width = np.moveaxis(x,-1,0)
    err,r,w,cue = edge(x)
    narrow = (width == 60).astype(float)
    signed = np.sign(err)
    movement = wrap(np.roll(pad,-1,axis=1)-pad)
    prev = lag(movement)
    prev_beam = wrap(obs-lag(obs))
    prev_beam[:,0] = 0.
    reg = lambda v: np.clip(v/30,-3,3)
    th = np.clip((r-1)/.2,-.5,.5)
    ones = np.ones_like(err)
    smooth = []
    for group in (narrow,1.-narrow):
        for cov in (signed*w, signed*w*th):
            smooth += [group*cov, history(group*cov)]
    signed_cue = signed*cue
    q, immediate, total = np.moveaxis(moments,-1,0)
    cols = [ones,q/10,reg(err),np.tanh(err/10),narrow*reg(err),reg(prev),np.sign(prev),
            reg(prev_beam),reg(lag(err)),history(reg(err)),reg(prev)*(narrow-lag(narrow)),*smooth,
            signed_cue,history(signed_cue),immediate/10,history(immediate/10)]
    width_change = abs(narrow-lag(narrow))
    width_change[:,0] = 0.
    move_cols = [ones,abs(q)/10,abs(reg(err)),np.tanh(abs(err)/10),narrow,
                 (r>1).astype(float),w,(abs(prev)>1e-6).astype(float),abs(reg(prev)),
                 abs(reg(prev_beam)),width_change]
    old_edge = abs(lag(r)-1)<=.1
    discord = signed * lag(signed) < 0
    return (np.stack(cols,axis=-1)[:,:-1],np.stack(move_cols,axis=-1)[:,:-1],
            (total-immediate)[:,:-1,None]/10, movement[:,:-1], old_edge[:,:-1],discord[:,:-1])

def pred(x, b):
    if x.ndim == 2:
        return dgemv(1., x, b)
    return np.einsum("...k,k->...",x,b)

def logp(y,z):
    return -np.logaddexp(0, (1-2*y)*z)

def fit(X,y):
    d = X.shape[-1]
    precision = np.full(d,.25)
    precision[0] = .04
    beta = np.zeros(d)
    def obj(b):
        return logp(y,pred(X,b)).sum()-.5*np.dot(precision*b,b)
    for it in range(40):
        p = expit(pred(X,beta))
        grad = dgemv(1.,X,y-p,trans=1)-precision*beta
        if np.abs(grad).max() < 1e-6: break
        weighted = np.sqrt(p*(1-p))[:,None]*X
        h = dsyrk(1., weighted, trans=1, lower=1)
        h.flat[::d+1] += precision
        step = solve(h,grad,assume_a="pos",lower=True)
        alpha = 1.
        start = obj(beta)
        while alpha > 1e-8 and obj(beta+alpha*step) < start-1e-10: alpha *= .5
        beta += alpha*step
    assert np.isfinite(beta).all() and np.abs(grad).max() < 2e-5
    return beta

def design(x,env):
    blocks = x.reshape(-1,100,3)
    result=[]
    for scale in SCALES:
        # Batching controls memory without sharing states between blocks.
        m = np.concatenate([observer(p,env,scale) for p in np.array_split(blocks, 6)])
        f = features(blocks,m)
        result.append(tuple(a.reshape((len(x),15)+a.shape[1:]) for a in f))
    return result

def paired(x):
    x = np.asarray(x)
    sem = stats.sem(x)
    interval = stats.t.ppf(.975,len(x)-1)*sem
    return dict(mean=float(x.mean()), ci95=[float(x.mean()-interval),float(x.mean()+interval)],
                p=float(stats.ttest_1samp(x,0).pvalue), improved=int((x>0).sum()), participants=len(x))

def analyze(D, ids):
    out = np.empty((30,15,99,2))
    coefs = np.empty((30,5))
    choice = np.empty((30,5),int)
    for i in range(len(ids)):
        for f in range(5):
            train = np.arange(15)%5 != f
            best = -np.inf
            for k, data in enumerate(D):
                X,M,Z,Y,*_ = (a[i] for a in data)
                ismove = abs(Y)>1e-6
                signed = ismove & (np.abs(abs(Y)-180)>1e-6)
                t = train[:,None] & signed
                direction = (Y>0).astype(float)
                b = fit(X[t],direction[t])
                u = fit(M[train].reshape(-1,M.shape[-1]),ismove[train].flatten().astype(float))
                ll = logp(direction[t],pred(X[t],b)).sum()+logp(ismove[train],pred(M[train],u)).sum()
                if ll > best:
                    best = ll
                    save = (k,b,u)
            k,b,u = save
            X,M,Z,Y,*_ = (a[i] for a in D[k])
            ismove = abs(Y)>1e-6
            signed = ismove & (np.abs(abs(Y)-180)>1e-6)
            d = (Y>0).astype(float)
            t = train[:,None] & signed
            A = np.concatenate((X,Z),axis=-1)
            b1 = fit(A[t],d[t])
            m = logp(ismove[~train], pred(M[~train],u))
            out[i,~train,:,0] = m + logp(d[~train],pred(X[~train],b)) * signed[~train]
            out[i,~train,:,1] = m + logp(d[~train],pred(A[~train],b1)) * signed[~train]
            coefs[i,f] = b1[-1]
            choice[i,f] = k
    delta = out[:,:,:,1]-out[:,:,:,0]
    _,_,_,y,near,discord = D[0]
    moved = (abs(y)>1e-6)&(np.abs(abs(y)-180)>1e-6)
    summaries = {}
    for name, mask in dict(all=np.ones_like(moved), signed_motion=moved, previous_near_edge=near,
                            previous_near_edge_and_discord=near&discord).items():
        n = mask.sum(axis=(1,2))
        vals = (delta*mask).sum(axis=(1,2))/np.maximum(n,1)
        summaries[name] = dict(**paired(vals[n>0]), n=int(n.sum()))
    return dict(summary=summaries,fold_mean_coef=paired(coefs.mean(axis=1)),scale_counts=np.bincount(choice.flatten(),minlength=3).tolist(),
                mean_nll=(-out.mean(axis=(0,1,2))).tolist(),fold_coef=coefs.tolist(),participant_gains=delta.mean(axis=(1,2)).tolist()), out, choice

def simulate(D):
    """Conditional-design simulation with observed signed-movement trials, null and planted slope."""
    rng=np.random.default_rng(280213)
    X,_,Z,Y,*_ = D[1]
    movement=(abs(Y)>1e-6)&(np.abs(abs(Y)-180)>1e-6)
    records={}
    for theta in (0.,4.):
        slopes=[]
        gains=[]
        for i in range(30):
            m=movement[i]
            x=X[i][m]
            z=Z[i][m]
            a=np.column_stack((x,z))
            weights=fit(x,(Y[i][m]>0).astype(float))
            sampled=(rng.random(len(x))<expit(pred(x,weights)+theta*z[:,0])).astype(float)
            fold=np.broadcast_to(np.arange(15)[:,None]%5,Y[i].shape)[m]
            gs=[]
            bs=[]
            for k in range(5):
                t=fold!=k
                b0=fit(x[t],sampled[t])
                b1=fit(a[t],sampled[t])
                gs.append((logp(sampled[~t],pred(a[~t],b1))-logp(sampled[~t],pred(x[~t],b0))).sum())
                bs.append(b1[-1])
            slopes.append(np.mean(bs))
            gains.append(sum(gs)/1485)
        records[str(theta)]={"coef":paired(slopes),"score":paired(gains)}
    return records

def checks(data,env):
    x=data[:1,:2].reshape(-1,100,3)
    m=observer(x,env,1)
    eps=1e-4
    fd=(observer(x,env,1,eps)[:,:,0]-observer(x,env,1,-eps)[:,:,0])/(2*eps)
    err=abs(fd-m[:,:,2]).max()
    assert err<2e-5 and np.allclose(m[:,0,1],m[:,0,2])
    xp=x.copy()
    xp[:,50:,0]=(xp[:,50:,0]+107)%360
    assert np.array_equal(observer(xp,env,1)[:,:50],m[:,:50])
    assert np.array_equal(observer(x[:1],env,1)[0],m[0])
    return {"max_abs_finite_difference_deg":float(err),"prefix_and_block_reset":True}

def main():
    ids_by_env={}
    for env in ENVIRONMENTS:
        ids,data,integrity=load(env)
        ids_by_env[env]=set(ids)
        validation=checks(data,env)
        D=design(data,env)
        result,held,choices=analyze(D,ids)
        result.update(integrity=integrity,checks=validation,synthetic=simulate(D),ids=ids)
        (ROOT/(env+".json")).write_text(json.dumps(result,indent=2)+"\n")
        np.savez_compressed(ROOT/(env+".npz"),ids=ids,held_logp=held,scale_choices=choices)
        print(env, json.dumps({k:result[k] for k in ("summary","fold_mean_coef","synthetic","integrity","checks")}),flush=True)
    overlap=sorted(set.intersection(*ids_by_env.values()))
    (ROOT/"cohort_check.json").write_text(json.dumps({"shared_ids":overlap,"n_per_cohort":30},indent=2)+"\n")
if __name__=="__main__":
    main()
