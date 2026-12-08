"""Fit and score signed lag kernels holding the current observation and recent actions fixed."""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
for key in ("TMPDIR", "TMP", "TEMP", "CLANG_MODULE_CACHE_PATH", "XDG_CACHE_HOME"):
    os.environ[key] = str(WORK)
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import json
from functools import cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, i0e, i1e, logsumexp
from scipy.stats import ttest_1samp, t
BAYES = HERE.parents[2]
sys.path.insert(0, str(BAYES))
from core import engine, rule
from models.tolerance_zone import evaluate as tolerance
engine.BUILD_DIR = WORK
engine.N_THREADS = 1

RAD = np.pi / 180
ARMS = ("null", "positive", "signed", "persistent", "velocity")
def lag(x, n=1, fill=0.):
    out = np.full_like(x, fill)
    out[:, n:] = x[:, :-n]
    return out

def circ(x,y):
    return engine.circ_diff(x,y)

def baseline(theta, gate, state, beam, move, half):
    """Archive response mixture with exact positive-lag information removed."""
    inside = np.clip(beam, -half,half)
    plan = theta[5]*inside + theta[6]*(beam-inside) + theta[7]*state*inside
    mu = np.sign(plan)*np.hypot(plan,np.exp(theta[8]))
    var = np.exp(2*(theta[9] + theta[12]*np.log1p(abs(mu)/15)))
    kg = 3283/(1+var)
    kw = 3283/(1+var*np.exp(2*theta[10]))
    kc = np.full_like(mu,3283/(1+np.exp(2*theta[14])))
    ks = np.full_like(mu,3283)
    pm = expit(np.clip(np.einsum("...i,i->...",gate,theta[:5]),-rule.LOGIT_CLIP,rule.LOGIT_CLIP))
    share = expit(theta[11])
    copy = 0. if theta[13] <= -25 else expit(theta[13])
    masses = np.stack((1-pm, pm*(1-copy)*(1-share), pm*(1-copy)*share, pm*copy),axis=-1)
    kap = np.stack((ks,kg,kw,kc),axis=-1)
    centers = np.stack((np.zeros_like(mu),mu,mu,beam),axis=-1)
    with np.errstate(divide="ignore"):
        norm = np.log(masses)-np.log(360*i0e(kap))
    terms = norm+kap*(np.cos((move[...,None]-centers)*RAD)-1.)
    static = np.logaddexp(terms[...,0],terms[...,3])
    # Columns cached once to fit only the ordinary centers.
    den = np.stack((static,norm[...,1],norm[...,2],kg,kw,(move-mu)*RAD),axis=-1)
    return den, centers, kap, masses

def score(theta, x, den, gradient=False):
    static, n1,n2,k1,k2,err = den.T
    angle = err-np.einsum("ij,j->i",x,theta)*RAD
    dif = np.cos(angle)-1.
    l1, l2 = n1+k1*dif, n2+k2*dif
    total = np.logaddexp(static,np.logaddexp(l1,l2))
    if not gradient:
        return total
    g = (np.exp(l1-total)*k1+np.exp(l2-total)*k2)*np.sin(angle)*RAD
    return -total.mean(), -np.einsum("i,ij->j",g,x)/len(x)

def fit(x, den, bounds, seeds):
    best = None
    for seed in seeds:
        op = minimize(score, seed, args=(x,den,True),jac=True,method="L-BFGS-B",bounds=bounds,
                      options=dict(ftol=1e-12,gtol=3e-7,maxiter=130))
        if best is None or op.fun < best[0]:
            best = (float(op.fun),op.x)
    return best

def summarize(x):
    x = np.asarray(x)
    m = x.mean()
    h = t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=float(m),ci95=[float(m-h),float(m+h)],improved=int((x>1e-10).sum()),
                worse=int((x< -1e-10).sum()),ties=int((abs(x)<=1e-10).sum()),
                p=float(ttest_1samp(x,0).pvalue) if x.std()>0 else None,n=len(x))

def subject(s, data, trials, gates, recent, archive):
    move = trials.move[s]
    beam = trials.error[s]
    pad = data.paddle[s,:,:-1]
    obs = data.obs[s,:,:-1]
    mot1,mot2 = lag(move),lag(move,2)
    old = circ(lag(obs),obs)
    old[:,0] = 0.
    vel = {}
    for rho in (0.,.5,.8):
        a = np.zeros_like(old)
        for j in range(1,a.shape[1]):
            a[:,j] = rho*a[:,j-1]-(1-rho)*old[:,j]
        vel[rho] = a
    before = lag(old)
    state = lag(recent[s],1,rule.NEUTRAL_FRACTION)-rule.NEUTRAL_FRACTION
    @cache
    def ancient(sd):
        ideal = np.stack([engine.ideal_locations(o,h,engine.constant_noise(sd))
                          for o,h in zip(data.obs[s],data.hit[s])])
        base = circ(lag(ideal[:,:-1],2),obs)
        base[:,:2]=0.
        return base
    saved = {name:np.empty_like(move) for name in (*ARMS,*("pred_"+a for a in ARMS))}
    saved["observed"] = -np.sign(old)*np.sin((move-beam)*RAD)
    saved["old"] = old
    saved["previous_old"] = before
    saved["motor"] = mot1
    reports = []
    for f,fold in enumerate(archive["folds"]):
        test = np.arange(len(move))%5==f
        assert np.array_equal(np.flatnonzero(test),fold["test_blocks"])
        th = np.array(fold["models"]["beam"]["theta"])
        den,centers,kap,masses = baseline(th,gates[s],state,beam,move,trials.half[s])
        train_den = den[~test].reshape(-1,6)
        best = {}
        for sd in dict.fromkeys([fold["noise_sd"],10.,40.]):
            common = [beam,ancient(sd),mot1,mot2]
            def design(extra):
                return np.stack([*common,extra],axis=-1)
            def estimate(arm,extra,bound,seeds,rho=None):
                arr = design(extra)
                ll,par = fit(arr[~test].reshape(-1,5),train_den,[(-1.5,1.5)]*4+[bound],seeds)
                if arm not in best or ll < best[arm][0]:
                    best[arm] = (ll,par,sd,arr,rho)
                return par
            z = np.zeros(5)
            null=estimate("null",old,(0.,0.),[z])
            positive=estimate("positive",old,(0.,1.5),[null])
            # The free parameter space is the union of the two half-spaces.
            # Preserve identical optima exactly whenever the constrained arm wins.
            neg = estimate("negative",old,(-1.5,0.),[null])
            signed = min([(score(b,design(old)[~test].reshape(-1,5),train_den,True)[0],b)
                          for b in (positive,neg)],key=lambda pair:pair[0])[1]
            best["signed"] = min(best["positive"],best["negative"],key=lambda fit:fit[0])
            persistent=estimate("persistent",old+.5*before,(-1.5,1.5),[null,signed])
            for rho,velx in vel.items():
                restored=neg.copy()
                restored[-1]=max(0.,-restored[-1])
                estimate("velocity",velx,(0.,1.5),[null,restored],rho)
        report={}
        for name in ARMS:
            loss,par,sd,arr,rho = best[name]
            xd = arr[test]
            saved[name][test] = score(par,xd.reshape(-1,5),den[test].reshape(-1,6)).reshape(3,99)
            means = centers[test].copy()
            means[...,1:3] += np.einsum("...i,i->...",xd,par)[...,None]
            pred = (masses[test]*i1e(kap[test])/i0e(kap[test])*np.sin((means-beam[test,...,None])*RAD)).sum(axis=-1)
            saved["pred_"+name][test] = -np.sign(old[test])*pred
            report[name]=dict(theta=par.tolist(),sd=sd,rho=rho,training_loss=loss)
        assert best["signed"][0]<=best["positive"][0]+1e-8
        assert best["positive"][0]<=best["null"][0]+1e-8
        reports.append(report)
    return saved,reports

def main():
    data=engine.load_data()
    trials=rule.Trials(data)
    gate=tolerance.gate(trials)[0]
    recent=trials.recent_fraction(tolerance.MEMORY)
    archive=json.loads((BAYES/"test_models/visible_target/results.json").read_text())["subjects"]
    assert data.ids==[s["subject"] for s in archive]
    vals, people={},[]
    for s in range(len(data.ids)):
        saved,report=subject(s,data,trials,gate,recent,archive[s])
        for k,v in saved.items():
            vals.setdefault(k,[]).append(v)
        people.append(dict(subject=data.ids[s],folds=report))
        print(f"Finished {s+1}/{len(data.ids)}",flush=True)
    vals={k:np.stack(v) for k,v in vals.items()}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    def paired(a,b,mask=None):
        d=vals[a]-vals[b]
        if mask is None: return summarize(d.mean(axis=(1,2)))
        return summarize([v[m].mean() for v,m in zip(d,mask) if m.any()])
    comparisons = {f"{a}_over_{b}":paired(a,b) for a,b in [
        ("signed","positive"),("signed","null"),("positive","null"),("persistent","signed"),
        ("velocity","signed"),("velocity","null")]}
    old,motor=vals["old"],vals["motor"]
    elig=abs(old)>=10
    subsets=dict(separated=elig,agrees=elig&(abs(motor)>=3)&(motor*old<0),
                 disagrees=elig&(abs(motor)>=3)&(motor*old>0),
                 cue_off=(abs(old)<5)&(abs(vals["previous_old"])>=15))
    diagnostics={}
    for name,mask in subsets.items():
        detail={}
        for k in ["observed",*("pred_"+a for a in ARMS)]:
            detail[k]=float(np.mean([v[m].mean() for v,m in zip(vals[k],mask) if m.any()]))
        diagnostics[name]=dict(n=int(mask.sum()),calibration=detail,signed_over_positive=paired("signed","positive",mask),
                               persistent_over_signed=paired("persistent","signed",mask))
    coef=np.array([[f["signed"]["theta"][-1] for f in p["folds"]] for p in people])
    coef_med=np.median(coef,axis=1)
    out=dict(subjects=people,means={a:float(-vals[a].mean()) for a in ARMS},
             comparisons=comparisons,diagnostics=diagnostics,
             signed_coefficients=dict(median=float(np.median(coef_med)),quartiles=np.quantile(coef_med,[.25,.75]).tolist(),
                                      negative_median=int((coef_med< -1e-6).sum()),negative_all_folds=int(np.all(coef< -1e-6,axis=1).sum()),
                                      positive_median=int((coef_med>1e-6).sum()),negative_folds=int((coef< -1e-6).sum())))
    (HERE/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**vals)
    print(json.dumps({k:v for k,v in out.items() if k!="subjects"},indent=1))
if __name__=="__main__":
    main()
