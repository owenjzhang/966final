"""Frozen-parent test of success-tolerance corrections to landing position."""
import os
import sys
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(PARENT.parents[1]))
import importlib.util
spec = importlib.util.spec_from_file_location("visible_target", PARENT / "evaluate.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, i0e, i1e, logsumexp
from scipy.stats import t as student

ARMS = {
    "beam": ("beam", "plain"), "beam_actual": ("beam", "actual"),
    "beam_fixed": ("beam", "fixed"), "beam_curve": ("beam", "curve"),
    "beam_width_gain": ("beam", "width_gain"), "ideal": ("ideal", "plain"),
    "ideal_actual": ("ideal", "actual"), "ideal_fixed": ("ideal", "fixed"),
    "ordinary": ("ordinary", "plain"), "ordinary_actual": ("ordinary", "actual"),
    "ordinary_fixed": ("ordinary", "fixed"),
}

def projections(r, half, average, theta, arm):
    route, term = ARMS[arm]
    beam = r[...,9]
    direction = {"beam":beam, "ideal":r[...,11], "ordinary":r[...,6:9] @ theta[5:8]}[route]
    boundary = half if term == "actual" else average
    repair = np.sign(beam) * np.maximum(abs(beam) - boundary, 0)
    second = {"plain":np.zeros_like(beam), "actual":repair, "fixed":repair,
              "curve":beam * abs(beam) / 90, "width_gain":beam * (half-average)/30}[term]
    return np.stack((direction, second), axis=-1)

def quantities(r, theta):
    components = parent.distribution(r, theta, 6)
    with np.errstate(divide="ignore"):
        lw = [np.log(q) for q, mu, k in components]
    ll = [l + parent.vm_log(r[...,0], mu, k) for l, (_, mu, k) in zip(lw, components)]
    return np.stack([r[...,0], logsumexp(ll[:3],axis=0), lw[3], np.logaddexp(ll[0],ll[3]), lw[1], lw[2]],axis=-1)

class Response:
    def __init__(self, terms, design, theta, ordinary):
        self.y,self.rest,self.alt,self.stay_copy,self.narrow,self.wide = terms.reshape(-1,6).T
        self.design = design.reshape(-1,2)
        self.theta = theta
        self.kappa = 3283/(1+np.exp(2*theta[14]))
        self.constant = np.log(360*i0e(self.kappa))
        self.ordinary = ordinary

    def score(self, x, derivative=True):
        aim = self.design[:,0]*x[0] + self.design[:,1]*x[1]
        if not self.ordinary:
            angle = np.deg2rad(self.y-aim)
            branch = self.alt + self.kappa*(np.cos(angle)-1)-self.constant
            ll = np.logaddexp(self.rest,branch)
            if not derivative:
                return ll
            d_aim = np.exp(branch-ll) * self.kappa * np.deg2rad(np.sin(angle))
        else:
            theta = self.theta
            root = np.hypot(aim,np.exp(theta[8]))
            mu = np.sign(aim)*root
            var = np.exp(2*(theta[9]+theta[12]*np.log1p(abs(mu)/15)))
            angle = np.deg2rad(self.y-mu)
            c = np.cos(angle)-1
            v = np.stack([var,var*np.exp(2*theta[10])])
            k = 3283/(1+v)
            bessel = i0e(k)
            branch = np.stack([self.narrow,self.wide])+k*c-np.log(360*bessel)
            ll = np.logaddexp(self.stay_copy,np.logaddexp(*branch))
            if not derivative:
                return ll
            d_log_sd = -2*k*v/(1+v)*(c+1-i1e(k)/bessel)
            dm = k*np.deg2rad(np.sin(angle)) + d_log_sd*theta[12]*np.sign(mu)/(15+abs(mu))
            d_aim = (np.exp(branch-ll)*dm).sum(axis=0)*abs(aim)/root
        return -ll.mean(), -np.einsum('ij,i->j',self.design,d_aim)/len(ll)

def fit(model, nested, plain):
    bounds = [(0.,1.8), (0.,0.) if plain else (-1.,1.)]
    seed = np.asarray(nested, dtype=float)
    best = (model.score(seed)[0], seed, "nested")
    guesses = [np.array([g,b]) for g in np.linspace(0,1.8,7)
               for b in ([0.] if plain else [-.8,-.4,0.,.4,.8])]
    guesses.sort(key=lambda x: -model.score(x,False).mean())
    starts = [seed]
    for guess in guesses:
        if all(np.linalg.norm(guess-z) > .3 for z in starts):
            starts.append(guess)
        if len(starts) >= 4:
            break
    for start in starts:
        opt = minimize(model.score,start,jac=True,method="L-BFGS-B",bounds=bounds,
                       options={"ftol":2e-13,"gtol":2e-7,"maxiter":100,"maxls":35})
        if opt.fun < best[0]-1e-14:
            best = (opt.fun,opt.x,str(opt.message))
    assert best[0] <= model.score(seed)[0]+1e-12
    return best

def paired(v):
    v=np.asarray(v)
    mean=float(v.mean())
    se=float(v.std(ddof=1)/np.sqrt(len(v)))
    radius=float(student.ppf(.975,len(v)-1))*se
    return dict(gain=mean,se=se,ci95=[mean-radius,mean+radius],
                better=int((v>1e-10).sum()),tied=int((abs(v)<=1e-10).sum()),
                worse=int((v < -1e-10).sum()),people=len(v))

def save(path, obj):
    path.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n")

def collect():
    data,trials,*_ = parent.inputs()
    records=json.loads((PARENT/"results.json").read_text())["subjects"]
    subjects=[]
    logs={arm:np.empty_like(trials.move) for arm in ARMS}
    parent_error=0.
    with np.load(PARENT/"heldout.npz") as ref:
        assert list(ref["subjects"]) == data.ids
        references={k:ref[k] for k in ("scaled_beam","a2","paper")}
    for s,p in enumerate(records):
        assert p["subject"] == data.ids[s]
        rows_by_sd={}
        folds=[]
        for f, pf in enumerate(p["folds"]):
            test=parent.BLOCK==f
            assert np.flatnonzero(test).tolist()==pf["test_blocks"]
            sd=pf["noise_sd"]
            if sd not in rows_by_sd:
                rows_by_sd[sd]=parent.features(s,sd)[0]
            r=rows_by_sd[sd]
            half=trials.half[s]
            half_mean=float(half[~test].mean())
            theta=np.array(pf["models"]["scaled_beam"]["theta"])
            terms=quantities(r,theta)
            fits={}
            for arm,(route,term) in ARMS.items():
                design=projections(r,half,half_mean,theta,arm)
                is_ordinary=route=="ordinary"
                train=Response(terms[~test],design[~test],theta,is_ordinary)
                valid=Response(terms[test],design[test],theta,is_ordinary)
                seed=[1 if is_ordinary or route=="ideal" else theta[15],0.]
                if term!="plain": seed=fits[route]["coefficients"]
                if arm=="beam":
                    err=np.max(abs(valid.score(seed,False).reshape(3,99)-references["scaled_beam"][s,test]))
                    parent_error=max(parent_error,err)
                best,pars,status=fit(train,seed,term=="plain")
                ll=valid.score(pars,False).reshape(3,99)
                logs[arm][s,test]=ll
                fits[arm]=dict(coefficients=pars.tolist(),train_nll=float(best),test_nll=float(-ll.mean()),status=status)
            folds.append(dict(test_blocks=pf["test_blocks"],noise_sd=sd,training_mean_halfwidth=half_mean,models=fits))
        subjects.append(dict(subject=p["subject"],folds=folds))
        print(p["subject"],flush=True)
    assert parent_error<2e-9
    logs.update(references)
    for s,rec in enumerate(subjects):
        rec["loss"]={k:float(-ll[s].mean()) for k,ll in logs.items()}
    compare={}
    for primary,rivals in (
        ("beam_actual",("scaled_beam","beam","beam_fixed","beam_curve","beam_width_gain","a2","paper")),
        ("ideal_actual",("ideal","ideal_fixed","scaled_beam","beam_actual")),
        ("ordinary_actual",("ordinary","ordinary_fixed","scaled_beam","beam_actual"))):
        compare[primary]={r:paired((logs[primary]-logs[r]).mean(axis=(1,2))) for r in rivals}
    subsets={}
    edge=trials.size-trials.half
    for name,mask in {"catch":edge<0,"miss":edge>=0,"near_inside":(edge>=-5)&(edge<0),
                      "near_outside":(edge>=0)&(edge<=5)}.items():
        diff=logs["beam_actual"]-logs["beam_fixed"]
        n=mask.sum(axis=(1,2))
        subsets[name]=dict(n=int(n.sum()),**paired((diff*mask).sum(axis=(1,2))[n>0]/n[n>0]))
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**logs)
    out=dict(loss={k:float(-ll.mean()) for k,ll in logs.items()},comparisons=compare,subsets=subsets,
             max_parent_error=float(parent_error),subjects=subjects)
    save(HERE/"results.json",out)
    print(json.dumps({"loss":out["loss"],"comparisons":compare},indent=1))

if __name__=="__main__":
    collect()
