"""Cross-validated, block-reset two-state filters and a prospective movement readout."""
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import os
from pathlib import Path
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("parent_model", ROOT / "evaluate.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
ARMS = {"iid_shared": (False, False), "iid_split": (False, True),
        "persistent_shared": (True, False), "persistent_split": (True, True)}
CLIP = parent.rule.LOGIT_CLIP
KINDS = {"scaled_beam": 6, "analog": 2}


def components(rows, theta, kind):
    x = theta.copy()
    x[13] = 0.  # extract the conditional components even at an unused emission
    parts = parent.distribution(rows, x, KINDS[kind])
    y = rows[..., 0]
    stay, narrow, wide, extra = [parent.vm_log(y, center, concentration) for _, center, concentration in parts]
    ordinary = np.logaddexp(narrow - np.logaddexp(0, x[11]), wide - np.logaddexp(0, -x[11]))
    top = np.maximum.reduce([stay, ordinary, extra])
    eta = rows[..., 1:6] @ theta[:5]
    pack = np.stack([top, np.exp(stay-top), np.exp(ordinary-top), np.exp(extra-top), eta], axis=-1)
    return pack, ordinary, extra, parts[1][1], parts[3][1]


@njit
def filter_blocks(rows, base, x):
    """Likelihood and forward sensitivities, with blocks independent conditional on parameters."""
    adjust, rho, delta = x
    pi = 1 / (1 + np.exp(-base-adjust))
    dpi = pi*(1-pi)
    logs = np.empty(rows.shape[:2])
    priors = np.empty(rows.shape[:2])
    gradient = np.zeros(3)
    total = 0.
    for block in range(len(rows)):
        q = pi
        dq = np.array([dpi, 0., 0.])
        for trial in range(rows.shape[1]):
            top, stay, ordinary, extra, eta = rows[block, trial]
            eta0 = eta-pi*delta
            eta1 = eta+(1-pi)*delta
            p0 = 1/(1+np.exp(-max(-CLIP, min(CLIP, eta0))))
            p1 = 1/(1+np.exp(-max(-CLIP, min(CLIP, eta1))))
            f0 = (1-p0)*stay + p0*ordinary
            f1 = (1-p1)*stay + p1*extra
            dens = (1-q)*f0 + q*f1
            post = q*f1 / dens
            value = top + np.log(dens)
            logs[block,trial] = value
            priors[block,trial] = q
            total += value
            v0 = (ordinary-stay)*p0*(1-p0)*(abs(eta0)<CLIP)
            v1 = (extra-stay)*p1*(1-p1)*(abs(eta1)<CLIP)
            for j in range(3):
                d0 = -dpi*delta if j==0 else -pi if j==2 else 0.
                d1 = -dpi*delta if j==0 else (1-pi) if j==2 else 0.
                score = ((f1-f0)*dq[j] + (1-q)*v0*d0 + q*v1*d1)/dens
                gradient[j] += score
                dpost = (f1*dq[j] + q*v1*d1)/dens-post*score
                dq[j] = rho*dpost + (1-rho)*(dpi if j==0 else 0.) + ((post-pi) if j==1 else 0.)
            q = rho*post+(1-rho)*pi
    return total, gradient, logs, priors


def regularized(rows, base, x):
    total, grad, _, _ = filter_blocks(rows, base, x)
    penalty = x*np.array([.25, 0., .25])
    return -total+.5*x@penalty, -grad+penalty


def fit(rows, base, persist, split, previous):
    rho_max = .99 if persist else 0.
    dmax = 8. if split else 0.
    box = [(-8., 8.), (0., rho_max), (-dmax, dmax)]
    starts = [*previous, np.zeros(3)]
    if persist or split:
        for d in ([-1., 1.] if split else [0.]):
            starts.append(np.array([0., .75 if persist else 0., d]))
    best = (np.inf, None, "")
    for seed in {tuple(s) for s in starts}:
        x = np.array(seed)
        init = regularized(rows, base, x)[0]
        if init<best[0]:
            best = init, x, "seed"
        opt = minimize(lambda z:regularized(rows, base, z),x,jac=True,method="L-BFGS-B",bounds=box,
                       options={"ftol":1e-13,"gtol":2e-6,"maxiter":160,"maxls":40})
        if opt.fun < best[0]:
            best = opt.fun, opt.x, str(opt.message)
    return best


def binary(rows, a, b, precise, train, test):
    y = (np.abs(rows[...,0])>3).astype(float)
    prev = y[:,:-1]
    movement = np.abs(rows[:,:-1,0])
    gap = np.abs(parent.engine.circ_diff(a,b))
    # At equal von Mises concentration the log normalization cancels.
    k = 3283/(1+15**2)
    angles = rows[...,0]
    cosine = lambda center:np.cos(np.deg2rad(angles-center))
    evidence = np.tanh(.5*k*(cosine(b)-cosine(a)))[:,:-1]*prev
    curr = rows[:,1:,:]
    cols = np.concatenate([curr[...,1:6], np.stack([abs(curr[...,9]), abs(curr[...,11]), prev,
                         movement,gap[:,:-1],precise[:,:-1]*prev,evidence],axis=-1)],axis=-1)
    output = {}
    response = y[:,1:]
    for key, n in (("width_history", cols.shape[-1]-1),("aim_history", cols.shape[-1])):
        z = cols[...,:n]
        mu = z[train].mean(axis=(0,1))
        sd = z[train].std(axis=(0,1))
        z = (z-mu)/np.where(sd>1e-6,sd,1.)
        z = np.concatenate([np.ones((*z.shape[:2],1)),z],axis=-1)
        xt = z[train].reshape(-1,n+1)
        yt = response[train].ravel()
        def fun(v):
            eta = np.einsum('ij,j->i', xt, v)
            penalty = v.copy()*.25
            penalty[0] = 0.
            return (np.logaddexp(0,eta)-yt*eta).sum()+.5*v@penalty, np.einsum('ij,i->j', xt, expit(eta)-yt)+penalty
        opt = minimize(fun,np.zeros(n+1),method="L-BFGS-B",jac=True,
                       options={"ftol":1e-13,"gtol":1e-6,"maxiter":500})
        assert opt.success, opt.message
        eta = np.einsum('btj,j->bt', z[test], opt.x)
        output[key] = (response[test]*eta-np.logaddexp(0,eta), float(opt.x[-1]))
    return output


def paired(values):
    ds = np.array(values)
    mean = ds.mean()
    width = student.ppf(.975,len(ds)-1)*ds.std(ddof=1)/np.sqrt(len(ds))
    return dict(mean=float(mean),ci95=[mean-width,mean+width],better=int((ds>1e-9).sum()),
                equal=int((abs(ds)<=1e-9).sum()),worse=int((ds< -1e-9).sum()),people=len(ds))


def write_json(name, data):
    (HERE/name).write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")


def main():
    archive = json.loads((ROOT/"results.json").read_text())
    saved = np.load(ROOT/"heldout.npz")
    subjects = archive["subjects"]
    np.testing.assert_array_equal(saved["subjects"],[p["subject"] for p in subjects])
    all_logs = {k:saved[k] for k in ("paper","a2",*KINDS)}
    binary_names = ["width_history","aim_history"]
    for key in binary_names:
        all_logs[key] = np.zeros((len(subjects),15,98))
    for kind in KINDS:
        for arm in ARMS:
            all_logs[kind+"_"+arm] = np.zeros_like(all_logs[kind])
    records = []
    largest_replay = 0.
    grad_error = 0.
    block_reset_error = 0.
    for s, person in enumerate(subjects):
        cache = {}
        for f, rec in enumerate(person["folds"]):
            test = parent.BLOCK==f
            train = ~test
            assert list(np.flatnonzero(test)) == rec["test_blocks"]
            sd = rec["noise_sd"]
            if sd not in cache:
                cache[sd] = parent.features(s,sd)[0]
            rows = cache[sd]
            current = dict(subject=person["subject"],fold=f,test_blocks=rec["test_blocks"],models={})
            for kind in KINDS:
                theta = np.array(rec["models"][kind]["theta"])
                pack,ordinary,extra,mu,target = components(rows,theta,kind)
                if kind=="analog":
                    precision = np.tanh(.5*(extra-ordinary)) if theta[13]>-25 else np.zeros_like(extra)
                else:
                    a = mu
                    b = target if theta[13]>-25 else mu
                base = theta[13] if theta[13]>-25 else -np.inf
                _,_,fixed,_ = filter_blocks(pack,base,np.zeros(3))
                replay = abs(fixed[test]-saved[kind][s,test]).max()
                largest_replay = max(largest_replay,replay)
                assert replay<1e-7,replay
                if s==0 and f==0 and np.isfinite(base):
                    probe = np.array([.37,.38,-.6])
                    grad = regularized(pack[train],base,probe)[1]
                    h = 1e-5
                    num = np.array([(regularized(pack[train],base,probe+e*h)[0]-
                                      regularized(pack[train],base,probe-e*h)[0])/(2*h) for e in np.eye(3)])
                    grad_error = max(grad_error, np.max(abs(num-grad)))
                    assert grad_error < 2e-5, (grad,num)
                coefs = {}
                for arm,(persist,split) in ARMS.items():
                    prev = [z for used,z in coefs.items() if (persist or not ARMS[used][0])
                            and (split or not ARMS[used][1])]
                    if np.isfinite(base):
                        objective,x,status = fit(pack[train],base,persist,split,prev)
                    else:
                        x,status = np.zeros(3),"no extra emission trained"
                        objective = -fixed[train].sum()
                    coefs[arm] = x
                    _,_,ll,qs = filter_blocks(pack[test],base,x)
                    pi = expit(base+x[0])
                    np.testing.assert_allclose(qs[:,0],pi,atol=1e-12,rtol=0)
                    if not persist:
                        np.testing.assert_allclose(qs,pi,atol=1e-12,rtol=0)
                    if s==0 and f==0:
                        flip = pack[test].copy()
                        flip[0,5:,1:4] = flip[0,5:,1:4][:,::-1]
                        _,_,other,oq = filter_blocks(flip,base,x)
                        block_reset_error = max(block_reset_error,np.max(abs(oq[0,:6]-qs[0,:6])),
                                                np.max(abs(ll[1:]-other[1:])))
                    name = kind+"_"+arm
                    all_logs[name][s,test] = ll
                    current["models"][name] = dict(pi=float(pi),rho=float(x[1]),delta=float(x[2]),
                        logit_adjustment=float(x[0]),train_penalized_nll=float(objective/fixed[train].size),
                        status=status,active=bool(np.isfinite(base)),heldout_nll=float(-ll.mean()))
            auxiliary = binary(rows,a,b,precision,train,test)
            for name,(ll,coef) in auxiliary.items():
                all_logs[name][s,test] = ll
                current["models"][name] = dict(last_standardized_slope=coef,heldout_nll=float(-ll.mean()))
            records.append(current)
        print(f"Completed {s+1}/{len(subjects)}",flush=True)
    assert block_reset_error < 1e-12
    assert all(np.isfinite(v).all() for v in all_logs.values())
    indiv = {k:v.mean(axis=(1,2)) for k,v in all_logs.items()}
    contrasts = {}
    def compare(left,right):
        contrasts[left+"_over_"+right] = paired(indiv[left]-indiv[right])
    for kind in KINDS:
        full = kind+"_persistent_split"
        for ref in (kind,kind+"_iid_shared",kind+"_iid_split",kind+"_persistent_shared","a2","paper"):
            compare(full,ref)
        compare(kind+"_persistent_shared",kind+"_iid_shared")
        compare(kind+"_iid_split",kind+"_iid_shared")
    compare("scaled_beam_persistent_split","analog_persistent_split")
    compare("scaled_beam","analog")
    compare("scaled_beam_iid_split","analog_iid_split")
    compare("aim_history","width_history")
    contrasts["differential_persistence_gain"] = paired(indiv["scaled_beam_persistent_split"]-
                     indiv["scaled_beam_iid_split"]-indiv["analog_persistent_split"]+indiv["analog_iid_split"])
    params = {}
    for name in [a+"_persistent_split" for a in KINDS]:
        items = [r["models"][name] for r in records if r["models"][name]["active"]]
        params[name] = dict(active=len(items),quantiles={k:np.quantile([v[k] for v in items],
                 [.25,.5,.75]).tolist() for k in ("pi","rho","delta")},rho_at_zero=sum(v["rho"]<1e-6 for v in items),
                 rho_at_cap=sum(v["rho"]>.989999 for v in items),positive_delta=sum(v["delta"]>0 for v in items))
    params["aim_history"] = dict(standardized_slope_quartiles=np.quantile(
        [r["models"]["aim_history"]["last_standardized_slope"] for r in records],[.25,.5,.75]).tolist())
    checks = dict(max_parent_replay_error=largest_replay,finite_difference_gradient_error=grad_error,
                  perturbation_prior_or_other_block_error=block_reset_error)
    summary = dict(people=len(subjects),responses=saved["a2"].size,binary_responses=all_logs["aim_history"].size,
        loss={k:float(-v.mean()) for k,v in all_logs.items()},contrasts=contrasts,parameters=params,checks=checks)
    write_json("results.json",summary)
    write_json("fits.json",records)
    np.savez_compressed(HERE/"heldout.npz",subjects=saved["subjects"],**all_logs)
    print(json.dumps(summary,indent=1))


if __name__=="__main__":
    main()
