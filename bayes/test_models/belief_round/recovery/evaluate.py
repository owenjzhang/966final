"""Test width resolution of location-equivalent models on observed, held-out histories."""
import os
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[name] = "1"
for name in ["TMPDIR", "TMP", "TEMP", "CLANG_MODULE_CACHE_PATH", "XDG_CACHE_HOME"]:
    os.environ[name] = str(WORK)
sys.dont_write_bytecode = True
import tempfile
tempfile.tempdir = str(WORK)
BAYES = HERE.parents[2]
sys.path.insert(0, str(BAYES))
from core import engine
engine.BUILD_DIR = WORK
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, erf, expit, i0e, logsumexp
from scipy.stats import t as student

ARMS = ("history", "execution", "anchored")
PARENT = BAYES / "test_models/visible_target"
DIFF = engine.circ_diff


def paired(values):
    a = np.asarray(values)
    mu = a.mean()
    margin = student.ppf(.975, len(a)-1) * a.std(ddof=1) / np.sqrt(len(a))
    return dict(mean=mu, ci95=[mu-margin, mu+margin], wins=int((a>1e-8).sum()),
                ties=int((abs(a)<=1e-8).sum()), losses=int((a < -1e-8).sum()))


def kalman_variance(noise, n):
    variance = noise**2
    k = np.ones(n)
    predictive = np.empty(n)
    for t in range(n):
        if t:
            k[t] = (variance+engine.DRIFT_SD**2)/(variance+engine.DRIFT_SD**2+noise**2)
            variance = noise**2*k[t]
        predictive[t] = np.sqrt(variance + engine.DRIFT_SD**2 + noise**2)
    return k, predictive


def payoff(displacement, sigma):
    """Wide minus narrow in task points. Include images through 1260 degrees."""
    d = DIFF(displacement, 0)
    def coverage(half):
        result = np.zeros_like(d)
        for period in range(-3, 4):
            result += ndtr((d + 360*period + half)/sigma) - ndtr((d + 360*period - half)/sigma)
        return result
    return 15*coverage(60)-20*coverage(30)


def fit_width(design, y, training, payoff_term):
    mat = design[training].reshape(-1, design.shape[-1])
    observed = y[training].ravel()
    bounds = [(-15.,15.)]*mat.shape[-1]
    if payoff_term:
        bounds[-1] = (0.,15.)
    def objective(w):
        eta = np.einsum('ni,i->n', mat,w)
        return np.logaddexp(0,(1-2*observed)*eta).mean(), np.einsum('ni,n->i', mat,expit(eta)-observed)/len(eta)
    opt = minimize(objective, np.zeros(mat.shape[-1]), jac=True, bounds=bounds, method="L-BFGS-B",
                   options=dict(gtol=1e-10, ftol=1e-14,maxiter=700, maxls=40))
    assert opt.success,opt.message
    eta = np.einsum('bti,i->bt',design[~training],opt.x)
    val = -np.logaddexp(0,(1-2*y[~training])*eta)
    return val, opt.x


def center_likelihood(aim, paddle, obs, params, theta):
    a,y = paddle[:,:-1], paddle[:,1:]
    noise = np.sqrt(2)*params["sigma_resp"]
    probability = (1-params["p_stay_lapse"]) * erf(abs(DIFF(obs[:,:-1],a))/noise)/erf(180/noise)
    share = expit(theta[4]) if theta[4] >= -25 else 0.
    def vm(center,k):
        return k*(np.cos(np.deg2rad(DIFF(y,center)))-1)-np.log(360*i0e(k))
    ka,kb = 3283/(1+np.exp(2*theta[2:4]))
    with np.errstate(divide="ignore"):
        return logsumexp([np.log1p(-probability)+vm(a,3283),
                          np.log(probability*(1-share))+vm(aim,ka),
                          np.log(probability*share)+vm(aim,kb)],axis=0)


def gaussian_paths():
    """Independent online recursions with unequal, time-varying evidence reliability."""
    rng = np.random.default_rng(966)
    n, paths = 120,200
    g = rng.uniform(.05,.98,paths)
    a = rng.normal(0,30,paths)
    b = rng.normal(0,15,paths)
    h = g*b+(1-g)*a
    err = 0.
    for _ in range(n):
        x = rng.normal(10,50,paths)
        k = rng.uniform(.05,.95,paths)
        old = a.copy()
        a += rng.normal(0,12,paths)
        b = b + k*(x-b)
        h_prior = h + (1-g)*(a-old)
        perceived = g*x+(1-g)*a
        h = h_prior + k*(perceived-h_prior)
        err = max(err, float(abs(h-(a+g*(b-a))).max()))
    return err


def run():
    data = engine.load_data()
    assert np.array_equal(np.unique(np.round(data.width, 4)), [60.,120.])
    observers = json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    anchors = json.loads((PARENT/"anchor_test/results.json").read_text())["subjects"]
    with np.load(PARENT/"anchor_test/heldout.npz") as file:
        assert data.ids == list(file["subjects"])
        parent = file["paddle"]
    with np.load(PARENT/"author_gain/heldout.npz") as file:
        archive_error = np.max(abs(parent-file["one_gain_two_widths"]))
    outputs = {k:np.zeros_like(parent) for k in ARMS}
    pay = {k:np.zeros_like(parent) for k in ARMS[1:]}
    diagnostic = {k:np.zeros_like(parent) for k in ["g","sd","gap","gaussian_error","predsd","recursive_gap","recursive_log_delta"]}
    rows = []
    replay = prefix = 0.
    for s, (obs,pad,width,hit) in enumerate(zip(data.obs,data.paddle,data.width,data.hit)):
        assert data.ids[s] == observers[s]["subject"] == anchors[s]["subject"]
        a,y = pad[:,:-1],pad[:,1:]
        choice = (width[:,1:]>90).astype(float)
        features = np.stack([np.ones_like(y),(width[:,:-1]>90).astype(float),hit[:,:-1],
                             np.minimum(4,abs(DIFF(obs[:,:-1],a))/(width[:,:-1]/2))],axis=-1)
        aims = {}
        for f, (outer,anchor) in enumerate(zip(observers[s]["folds"],anchors[s]["folds"])):
            sd = outer["noise_sd"]
            test = np.arange(len(obs))%5 == f
            assert np.flatnonzero(test).tolist() == outer["test_blocks"] == anchor["test_blocks"]
            assert sd == anchor["noise_sd"]
            if sd not in aims:
                aims[sd] = np.stack([engine.ideal_locations(o,h,engine.constant_noise(sd))[:-1] for o,h in zip(obs,hit)])
            b = aims[sd]
            theta = np.array(anchor["models"]["paddle"]["theta"])
            assert theta[0] == theta[1]
            g = theta[0]
            h = a+g*DIFF(b,a)
            block=np.flatnonzero(test)[0]
            prefix_b = engine.ideal_locations(obs[block,:14],hit[block,:14],engine.constant_noise(sd))
            prefix=max(prefix,abs(DIFF(prefix_b[-1],b[block,13])))
            ll = center_likelihood(h,pad,obs,outer["params"],theta)
            replay = max(replay,abs(ll[test]-parent[s,test]).max())
            k,spread = kalman_variance(sd,y.shape[1])
            gaussian = obs[:,0].copy()
            gaussian_aim = [gaussian]
            for t in range(1,y.shape[1]):
                gaussian = (gaussian+k[t]*DIFF(obs[:,t],gaussian))%360
                gaussian_aim.append(gaussian)
            diagnostic["gaussian_error"][s,test] = abs(DIFF(np.stack(gaussian_aim,axis=1)[test],b[test]))
            perceived = a + g*DIFF(obs[:,:-1],a)
            recursive = perceived.copy()
            for t in range(1,y.shape[1]):
                prior = recursive[:,t-1]+(1-g)*DIFF(a[:,t],a[:,t-1])
                recursive[:,t] = prior + k[t]*DIFF(perceived[:,t],prior)
            diagnostic["recursive_gap"][s,test] = abs(DIFF(recursive[test],h[test]))
            recursive_ll = center_likelihood(recursive,pad,obs,outer["params"],theta)
            diagnostic["recursive_log_delta"][s,test] = recursive_ll[test] - ll[test]
            diagnostic["g"][s,test] = g
            diagnostic["sd"][s,test] = sd
            diagnostic["predsd"][s,test] = spread
            diagnostic["gap"][s,test] = abs(DIFF(h[test],b[test]))
            rec = {"subject":data.ids[s],"fold":f,"g":g,"sensory_sd":sd,"width_slopes":{}}
            for mode in ARMS:
                design = features
                if mode != "history":
                    values = payoff(DIFF(y,b if mode=="execution" else h),spread)
                    pay[mode][s,test] = values[test]
                    design=np.concatenate([features,values[...,None]],axis=-1)
                logs,weights=fit_width(design,choice,~test,mode!="history")
                outputs[mode][s,test]=logs
                rec["width_slopes"][mode] = weights.tolist()
            rows.append(rec)
    scores = {k:v.mean(axis=(1,2)) for k,v in outputs.items()}
    intended = abs(pay["anchored"]-pay["execution"])
    disagreement = (pay["anchored"]>0)!=(pay["execution"]>0)
    choice = data.width[:,:,1:]>90
    gaussian_error=diagnostic["gaussian_error"]
    checks=dict(archive_pair_max_abs=archive_error, replay_max_abs=replay,prefix_max_abs=prefix,
                synthetic_gaussian_max_abs=gaussian_paths())
    sdgrid = np.linspace(3,90,200)
    grid = np.linspace(-180,180,200)
    check_symmetry=float(abs(payoff(grid,sdgrid)-payoff(-grid,sdgrid)).max())
    checks["width_payoff_symmetry"]=check_symmetry
    assert max(checks.values())<1e-6,checks
    result = dict(n=int(choice.size), participants=len(data.ids),
                  nll={k:-v.mean() for k,v in scores.items()},
                  width_comparisons={a+"_over_"+b:paired(scores[a]-scores[b])
                                     for a,b in [("anchored","execution"),("anchored","history"),("execution","history")]},
                  fold_g_outside_fractional=int(sum(r["g"]<0 or r["g"]>1 for r in rows)),
                  fold_g_quantiles=np.quantile([r["g"] for r in rows],[0,.25,.5,.75,1]).tolist(),
                  width_slopes_positive={m:sum(r["width_slopes"][m][-1]>1e-6 for r in rows) for m in ARMS[1:]},
                  width_persistence=np.mean(choice==(data.width[:,:,:-1]>90)),wide_rate=choice.mean(),
                  abs_payoff_gap_mean=intended.mean(),abs_payoff_gap_p90=np.quantile(intended,.9),
                  disagreement_n=int(disagreement.sum()),disagreement_rate=disagreement.mean(),
                  anchored_agreement_on_disagreement=np.mean(choice[disagreement]==(pay["anchored"][disagreement]>0)),
                  mean_center_gap_deg=diagnostic["gap"].mean(),p90_center_gap_deg=np.quantile(diagnostic["gap"],.9),
                  recursive_circular_gap_quantiles=np.quantile(diagnostic["recursive_gap"],[.5,.9,.99,.999,1]).tolist(),
                  recursive_circular_within_0p1_deg=np.mean(diagnostic["recursive_gap"]<=.1),
                  recursive_circular_over_execution=paired(diagnostic["recursive_log_delta"].mean(axis=(1,2))),
                  core_vs_gaussian_deg_quantiles=np.quantile(gaussian_error,[.5,.9,.99,1]).tolist(),
                  core_vs_gaussian_within_half_degree=np.mean(gaussian_error<=.5),
                  predictive_sd_quantiles=np.quantile(diagnostic["predsd"],[0,.25,.5,.75,1]).tolist(),
                  checks=checks,folds=rows,participants_scores={k:v.tolist() for k,v in scores.items()})
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**outputs,**{k+"_payoff":v for k,v in pay.items()},**diagnostic)
    print(json.dumps({k:v for k,v in result.items() if k not in ("folds","participants_scores")},indent=2))


if __name__=="__main__":
    run()
