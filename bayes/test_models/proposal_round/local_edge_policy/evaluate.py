"""Training-only profiles and out-of-block scores for a discontinuous revision policy."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(BAYES))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[key] = str(WORK)
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, i1e, i0e, erf
from scipy.stats import t, vonmises
from core import engine
engine.BUILD_DIR = WORK
ARMS = ("original", "geometry", "continuous", "jump")
NAMES = ("edge_intercept", "inner_far_change", "inner_near_change", "outer_near_change",
         "outer_far_change", "previous_move", "miss_jump")
FOLD = np.arange(15) % 5
AXIS = engine.NOISE_SD


def columns(r, prev):
    features = (np.ones_like(r), np.clip((r-.75)/.75,-1,0), np.clip((r-1)/.25,-1,0),
                np.clip((r-1)/.25,0,1), np.clip((r-1.25)/1.25,0,1), prev, r>=1)
    return np.stack(features, axis=-1)


def aims(obs, sd):
    cond = np.zeros(obs.shape[-1], np.uint8)
    return np.stack([engine.ideal_locations(block, cond, engine.constant_noise(sd)) for block in obs])


@lru_cache(maxsize=1024)
def kappa(sd):
    target = np.exp(-np.deg2rad(sd)**2/2)
    return brentq(lambda k: i1e(k)/i0e(k)-target, 1e-5, 1e5)


def revision_probability(z):
    return .0001 + .9998*expit(z)


def predict(arm, obs, paddle, ideal, design, params):
    logs = np.stack([engine.block_log_likelihood(o,p,i,params,columns=None if arm=="original" else x)
                     for o,p,i,x in zip(obs,paddle,ideal,design)])
    if arm == "original":
        sigma, lapse, _ = params
        err = abs(engine.circ_diff(obs[:,:-1],paddle[:,:-1]))
        gate = (1-lapse)*erf(err/(np.sqrt(2)*sigma))/erf(180/(np.sqrt(2)*sigma))
    else:
        gate = revision_probability(design[:,:-1] @ params[:-1])
    delta = np.deg2rad(engine.circ_diff(ideal[:,:-1], paddle[:,:-1]))
    bound = np.deg2rad(3.)
    p_small_move = vonmises.cdf(bound-delta,kappa(params[-1])) - vonmises.cdf(-bound-delta,kappa(params[-1]))
    p_small_stay = vonmises.cdf(bound,3283.) - vonmises.cdf(-bound,3283.)
    p_over3 = 1 - ((1-gate)*p_small_stay + gate*p_small_move)
    return logs, gate, p_over3


def fit_person(data, idx, archived):
    obs, paddle = data.obs[idx], data.paddle[idx]
    rr = engine.relative_error(data)[idx]
    previous = engine.moved_last_time(data)[idx]
    full = columns(rr,previous)
    get_ideal = lru_cache(None)(lambda sd: aims(obs,sd))
    record = {"subject":data.ids[idx], "folds":[]}
    arrays = {f"{arm}_{key}":np.empty((15,99)) for arm in ARMS for key in ("ll","gate","over3")}
    arrays.update(r=rr[:,:-1], previous=previous[:,:-1], width=data.width[idx,:,:-1],
                  positive_error=engine.circ_diff(obs,paddle)[:,:-1]>=0,
                  moved_over3=abs(engine.circ_diff(paddle[:,1:],paddle[:,:-1]))>3)
    for f, old in enumerate(archived["folds"]):
        train = FOLD!=f
        assert np.flatnonzero(~train).tolist()==old["test_blocks"]
        sd0 = old["noise_sd"]
        baseline = np.array([old["params"][k] for k in engine.PARAM_NAMES])
        fits = {"original": (old["train_log_likelihood"],sd0,baseline)}
        for n,arm in enumerate(ARMS[1:],5):
            design = np.ascontiguousarray(full[train,:,:n])
            train_obs, train_paddle = obs[train], paddle[train]
            best = None
            tried = set()
            def evaluate(sd, start):
                nonlocal best
                ll, theta = engine.fit_columns(train_obs,train_paddle,get_ideal(sd)[train],design,start)
                if best is None or ll>best[0]: best = (ll,sd,theta)
                tried.add(sd)
            first = np.array([1.,2.,1.,1.,1.,baseline[-1]])
            if n == 5:
                evaluate(sd0,first)
            else:
                parent_ll, parent_sd, parent = fits[ARMS[n-5]]
                nested = np.insert(parent,-1,0.)
                best = (parent_ll,parent_sd,nested)
                evaluate(parent_sd,nested)
                evaluate(sd0,best[2])
            for sd in (2.,3.,5.,8.,12.,17.,25.,40.,60.):
                if sd not in tried: evaluate(sd,best[2])
            for step in (8,3,1):
                center = AXIS.index(best[1])
                for side in (-1,1):
                    sd = AXIS.value(max(0,min(AXIS.K,center+side*step)))
                    if sd not in tried: evaluate(sd,best[2])
            fits[arm] = best
        fold = {"test_blocks":old["test_blocks"]}
        for arm, (ll,sd,param) in fits.items():
            design = full[~train,:,:len(param)-1]
            logs, gate, over3 = predict(arm,obs[~train],paddle[~train],get_ideal(sd)[~train],design,param)
            for key,value in (("ll",logs),("gate",gate),("over3",over3)):
                arrays[f"{arm}_{key}"][~train] = value
            names = engine.PARAM_NAMES if arm=="original" else (*NAMES[:len(param)-1],"move_sd_deg")
            fold[arm] = dict(noise_sd=sd,params=dict(zip(names,param)),train_ll=ll,loss=-logs.mean())
            if arm=="original": assert abs(fold[arm]["loss"]-old["heldout_log_loss"])<1e-9
            if arm=="jump":
                at_edge = columns(np.ones_like(gate),previous[~train,:-1])
                high = revision_probability(at_edge @ param[:-1])
                at_edge[:,:,-1] = 0
                fold["jump_probability_change"] = (high-revision_probability(at_edge @ param[:-1])).mean()
        record["folds"].append(fold)
    record["loss"] = {arm:-arrays[f"{arm}_ll"].mean() for arm in ARMS}
    return record, arrays


def paired(delta):
    delta = np.array(delta)
    mean, se = delta.mean(), delta.std(ddof=1)/np.sqrt(len(delta))
    half = t.ppf(.975,len(delta)-1)*se
    return dict(n=len(delta),mean=mean,se=se,ci95=[mean-half,mean+half],
                better=int(np.sum(delta>1e-10)),worse=int(np.sum(delta< -1e-10)))


def band(arrays, mask):
    n = mask.sum(axis=(1,2))
    def avg(a):
        return (a*mask).sum(axis=(1,2))[n>0]/n[n>0]
    return dict(count=int(n.sum()), gain=paired(avg(arrays["jump_ll"]-arrays["continuous_ll"])),
                observed_over3=avg(arrays["moved_over3"]).mean(),
                predicted_over3={arm: avg(arrays[f"{arm}_over3"]).mean() for arm in ("continuous","jump")})


def combine(records, all_arrays):
    arrays = {key:np.stack([a[key] for a in all_arrays]) for key in all_arrays[0]}
    losses = {a:np.array([r["loss"][a] for r in records]) for a in ARMS}
    summary = dict(loss={a:v.mean() for a,v in losses.items()}, gain={})
    for a,b in (("jump","original"),("geometry","original"),("continuous","geometry"),("jump","continuous")):
        summary["gain"][f"{a}_over_{b}"] = paired(losses[b]-losses[a])
    rr = arrays["r"]
    edge = abs(rr-1)<=.1+1e-12
    groups = dict(all=np.ones_like(edge),inside=rr<1,outside=rr>=1,
                  narrow=arrays["width"]<90,wide=arrays["width"]>90,
                  previous_stay=arrays["previous"]==0,previous_move=arrays["previous"]==1,
                  negative_error=~arrays["positive_error"],positive_error=arrays["positive_error"])
    summary["near_edge"] = {k:band(arrays,edge & v) for k,v in groups.items()}
    summary["jump_probability_change"] = paired([np.mean([f["jump_probability_change"] for f in r["folds"]]) for r in records])
    np.savez_compressed(HERE/"heldout.npz",subjects=[r["subject"] for r in records],**arrays)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=records),indent=1,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    data = engine.load_data()
    archive = json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    assert data.ids==[a["subject"] for a in archive]
    records, arrays = [], []
    for idx,row in enumerate(archive):
        result, scored = fit_person(data,idx,row)
        records.append(result)
        arrays.append(scored)
        print("Fitted",idx+1,"of",len(archive),flush=True)
    print(json.dumps(combine(records,arrays),indent=1))
