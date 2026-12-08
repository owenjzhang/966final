"""Fit the frozen movement-cost and fixed-fraction models using five blocked folds."""
import argparse
from collections import defaultdict
from multiprocessing import get_context
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[1]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[key] = str(WORK)
tempfile.tempdir = str(WORK)
sys.path.insert(0, str(BAYES))
import numpy as np
from scipy.stats import t as tdist
from core import engine
engine.BUILD_DIR = WORK
ARCHIVE = BAYES / "models/constant_noise/results.json"
COSTS = [.003125 * 2**(j/2) for j in range(15)]
FRACTIONS = [.025, .05, .10, .15, .20, .30, .40, .50, .65, .80, 1.]
POLICIES = COSTS + [-f for f in FRACTIONS]
COARSE = [round(2*2**(j/8),12) for j in range(40)] + [60.]
BLOCKS = np.arange(15)
FOLDS = [(BLOCKS[BLOCKS%5 != f], BLOCKS[BLOCKS%5 == f]) for f in range(5)]
ARMS = ("ordinary", "cost", "fraction")


@lru_cache(None)
def native():
    dest = WORK / "actions.dylib"
    sources = [HERE / "choice.cpp"] + [BAYES / "core" / f for f in engine.SOURCES]
    if not dest.exists() or any(s.stat().st_mtime > dest.stat().st_mtime for s in sources):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES / "core"),
                        str(sources[0]), "-o", str(dest)], check=True)
    lib = ctypes.CDLL(str(dest))
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i, d = ctypes.c_int, ctypes.c_double
    lib.predict_actions.argtypes = [a,a,i,i,d,i,a,a,a,a]
    lib.predict_actions.restype = i
    lib.fit_actions.argtypes = [a,a,a,i,i,i,a,a,a]
    lib.fit_actions.restype = None
    lib.fit_training_only.argtypes = lib.fit_actions.argtypes
    lib.fit_training_only.restype = None
    return lib


def predict(obs, paddle, sd, policies):
    n = len(policies)
    a = np.empty((n,*obs.shape))
    ideal, bend = np.empty_like(obs), np.empty_like(obs)
    rc = native().predict_actions(obs,paddle,*obs.shape,sd,n,np.array(policies,float),a,ideal,bend)
    if rc or not np.isfinite(a).all():
        raise ArithmeticError(f"Invalid forecast at row {rc}")
    return a, ideal, bend


def score(obs, paddle, sd, policies):
    aims = predict(obs,paddle,sd,policies)[0]
    n = len(policies)
    train, test, params = np.empty((n,5)), np.empty((n,5)), np.empty((n,5,3))
    profiler = native().fit_actions if policies == [0.] else native().fit_training_only
    profiler(obs,paddle,aims,*obs.shape,n,train,test,params)
    return train, test, params


def all_logp(obs, paddle, a, params):
    return np.stack([engine.block_log_likelihood(o,p,y,params) for o,p,y in zip(obs,paddle,a)])


def fit_person(s):
    start = time.monotonic()
    data = engine.load_data()
    obs, paddle = data.obs[s], data.paddle[s]
    archived = json.loads(ARCHIVE.read_text())["subjects"][s]
    assert data.ids[s] == archived["subject"]
    baselines = [row["noise_sd"] for row in archived["folds"]]
    # Only candidate scores are cached. Candidates evaluated in one round share
    # one filter pass per SD, and folds share fits of identical settings.
    cache = {}

    def ensure(requests):
        missing = defaultdict(set)
        for sd, policy in requests:
            if (sd,policy) not in cache:
                missing[sd].add(policy)
        for sd, values in sorted(missing.items()):
            ps = sorted(values)
            ll, test, params = score(obs,paddle,sd,ps)
            cache.update({(sd,p):(ll[k],test[k],params[k]) for k,p in enumerate(ps)})

    ensure((sd,p) for sd in set(COARSE + baselines) for p in POLICIES)
    ensure((sd,0.) for sd in baselines)
    best = {}
    for f, seed in enumerate(baselines):
        for p in POLICIES:
            best[f,p] = max([seed,*COARSE],key=lambda sd:cache[sd,p][0][f])
    for scale in (16,32,64):
        choices = {(f,p):[sd,*[min(60.,max(2.,round(sd*2**(sign/scale),12))) for sign in (-1,1)]]
                   for (f,p),sd in best.items()}
        ensure((sd,p) for (_,p),ss in choices.items() for sd in ss)
        for (f,p), ss in choices.items():
            best[f,p] = max(ss,key=lambda sd:cache[sd,p][0][f])

    arrays = {key:np.full((15,99),np.nan) for key in (*ARMS,"desired","adjusted","actual","curvature")}
    arrays["caught"] = data.hit[s,:,:-1].astype(bool)
    arrays["curvature_stratum"] = np.zeros((15,99),np.int8)
    folds, error = [], defaultdict(float)
    for f,(train,test) in enumerate(FOLDS):
        arch = archived["folds"][f]
        assert arch["test_blocks"] == test.tolist()
        sd0 = baselines[f]
        baseline_params = [arch["params"][key] for key in engine.PARAM_NAMES]
        baseline_ll = arch["train_log_likelihood"]
        null_ideal = predict(obs,paddle,sd0,[0.])[1]
        exact = all_logp(obs,paddle,null_ideal,baseline_params)
        ll, held, pars = cache[sd0,0.]
        differences = dict(archived_train=abs(exact[train].sum()-baseline_ll),
                           archived_loss=abs(-exact[test].mean()-arch["heldout_log_loss"]),
                           profiled_train=abs(ll[f]-baseline_ll),
                           profiled_loss=abs(-held[f]/297-arch["heldout_log_loss"]),
                           profiled_params=max(abs(pars[f]-baseline_params)))
        for k,v in differences.items(): error[k]=float(max(error[k],v))
        assert differences["archived_train"]<1e-7 and differences["archived_loss"]<1e-10, differences
        assert differences["profiled_train"]<1e-7 and differences["profiled_loss"]<1e-8, differences
        outputs = {"test_blocks":test.tolist()}
        for arm in ARMS:
            p,sd,params,train_ll=0.,sd0,baseline_params,baseline_ll
            for cand in COSTS if arm=="cost" else [-v for v in FRACTIONS] if arm=="fraction" else []:
                point = best[f,cand]
                val = cache[point,cand][0][f]
                if val > train_ll+1e-8:
                    p,sd,params,train_ll=cand,point,cache[point,cand][2][f],val
            aims, ideal, bend = predict(obs,paddle,sd,[p])
            lp = all_logp(obs,paddle,aims[0],params)
            np.testing.assert_allclose(lp[train].sum(),train_ll,rtol=0,atol=1e-7)
            arrays[arm][test] = lp[test]
            outputs[arm]=dict(noise_sd=sd,policy_value=abs(p),params=dict(zip(engine.PARAM_NAMES,map(float,params))),
                              train_log_likelihood=float(train_ll),heldout_log_loss=float(-lp[test].mean()))
            if arm=="cost":
                signed=engine.circ_diff(ideal[:,:-1],paddle[:,:-1])
                desired=np.abs(signed)
                matched=(desired>=20)&(desired<30)
                threshold=float(np.median(bend[train,:-1][matched[train]])) if matched[train].any() else None
                outputs["curvature_threshold"]=threshold
                if threshold is not None:
                    arrays["curvature_stratum"][test] = np.where(matched[test],1+(bend[test,:-1]>threshold).astype(int),0)
                arrays["desired"][test]=desired[test]
                arrays["adjusted"][test]=np.abs(engine.circ_diff(aims[0,test,:-1],paddle[test,:-1]))
                arrays["actual"][test]=np.sign(signed[test])*engine.circ_diff(paddle[test,1:],paddle[test,:-1])
                arrays["curvature"][test]=bend[test,:-1]
        outputs["improvement"] = {f"{arm}_over_{ref}":outputs[ref]["heldout_log_loss"]-outputs[arm]["heldout_log_loss"]
                                  for arm,ref in (("cost","ordinary"),("fraction","ordinary"),("cost","fraction"))}
        folds.append(outputs)
    assert all(np.isfinite(a).all() for a in arrays.values())
    out=dict(subject=data.ids[s],folds=folds,verification=dict(error),settings_scored=len(cache),
             loss={arm:float(-arrays[arm].mean()) for arm in ARMS},seconds=time.monotonic()-start)
    out["improvement"]={key:out["loss"][ref]-out["loss"]["cost"] for key,ref in
                        (("cost_over_ordinary","ordinary"),("cost_over_fraction","fraction"))}
    np.savez_compressed(WORK/f"person-{s}.npz",**arrays)
    (WORK/f"person-{s}.json").write_text(json.dumps(out,allow_nan=False))
    return out


def paired(x):
    x=np.array(x)
    se=x.std(ddof=1)/np.sqrt(x.size)
    q=tdist.ppf(.975,x.size-1)
    return dict(n=len(x),mean=float(x.mean()),se=float(se),ci95=[float(x.mean()-q*se),float(x.mean()+q*se)],
                p_two_sided=float(2*tdist.sf(abs(x.mean()/se),len(x)-1)) if se else None,
                improved=int((x>1e-10).sum()),worse=int((x< -1e-10).sum()),tied=int((np.abs(x)<=1e-10).sum()))


def aggregate(rows,seconds):
    parts = defaultdict(list)
    for s in range(len(rows)):
        with np.load(WORK/f"person-{s}.npz") as group:
            for k in group: parts[k].append(group[k])
    a = {k:np.stack(v) for k,v in parts.items()}
    np.savez_compressed(HERE/"heldout.npz",subjects=[r["subject"] for r in rows],**a)
    comparisons = (("cost","ordinary"),("fraction","ordinary"),("cost","fraction"))
    pairs={f"{arm}_over_{ref}":paired((a[arm]-a[ref]).mean((1,2))) for arm,ref in comparisons}
    strata={}
    masks={"caught":a["caught"], "missed":~a["caught"],
           "flatter_20_to_30":a["curvature_stratum"]==1, "steeper_20_to_30":a["curvature_stratum"]==2}
    for name,mask in masks.items():
        counts=mask.sum((1,2))
        record=dict(n=int(counts.sum()),subjects=int((counts>0).sum()))
        for k in ("desired","adjusted","actual","curvature"):
            record[k]=float(a[k][mask].mean())
        for arm,ref in comparisons:
            delta=a[arm]-a[ref]
            person=(delta*mask).sum((1,2))[counts>0]/counts[counts>0]
            record[f"{arm}_over_{ref}"]={"trial_weighted":float(delta[mask].mean()),"participant_weighted":paired(person)}
        strata[name]=record
    checks={k:max(r["verification"][k] for r in rows) for k in rows[0]["verification"]}
    output=dict(subjects=rows,n_participants=len(rows),n_responses=int(a["cost"].size),
                mean_loss={arm:float(-a[arm].mean()) for arm in ARMS},improvement=pairs,strata=strata,
                archive_checks=checks,positive_policy_folds={arm:sum(f[arm]["policy_value"]>0 for r in rows for f in r["folds"]) for arm in ARMS},
                synthetic_checks=json.loads((HERE/"checks.json").read_text()),seconds=seconds)
    (HERE/"results.json").write_text(json.dumps(output,indent=1,allow_nan=False)+"\n")
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=[1,2,3],default=3)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    start=time.monotonic()
    native()
    engine.library()
    data=engine.load_data()
    assert data.obs.shape==(30,15,100)
    from verify import verify
    checks=verify()
    (HERE/"checks.json").write_text(json.dumps(checks,indent=1)+"\n")
    print("Checks completed",flush=True)
    if args.check_only: return
    with get_context("spawn").Pool(args.workers,maxtasksperchild=2) as pool:
        rows = []
        for row in pool.imap(fit_person,range(len(data.ids))):
            rows.append(row)
            print(f"Finished {len(rows):2} in {row['seconds']:.1f}s",flush=True)
    result=aggregate(rows,time.monotonic()-start)
    print(json.dumps({k:result[k] for k in ("mean_loss","improvement","seconds")},indent=1))


if __name__ == "__main__":
    main()
