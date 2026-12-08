"""Held-out consequences of precision assigned to the first beam of a block."""
import ctypes
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
BAYES = HERE.parents[2]
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("TMPDIR", "CLANG_MODULE_CACHE_PATH", "XDG_CACHE_HOME"):
    os.environ[key] = str(WORK)
sys.dont_write_bytecode = True
sys.path.insert(0, str(BAYES))

import numpy as np
from scipy.stats import t as student_t
from core import engine, rule, reference
from models.tolerance_zone import evaluate as tolerance

engine.BUILD_DIR = WORK
ARCHIVE = BAYES / "test_models/width_as_evidence"
ARMS = ("calibrated", "sharp", "action", "broad")
ENVIRONMENTS = ("no_cue", "ordinary")
MOTOR = (1., .75, 1.25, .5, 1.5)
BLOCKS = np.arange(15)


@lru_cache(None)
def native():
    dest = WORK / "reset.dylib"
    dependencies = [HERE / "reset.cpp", *(BAYES/"core"/name for name in engine.SOURCES)]
    if not dest.exists() or any(p.stat().st_mtime>dest.stat().st_mtime for p in dependencies):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES/"core"),
                        str(dependencies[0]), "-o", str(dest)], check=True)
    lib = ctypes.CDLL(str(dest))
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i, d = ctypes.c_int, ctypes.c_double
    lib.reset_targets.argtypes = [a, i, i, d, d, d, a]
    lib.reset_targets.restype = i
    return lib


def targets(obs, low, high, power):
    out = np.empty(obs.shape)
    status = native().reset_targets(np.ascontiguousarray(obs), *obs.shape, low, high, power, out)
    assert status == 0 and np.isfinite(out).all(), status
    return out


def oracle(obs, low, high, power):
    grid = np.arange(360.)
    offset = engine.circ_diff(grid[:,None], grid[None,:])
    drift = np.exp(-.5 * (offset / 15)**2)
    drift /= drift.sum(0)
    switch = np.array([[15.,1.],[1.,15.]])/16
    noise = np.array([low, high])
    reward = reference._expected_reward_table(tuple(noise))
    prior = np.full((360,2), 1/720.)
    ideals = []
    for t,x in enumerate(obs):
        z = engine.circ_diff(x, grid)[:,None] / noise
        likelihood = np.exp(-.5*z*z)/noise
        post = prior * likelihood
        post /= post.sum()
        with np.errstate(all="ignore"):
            prior = (drift @ post) @ switch
            utility = prior.ravel() @ reward
        ideals.append(.1*(utility.argmax()//2))
        if t==0 and power!=1:
            kernel = np.exp(-.5*power*z*z)
            post = (kernel/kernel.sum(0))*post.sum(0)
            with np.errstate(all="ignore"):
                prior = (drift @ post) @ switch
    return np.array(ideals)


def numerical_checks():
    obs = np.array([351.4, 30.7, 40.2, 4.8, 6.3, 338.2, 12.4, 66.3])
    differences = []
    trajectory = {}
    for lo, hi in [(17,17),(8,16)]:
        for p in (1,4,.25):
            ideal = targets(obs[None],lo,hi,p)[0]
            expected = oracle(obs,lo,hi,p)
            diff = abs(engine.circ_diff(ideal, expected))
            differences.extend(diff)
            trajectory[f"{lo}_{hi}_{p}"] = ideal.tolist()
        second = [trajectory[f"{lo}_{hi}_{p}"][1] for p in (4,1,.25)]
        assert np.all(np.diff(engine.circ_diff(second,obs[0]))>0)
    assert max(differences)<1e-8
    return dict(oracle_targets_checked=len(differences), oracle_max_error_deg=float(max(differences)),
                synthetic_beams_deg=obs.tolist(), synthetic_trajectories_deg=trajectory)


def score(trials, data, ideal, params, motor=1.):
    d = engine.circ_diff(ideal[None,:,:-1], data.paddle[:,:,:-1])
    inside = np.sign(d)*np.minimum(abs(d),trials.half)
    aim, names = tolerance.aim(trials, inside, d-inside)
    # Scalar operates on executed participants' intended displacements after
    # the ordinary A2 edge and recent-action terms, before minimum execution.
    aim[:,:,1:6,:] *= motor
    model = rule.Rule(*tolerance.gate(trials), aim, names, execution="minimum")
    theta = rule.inner(model,[params[k] for k in model.names])
    return rule.log_density(model,theta,model.rows(0,BLOCKS,trials)).reshape(15,99)


def paired(delta, mask=None):
    if mask is None:
        mask=np.ones(delta.shape,dtype=bool)
    mask=np.broadcast_to(mask,delta.shape)
    count=mask.sum(axis=(1,2))
    means=np.divide(np.where(mask,delta,0).sum(axis=(1,2)),count,
                    out=np.full(len(count),np.nan),where=count>0)
    x=means[np.isfinite(means)]
    sem=x.std(ddof=1)/np.sqrt(len(x))
    width=student_t.ppf(.975,len(x)-1)*sem
    p=2*student_t.sf(abs(x.mean()/sem),len(x)-1) if sem>0 else 1.
    return dict(mean=float(x.mean()),sem=float(sem),ci95=[float(x.mean()-width),float(x.mean()+width)],
                p=float(p),better=int((x < -1e-10).sum()),worse=int((x > 1e-10).sum()),
                ties=int((abs(x)<=1e-10).sum()),people=len(x),trials=int(count.sum()),
                participant_deltas=[float(v) if np.isfinite(v) else None for v in means])


def summarize(data,arrays):
    which=np.arange(99)
    later=(which>=2)&(which<=5)
    tr=rule.Trials(data)
    summary={}
    for env in ENVIRONMENTS:
        a={arm:arrays[f"{env}_{arm}_lp"] for arm in ARMS}
        diffs={"sharp_vs_action_later":(a["action"]-a["sharp"],later),
               "sharp_vs_calibrated_second":(a["calibrated"]-a["sharp"],which==1),
               "broad_vs_calibrated_second":(a["calibrated"]-a["broad"],which==1),
               "broad_vs_calibrated_later":(a["calibrated"]-a["broad"],later),
               "sharp_vs_action_all":(a["action"]-a["sharp"],None),
               "sharp_vs_calibrated_all":(a["calibrated"]-a["sharp"],None),
               "broad_vs_calibrated_all":(a["calibrated"]-a["broad"],None)}
        dl=a["action"]-a["sharp"]
        for name,mask in [("previous_move",tr.moved_last>0),("previous_stay",tr.moved_last==0),
                          ("wide",tr.wide>0),("narrow",tr.wide==0)]:
            diffs[name]=(dl,later&mask)
        motor=arrays[f"{env}_action_motor_lp"]-arrays[f"{env}_sharp_motor_lp"]
        diffs["early_motor_adjusted_later"]=(motor,later)
        diffs["motor_control_vs_calibrated_later"]=(a["calibrated"]-arrays[f"{env}_calibrated_motor_lp"],later)
        effects={k:paired(d,m) for k,(d,m) in diffs.items()}
        sep=abs(engine.circ_diff(arrays[f"{env}_sharp_target"],arrays[f"{env}_calibrated_target"]))
        effects["target_separation_deg"]={}
        for name,mask in [("second",which==1),("later",later)]:
            x=sep[:,:,mask]
            effects["target_separation_deg"][name]=dict(mean=float(x.mean()),
                 median=float(np.median(x)), percentiles_25_75=np.percentile(x,[25,75]).tolist(),
                 fraction_at_least_one_degree=float((x>=1-1e-8).mean()),
                 fraction_exact_tie=float((x<1e-8).mean()))
        effects["loss_by_arm"]={arm:{k:float(-lp[:,:,m].mean()) for k,m in
                                     [("second",which==1),("later",later),("all",which>=0)]}
                                for arm,lp in a.items()}
        summary[env]=effects
    return summary


def main():
    checks=numerical_checks()
    data=engine.load_data()
    archive=json.loads((ARCHIVE/"results.json").read_text())
    destination={}
    for env in ENVIRONMENTS:
        for arm in ARMS:
            for suffix in ["lp","target"] + (["motor_lp"] if arm!="broad" else []):
                destination[f"{env}_{arm}_{suffix}"]=np.full((30,15,99),np.nan)
    rows=[]
    max_error=0.
    with np.load(ARCHIVE/"heldout.npz") as archived:
        for s,sid in enumerate(data.ids):
            d=engine.Data([sid],*(a[s:s+1] for a in (data.obs,data.paddle,data.width,data.hit)))
            trials=rule.Trials(d)
            bank={}
            entry={"participant":sid,"fits":[]}
            for env in ENVIRONMENTS:
                for f,fit in enumerate(archive["subjects"][s]["A2"][env]["folds"]):
                    assert sid==archive["subjects"][s]["subject"]
                    test=np.asarray(fit["test_blocks"])
                    train=BLOCKS[BLOCKS%5!=f]
                    np.testing.assert_array_equal(test,BLOCKS[BLOCKS%5==f])
                    lo,hi=fit["noise_sd_low"],fit["noise_sd_high"]
                    if (lo,hi) not in bank:
                        c,h,b=(targets(d.obs[0],lo,hi,p) for p in (1,4,.25))
                        ac=c.copy()
                        ac[:,1]=h[:,1]
                        assert np.array_equal(c[:,0],h[:,0]) and np.array_equal(c[:,0],b[:,0])
                        bank[lo,hi]=dict(calibrated=c,sharp=h,broad=b,action=ac)
                    ideals=bank[lo,hi]
                    def motor_loss(k):
                        lp=score(trials,d,ideals["calibrated"],fit["params"],k)
                        return -lp[train,1:6].mean()
                    losses=[motor_loss(k) for k in MOTOR]
                    motor=MOTOR[np.argmin(losses)]
                    entry["fits"].append(dict(environment=env,fold=f,low=lo,high=hi,
                            test_blocks=test.tolist(),motor=motor,train_motor_losses=losses,
                            response_params=fit["params"]))
                    for arm,ideal in ideals.items():
                        prefix=f"{env}_{arm}"
                        lp=score(trials,d,ideal,fit["params"])
                        destination[prefix+"_lp"][s,test]=lp[test]
                        destination[prefix+"_target"][s,test]=ideal[test,:-1]
                        if arm!="broad":
                            destination[prefix+"_motor_lp"][s,test]=score(trials,d,ideal,fit["params"],motor)[test]
                        if arm=="calibrated":
                            max_error=max(max_error,float(abs(lp[test]-archived["A2_"+env][s,test]).max()))
            rows.append(entry)
    checks["archive_lp_max_abs_error"]=max_error
    assert max_error<1e-9,max_error
    assert all(np.all(np.isfinite(v)) for v in destination.values())
    for env in ENVIRONMENTS:
        for suffix in ("lp","target","motor_lp"):
            sharp=destination[f"{env}_sharp_{suffix}"]
            act=destination[f"{env}_action_{suffix}"]
            base=destination[f"{env}_calibrated_{suffix}"]
            np.testing.assert_array_equal(sharp[:,:,:2],act[:,:,:2])
            np.testing.assert_array_equal(act[:,:,2:],base[:,:,2:])
    summary=summarize(data,destination)
    np.savez_compressed(HERE/"heldout.npz",subjects=np.array(data.ids),**destination)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,checks=checks,subjects=rows),
                                                indent=1,allow_nan=False)+"\n")
    for env,x in summary.items():
        print(env, [(k,round(x[k]["mean"],6),round(x[k]["sem"],6)) for k in
                   ["sharp_vs_action_later","sharp_vs_calibrated_second","early_motor_adjusted_later"]])


if __name__=="__main__":
    main()
