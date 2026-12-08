"""Blocked, participant-wise test of accumulating signed errors before an action."""
from collections import defaultdict
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
for k in ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[k] = str(WORK)
tempfile.tempdir = str(WORK)
sys.path.insert(0, str(BAYES))
import numpy as np
from scipy.special import erf
from scipy.stats import t as tdist
from core import engine

engine.BUILD_DIR = WORK
ARMS = ("ordinary", "signed", "duration", "unsigned", "frozen_zero")
WEIGHTS = [0, .0625, .125, .25, .4, .6, .8, 1.]
DURATION = [0, -.125, .125, -.25, .25, -.5, .5, -1., 1.]
SETTINGS = [("ordinary", 0)] + [(arm, a) for arm in ARMS[1:4]
                                  for a in (DURATION if arm == "duration" else WEIGHTS)[1:]]
ORDINARY = ("ordinary", 0)


def native():
    dest = WORK / "threshold.dylib"
    src = HERE / "threshold.cpp"
    if not dest.exists() or dest.stat().st_mtime < max(p.stat().st_mtime for p in [src, BAYES/"core/response.hpp"]):
        subprocess.run([*engine.COMPILE, "-I", str(BAYES/"core"), str(src), "-o", str(dest)], check=True)
    lib = ctypes.CDLL(str(dest))
    f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.training_fit.argtypes = [f, f, f, ctypes.c_int, f]
    lib.training_fit.restype = ctypes.c_double
    lib.score.argtypes = [f, f, f, ctypes.c_int, f, f]
    lib.score.restype = None
    lib.components.argtypes = [f, f, f, ctypes.c_int, f, f]
    lib.components.restype = None
    return lib


def histories(obs, paddle):
    d = engine.circ_diff(obs, paddle)
    changed = np.abs(engine.circ_diff(paddle[:, 1:], paddle[:, :-1])) > 1e-9
    h, mag, u = (np.zeros_like(d) for _ in range(3))
    count = np.zeros_like(d, int)
    for t in range(1, d.shape[1]):
        stayed = ~changed[:, t-1]
        h[:, t] = stayed * .5 * (h[:, t-1] + d[:, t-1])
        mag[:, t] = stayed * .5 * (mag[:, t-1] + abs(d[:, t-1]))
        u[:, t] = stayed * .5 * (u[:, t-1] + 1.)
        count[:, t] = stayed * (count[:, t-1] + 1)
    return d, h, mag, u, count


def gate_input(arm, a, hist):
    d, h, mag, u, _ = hist
    if arm == "duration":
        value = abs(d) * np.exp2(a * u)
    elif arm == "unsigned":
        value = abs(d) + a * mag
    else:
        value = abs(d + a * h)
    return np.minimum(value, 180.)


def checks():
    p = np.array([[350., 350., 350., 20., 20.]])
    o = np.array([[10., 10., 330., 22., 30.]])
    hist = histories(o,p)
    np.testing.assert_allclose(hist[1], [[0.,10.,15.,0.,1.]])
    np.testing.assert_allclose(gate_input("signed",1.,hist), [[20.,30.,5.,2.,11.]])
    np.testing.assert_allclose(gate_input("unsigned",1.,hist), [[20.,30.,35.,2.,11.]])
    for a in WEIGHTS:
        np.testing.assert_allclose(gate_input("signed",a,hist), gate_input("signed",a,histories((o+103)%360,(p+103)%360)))
        np.testing.assert_allclose(gate_input("signed",a,hist), gate_input("signed",a,histories((-o)%360,(-p)%360)))
    for stop in range(o.shape[1]-1):
        oc, pc = o.copy(), p.copy()
        oc[:, stop+1:] = 205.
        pc[:, stop+1:] = 18.
        for name,a in SETTINGS:
            np.testing.assert_allclose(gate_input(name,a,hist)[:,:stop+1],
                                       gate_input(name,a,histories(oc,pc))[:,:stop+1])
    return dict(signed_sequence_deg=gate_input("signed",1.,hist).tolist()[0],
                unsigned_sequence_deg=gate_input("unsigned",1.,hist).tolist()[0],
                rotation_reflection_and_future_perturbations="passed")


def gates(e, pars):
    sig, lapse, _ = pars
    return (1-lapse) * erf(e/(sig*np.sqrt(2))) / erf(180/(sig*np.sqrt(2)))


def run_person(lib, data, idx, archived):
    obs = data.obs[idx]
    paddle = data.paddle[idx]
    identifier = data.ids[idx]
    assert identifier == archived["subject"]
    hist = histories(obs, paddle)
    errors = {k:np.ascontiguousarray(gate_input(*k,hist)[:,:-1]) for k in SETTINGS}
    d, _, _, _, count = hist
    current = np.ascontiguousarray(paddle[:,:-1])
    nxt = np.ascontiguousarray(paddle[:,1:])
    moved = abs(engine.circ_diff(nxt,current)) > 1e-9
    arrays = {k:np.full(current.shape,np.nan) for k in (*ARMS, *["gate_"+arm for arm in ARMS])}
    arrays.update(moved=moved, error_deg=d[:,:-1], stay_count=count[:,:-1], matched=np.zeros_like(current,np.int8))
    cells = defaultdict(lambda:[[],[]])
    for b,t in zip(*np.where((count[:,:-1] > 0) & (d[:,:-1] != 0))):
        previous, now = d[b,t-1], d[b,t]
        if previous == 0:
            continue
        key=(data.width[idx,b,t],data.hit[idx,b,t],min(count[b,t],2),int(abs(previous)//5),int(abs(now)//5))
        cells[key][int(previous*now>0)].append((b,t))
    for alternating,same in cells.values():
        for l,r in zip(alternating,same):
            arrays["matched"][l] = 1
            arrays["matched"][r] = 2

    cond = np.zeros(obs.shape[1], np.uint8)
    # Holding only one participant's predictions avoids repeating shared SD settings across folds.
    components = {}
    def at(sd):
        if sd not in components:
            ideal = np.array([engine.ideal_locations(block,cond,engine.constant_noise(sd)) for block in obs])
            cos,stay = np.empty_like(nxt), np.empty_like(nxt)
            lib.components(current,nxt,np.ascontiguousarray(ideal[:,:-1]),nxt.size,stay,cos)
            components[sd]=stay,cos,ideal
        return components[sd]

    def evaluate(setting,sd,pars):
        stay,cos,_=at(sd)
        e=errors[setting]
        lp=np.empty_like(nxt)
        lib.score(e,stay,cos,e.size,np.asarray(pars,float),lp)
        return lp,gates(e,pars)

    records=[]
    maxerr=0.
    max_fit_error=0.
    for f,base in enumerate(archived["folds"]):
        test=np.arange(f,len(paddle),5)
        train=np.setdiff1d(np.arange(len(paddle)),test)
        assert base["test_blocks"]==test.tolist() and len(train)==12 and len(test)==3
        sd0=base["noise_sd"]
        pars0=[base["params"][k] for k in engine.PARAM_NAMES]
        seed=(base["train_log_likelihood"],ORDINARY,sd0,pars0)
        best={arm:seed for arm in ARMS[:-1]}
        train_error={k:np.ascontiguousarray(v[train]) for k,v in errors.items()}
        for sd in dict.fromkeys(float(np.clip(sd0*2**p,2,60)) for p in [0.,-.25,.25,-.5,.5]):
            stay,cos,_=at(sd)
            st,cs=np.ascontiguousarray(stay[train]),np.ascontiguousarray(cos[train])
            for setting,e in train_error.items():
                pars=np.empty(3)
                ll=lib.training_fit(e,st,cs,e.size,pars)
                if not np.isfinite(ll):
                    raise ArithmeticError((identifier,f,sd,setting))
                for arm in (ARMS[1:4] if setting==ORDINARY else [setting[0]]):
                    if ll > best[arm][0]+1e-8:
                        best[arm]=(ll,setting,sd,pars.tolist())
        _,_,sd,pars=best["signed"]
        best["frozen_zero"]=(None,ORDINARY,sd,pars)
        row={"test_blocks":test.tolist()}
        for arm in ARMS:
            training,setting,sd,pars=best[arm]
            lp,g=evaluate(setting,sd,pars)
            if training is not None:
                dif=abs(training-lp[train].sum())
                max_fit_error=max(max_fit_error,dif)
                assert dif<2e-6,(arm,dif)
            arrays[arm][test],arrays["gate_"+arm][test]=lp[test],g[test]
            row[arm]=dict(noise_sd=sd,weight=setting[1],params=dict(zip(engine.PARAM_NAMES,pars)),
                          train_log_likelihood=float(lp[train].sum()),heldout_log_loss=float(-lp[test].mean()))
            if arm=="ordinary":
                independent = np.array([engine.block_log_likelihood(o,p,i,pars) for o,p,i in zip(obs,paddle,at(sd)[2])])
                maxerr=max(maxerr,np.max(abs(lp-independent)),abs(-lp[test].mean()-base["heldout_log_loss"]))
                assert maxerr<1e-8
        records.append(row)
    for a in arrays.values():
        assert np.isfinite(a).all()
    out=dict(subject=identifier,folds=records,loss={k:float(-arrays[k].mean()) for k in ARMS},
             max_archive_or_core_error=float(maxerr),max_train_rescore_error=float(max_fit_error))
    return out,arrays


def paired(x):
    x=np.asarray(x)
    n=len(x)
    mean=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(n))
    q=float(tdist.ppf(.975,n-1))
    return dict(mean=mean,se=se,ci95=[mean-q*se,mean+q*se],p_two_sided=float(2*tdist.sf(abs(mean/se),n-1)) if se else None,
                positive=int((x>1e-10).sum()),negative=int((x< -1e-10).sum()),tied=int((abs(x)<=1e-10).sum()))


def main():
    validation=checks()
    lib=native()
    archive=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    data=engine.load_data()
    assert data.obs.shape==(30,15,100)
    participants=[]
    arrays=defaultdict(list)
    for idx,arch in enumerate(archive):
        result,trial=run_person(lib,data,idx,arch)
        participants.append(result)
        for k,v in trial.items():
            arrays[k].append(v)
        print(f"Participant {idx+1}/{len(archive)}",flush=True)
    a={k:np.stack(v) for k,v in arrays.items()}
    assert a["ordinary"].size==44550
    loss={arm:float(-a[arm].mean()) for arm in ARMS}
    assert abs(loss["ordinary"]-3.48538373699)<2e-10
    improvement={f"{t}_over_{r}":paired((a[t]-a[r]).mean((1,2))) for t,r in
                 [("signed","ordinary"),("signed","duration"),("signed","unsigned"),("signed","frozen_zero"),
                  ("duration","ordinary"),("unsigned","ordinary")]}
    subgroup={}
    for label in (1,2):
        mask=a["matched"]==label
        subgroup["same" if label==2 else "alternating"]=dict(n=int(mask.sum()),
            observed_move=float(a["moved"][mask].mean()),mean_abs_error_deg=float(abs(a["error_deg"][mask]).mean()),
            fitted_gate={arm:float(a["gate_"+arm][mask].mean()) for arm in ARMS},
            signed_over_duration=float((a["signed"]-a["duration"])[mask].mean()))
    matched_rate=[]
    for i in range(len(participants)):
        labels=a["matched"][i]
        if np.any(labels==1):
            matched_rate.append(float(a["moved"][i][labels==2].mean()-a["moved"][i][labels==1].mean()))
    subgroup["same_minus_alternating_move_rate_by_participant"]=paired(matched_rate)
    output=dict(n=44550,mean_loss=loss,improvement=improvement,matched=subgroup,subjects=participants,checks=validation)
    np.savez_compressed(HERE/"heldout.npz",subjects=data.ids,**a)
    (HERE/"results.json").write_text(json.dumps(output,indent=1,allow_nan=False)+"\n")
    print(json.dumps(dict(mean_loss=loss,improvement=improvement,matched=subgroup),indent=2))


if __name__=="__main__":
    main()
