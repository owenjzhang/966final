"""Blocked cross-validation of choice-conditioned sensory likelihood powers."""
import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WORK = HERE / ".build"
BAYES = HERE.parents[2]
WORK.mkdir(exist_ok=True)
for key in ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[key] = str(WORK)
tempfile.tempdir = str(WORK)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BAYES))
import numpy as np
from core import engine

engine.BUILD_DIR = WORK
ARMS = ("ordinary", "confirmation", "immediate", "reverse", "robust", "environment", "motor")
AMPLITUDES = (.5, 1.)
FOLDS = np.arange(15) % 5


@lru_cache(None)
def native():
    src = HERE / "confirmation.cpp"
    libpath = WORK / "confirmation.dylib"
    sources = [src, *(BAYES/"core"/f for f in engine.SOURCES)]
    if not libpath.exists() or libpath.stat().st_mtime < max(s.stat().st_mtime for s in sources):
        subprocess.run([*engine.COMPILE, "-fno-access-control", "-I", str(BAYES/"core"),
                        str(src), "-o", str(libpath)], check=True)
    lib = ctypes.CDLL(str(libpath))
    v = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i,d = ctypes.c_int,ctypes.c_double
    lib.histories.argtypes=[v,v,i,i,d,i,v]
    lib.paper_fits.argtypes=[v,v,v,i,i,v,v]
    lib.histories.restype = lib.paper_fits.restype = None
    return lib


def directions(obs, paddle, aim):
    def arc(x,y):
        d = engine.circ_diff(x,y)
        return np.where(np.isclose(abs(d),180.,rtol=0,atol=1e-9),0.,d)
    c,e,v,m = (np.zeros_like(obs) for _ in range(4))
    e[:,1:] = arc(obs[:,1:],aim[:,:-1])
    c[:,1:] = arc(paddle[:,1:],aim[:,:-1])
    v[:,2:] = arc(aim[:,1:-1],aim[:,:-2])
    m[:,1:] = arc(paddle[:,1:],paddle[:,:-1])
    scale=lambda x,k:np.clip(x/k,-1,1)
    innovation=scale(e,20)
    choice=scale(c,15)*innovation
    gates=dict(confirmation=choice,immediate=choice,reverse=-choice,robust=-abs(innovation),
               motor=scale(m,15)*innovation,environment=scale(v,15)*innovation)
    return gates,c,e,m


def history(obs,sd,power,immediate=False):
    out=np.empty_like(obs)
    native().histories(obs,np.ascontiguousarray(power),*obs.shape,sd,immediate,out)
    assert np.isfinite(out).all()
    return out


def fit_person(data, idx, record):
    obs,paddle=data.obs[idx],data.paddle[idx]
    assert data.ids[idx]==record["subject"]
    @lru_cache(None)
    def reference(sd):
        aim=history(obs,sd,np.ones_like(obs))
        return (aim,*directions(obs,paddle,aim))
    @lru_cache(None)
    def fit(sd,arm,a):
        aim,gates,*_=reference(sd)
        if a:
            aim=history(obs,sd,np.exp2(a*gates[arm]),arm=="immediate")
        train,params=np.empty(5),np.empty((5,3))
        native().paper_fits(obs,paddle,aim,*obs.shape,train,params)
        return aim,train,params

    logs={arm:np.empty((15,99)) for arm in (*ARMS,"immediate_common")}
    features={k:np.empty((15,99)) for k in ("choice_gate","motor_gate","choice_offset","innovation","previous_move","aim_confirmation","aim_immediate_common")}
    folds=[]
    for f, archived in enumerate(record["folds"]):
        test=np.flatnonzero(FOLDS==f)
        assert test.tolist()==archived["test_blocks"]
        sd0=archived["noise_sd"]
        pars0=[archived["params"][k] for k in engine.PARAM_NAMES]
        options={arm:(archived["train_log_likelihood"],sd0,0.,pars0) for arm in ARMS}
        for sd in dict.fromkeys((sd0,10.,30.)):
            _,ll,pars=fit(sd,"ordinary",0.)
            for arm in ARMS:
                if ll[f]>options[arm][0]+1e-7:
                    options[arm]=(ll[f],sd,0.,pars[f].tolist())
            for arm in ARMS[1:]:
                for a in AMPLITUDES:
                    _,ll,pars=fit(sd,arm,a)
                    if ll[f]>options[arm][0]+1e-7:
                        options[arm]=(ll[f],sd,a,pars[f].tolist())
        _,sd,a,pars=options["confirmation"]
        options["immediate_common"]=(None,sd,a,pars)
        _,gates,c,e,m=reference(sd)
        for name,arr in zip(("choice_gate","motor_gate","choice_offset","innovation","previous_move"),
                            (gates["confirmation"],gates["motor"],c,e,m)):
            features[name][test]=arr[test,:-1]
        row={}
        for arm,(ll,sd,a,pars) in options.items():
            label="immediate" if arm=="immediate_common" else arm
            aim=fit(sd,label if a else "ordinary",a)[0]
            scored=np.stack([engine.block_log_likelihood(o,p,h,pars) for o,p,h in zip(obs,paddle,aim)])
            assert np.isfinite(scored).all()
            if ll is not None:
                assert abs(scored[FOLDS!=f].sum()-ll)<2e-5
            if arm in ("confirmation","immediate_common"):
                features["aim_"+arm][test]=aim[test,:-1]
            logs[arm][test]=scored[test]
            row[arm]=dict(noise_sd=sd,a=a,params=pars,train_ll=ll,heldout_nll=-float(scored[test].mean()))
        folds.append(dict(fold=f,test_blocks=test.tolist(),models=row))
        original=reference(sd0)[0]
        check=np.stack([engine.block_log_likelihood(obs[b],paddle[b],original[b],pars0) for b in test])
        assert abs(-check.mean()-archived["heldout_log_loss"])<1e-8
    np.savez_compressed(WORK/f"{idx:02}.npz",**logs,**features)
    (WORK/f"{idx:02}.json").write_text(json.dumps(dict(subject=data.ids[idx],folds=folds),allow_nan=False))
    fit.cache_clear()
    reference.cache_clear()


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--resume",action="store_true")
    p.add_argument("--person",type=int)
    args=p.parse_args()
    data=engine.load_data()
    rows=json.loads((BAYES/"models/constant_noise/results.json").read_text())["subjects"]
    for idx in range(30) if args.person is None else [args.person]:
        if not (args.resume and (WORK/f"{idx:02}.json").exists()):
            fit_person(data,idx,rows[idx])
        print(f"Completed {idx+1}/30",flush=True)
    if args.person is None:
        from report import report
        report(data)

if __name__=="__main__":
    main()
