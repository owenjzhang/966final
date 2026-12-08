"""Post hoc transient-centered response rival with orthodox long-term memory."""
import evaluate as m
import ctypes
from functools import lru_cache
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np

@lru_cache(None)
def native():
    src = m.HERE/"transient.cpp"
    lib = m.WORK/"transient.dylib"
    if not lib.exists() or max(p.stat().st_mtime for p in (src,m.BAYES/"core/learner.hpp",m.BAYES/"core/fft360.hpp"))>lib.stat().st_mtime:
        subprocess.run([*m.e.engine.COMPILE, "-fno-access-control", "-I", str(m.BAYES/"core"),str(src),"-o",str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).transient
    fn.argtypes=m.native().argtypes
    fn.restype=ctypes.c_int
    return fn

def targets(obs,paddle,sd,r):
    out=np.empty(obs.shape)
    rc=native()(np.ascontiguousarray(obs),np.ascontiguousarray(paddle),obs.size//obs.shape[-1],obs.shape[-1],sd,15.,r,out)
    assert rc==0
    return out

def subject(s):
    data,arch=m.e.inputs()
    obs,pad=data.obs[s],data.paddle[s]
    raw=json.loads((m.WORK/f"person-{s}.json").read_text())
    @lru_cache(None)
    def b(sd,r):
        return targets(obs,pad,sd,r)
    saved={k:np.empty((15,99)) for k in ("ll","belief","landing")}
    folds=[]
    for f,fold in enumerate(raw["folds"]):
        test=np.arange(15)%5==f
        old=arch[s]["folds"][f]
        gate=old["params"]
        base=m.e.initial(gate)
        old_prof={x["sd"]:x for x in m.previous()[s]["folds"][f]["training_profile"]}
        best=fold["models"]["action_only"].copy()
        for sd,r,_,_ in fold["profile"]:
            if r==0:
                continue
            feat=m.e.features(obs,pad,b(sd,r),gate)
            rows=np.ascontiguousarray(feat[~test].reshape(-1,4))
            _,(ll,x)=m.fit_pair(rows,base,old_prof.get(sd))
            if ll>best["train_ll"]+1e-9:
                best=dict(sd=sd,r=r,theta=x.tolist(),train_ll=ll)
        aim=b(best["sd"],best["r"])[test]
        feat=m.e.features(obs[test],pad[test],aim,gate)
        ll=m.e.score(feat,np.array(best["theta"]))[2].reshape(3,99)
        saved["ll"][test]=ll
        saved["belief"][test]=aim[:,:-1]
        saved["landing"][test]=(pad[test,:-1]+best["theta"][0]*feat[:,:,1])%360
        folds.append({**best,"heldout_loss":float(-ll.mean()),"test_blocks":fold["test_blocks"]})
    m.e.save_json(m.WORK/f"transient-{s}.json",dict(subject=data.ids[s],folds=folds))
    np.savez_compressed(m.WORK/f"transient-{s}.npz",**saved)

if __name__=="__main__":
    native()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(subject,[i for i in range(30) if not (m.WORK/f"transient-{i}.npz").exists()]))
    people=[json.loads((m.WORK/f"transient-{i}.json").read_text()) for i in range(30)]
    vals={k:np.stack([np.load(m.WORK/f"transient-{i}.npz")[k] for i in range(30)]) for k in ("ll","belief","landing")}
    np.savez_compressed(m.HERE/"transient_heldout.npz",subjects=m.e.inputs()[0].ids,**vals)
    joint=np.load(m.HERE/"heldout.npz")["ll_joint"]
    out=dict(mean_loss=float(-vals["ll"].mean()),joint_over_transient=m.paired((joint-vals["ll"]).mean((1,2))),subjects=people)
    m.e.save_json(m.HERE/"transient_results.json",out)
    print(out["mean_loss"],out["joint_over_transient"])
