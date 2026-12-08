"""Replay exactly the same full-paddle prior under the rich trained action decoder."""
from pathlib import Path
import ctypes
import importlib.util
import json
import os
import sys
import tempfile
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

HERE=Path(__file__).resolve().parent
WORK=HERE/".work"; WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent))
import evaluate as own
import transient as tr
spec=importlib.util.spec_from_file_location("reconstruction_decoder",HERE.parents[1]/"precision_reconstruction/fit.py")
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
own.WORK=own.e.WORK=own.e.engine.BUILD_DIR=p.WORK=p.rich.WORK=p.rich.engine.BUILD_DIR=WORK
tempfile.tempdir=str(WORK)
for k in ("TMPDIR","TMP","TEMP","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH","JOBLIB_TEMP_FOLDER","MPLCONFIGDIR"):
    os.environ[k]=str(WORK)
import numpy as np
from scipy.special import i0e,i1e

ARMS=("orthodox","literal","literal_current","selected","selected_current")
SETTINGS=("fixed","profiled")
SDS=(2.,3.,5.,8.,12.,17.,25.,40.,60.)

def conditional_center(raw,packed,x,delta):
    """Conditional circular mean among the three moving emissions under prospective weights."""
    alt=raw.copy()
    inside=np.clip(delta,-packed[...,1],packed[...,1])
    alt[...,6]=inside;alt[...,7]=delta-inside;alt[...,8]=packed[...,2]*inside;alt[...,11]=delta
    parts=p.rich.distribution(alt,x,8)
    summ=np.zeros(delta.shape,complex)
    for j,(_,mu,k) in enumerate(parts[1:],start=1):
        summ+=np.exp(packed[...,3+j])*i1e(k)/i0e(k)*np.exp(1j*np.deg2rad(mu))
    return np.rad2deg(np.angle(summ))

def subject(s):
    data=p.rich.inputs()[0];ap,anchors,arch=p.archive();obs,pad=data.obs[s,:,:-1],data.paddle[s,:,:-1]
    @lru_cache(None)
    def target(sd,r,durable):
        return p.circ((own.aims(obs,pad,sd,r) if durable else tr.targets(obs,pad,sd,r)),pad)
    vals={k+"_"+setting+"_"+a:np.empty((15,99)) for k in ("ll","target","landing") for setting in SETTINGS for a in ARMS}
    records=[]
    for f,rec in enumerate(ap[s]["folds"]):
        idx=np.arange(15)%5==f
        assert rec["test_blocks"]==list(np.flatnonzero(idx))
        orig=rec["noise_sd"];h=anchors[s*5+f]["models"]["paddle"]
        x=np.array(rec["theta"]);x[15]=h["gain"]
        raw=p.rich.features(s,orig)[0]
        packed=p.prepare(s,f,raw,x,h)[0]
        best={};err=0.
        for sd in dict.fromkeys((orig,*SDS)):
            for r in (0.,.25,.5,.75,1.):
                for durable in ((True,) if r==0 else (True,False)):
                    tar=target(sd,r,durable).copy()
                    tar[:,0]=raw[:,0,11]
                    ll=p.logs(packed,tar,x,x[15])
                    trll=float(ll[~idx].sum())
                    if sd==orig and r==0:
                        err=float(np.max(abs(ll[idx]-arch[s,idx])))
                        assert err<1e-8
                    names=(["orthodox","selected","selected_current"] if r==0 else ["selected" if durable else "selected_current"])
                    if r==1:
                        names.append("literal" if durable else "literal_current")
                    for setting in (SETTINGS if sd==orig else ("profiled",)):
                        for a in names:
                            k=setting+"_"+a
                            if k not in best or trll>best[k]["train_ll"]+1e-9:
                                best[k]=dict(sd=sd,r=r,train_ll=trll,heldout_loss=float(-ll[idx].mean()))
                                vals["ll_"+k][idx]=ll[idx];vals["target_"+k][idx]=tar[idx]
        for k in best:
            delta=vals["target_"+k][idx]
            vals["landing_"+k][idx]=conditional_center(raw[idx],packed[idx],x,delta)
            assert max(abs(vals["ll_"+k][idx,0]-arch[s,idx,0]))<1e-8
        records.append(dict(fold=f,archive_replay=err,test_blocks=rec["test_blocks"],models=best))
    p.write(WORK/f"person-{s}.json",dict(subject=data.ids[s],folds=records))
    np.savez_compressed(WORK/f"person-{s}.npz",**vals)

if __name__=="__main__":
    p.native();own.native();tr.native();p.rich.engine.library();p.rich.inputs()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(subject,range(30)))
    people=[json.loads((WORK/f"person-{s}.json").read_text()) for s in range(30)]
    vals={k:np.stack([np.load(WORK/f"person-{s}.npz")[k] for s in range(30)]) for k in np.load(WORK/"person-0.npz").files}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in vals.values())
    ds={};dist={}
    pairs=[("literal","orthodox"),("literal_current","orthodox"),("selected","orthodox"),("selected_current","orthodox"),
           ("literal","literal_current"),("selected","selected_current")]
    for setting in SETTINGS:
        for a,b in pairs:
            k=setting+"_"+a+"_over_"+b
            ds[k]=p.paired((vals["ll_"+setting+"_"+a]-vals["ll_"+setting+"_"+b]).mean((1,2)))
            dist[k]={}
            for kind in ("target","landing"):
                d=abs(p.circ(vals[kind+"_"+setting+"_"+a],vals[kind+"_"+setting+"_"+b]))
                dist[k][kind]=dict(mean=float(d.mean()),median=float(np.median(d)),p90=float(np.quantile(d,.9)),over1=int((d>1).sum()))
    out=dict(means={k[3:]:float(-v.mean()) for k,v in vals.items() if k.startswith("ll_")},contrasts=ds,separation=dist,subjects=people)
    p.write(HERE/"results.json",out)
    np.savez_compressed(HERE/"heldout.npz",subjects=[r["subject"] for r in people],**vals)
    print(out["means"],ds["fixed_literal_over_orthodox"])
