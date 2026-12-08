"""Cross-validate the change in gain that would have caught the preceding beam."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
BUILD=HERE/".build"
BUILD.mkdir(exist_ok=True)
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
for key in ("TMPDIR","XDG_CACHE_HOME","CLANG_MODULE_CACHE_PATH"):
    os.environ[key]=str(BUILD)
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent))
import numpy as np
import common as c

BGRID=(0.,-.5,.5,-1.,1.)
KGRID=(0.,.5,-.5,1.,-1.)
ARMS=("neutral","rival","candidate","reverse","free","angular","immediate","frozen_immediate","delayed")
TOL=1e-9


def cue(obs,paddle,width):
    g=c.features(obs,paddle,width)
    B=np.zeros_like(g["size"],dtype=float)
    B[...,2:]=c.circ(obs[...,:-3],paddle[...,:-3])
    D,U=g["prior_move"],g["u"]
    opportunity=abs(B)
    eligible=g["eligible"]&(opportunity>=1.)&(opportunity<180.-TOL)&(D*B>0)
    sign=np.where(eligible,g["sign"],0)
    scale=np.where(eligible,opportunity,1.)
    lo=np.maximum(0.,abs(U)-g["half"])/scale
    hi=np.minimum(180.,abs(U)+g["half"])/scale
    gain=abs(D)/scale
    raw=np.where(eligible,gain-np.clip(gain,lo,hi),0.)
    residual=abs(raw)*opportunity
    z=np.minimum(1.,residual/np.maximum(10.,opportunity))
    assert np.max(abs(np.where(eligible,residual-g["size"],0.)))<1e-7
    assert not np.any(eligible&(np.sign(raw)!=sign)&(residual>1e-8))
    return dict(sign=sign,z=z,angular_magnitude=np.minimum(1.,residual/30.),
                opportunity=opportunity,motion=abs(D),needed_deg=residual,gain=np.where(eligible,gain,0),
                gain_low=np.where(eligible,lo,0),gain_high=np.where(eligible,hi,0),raw_mismatch=raw,
                common_sign=g["sign"],half=g["half"],directed_old_beam=B,
                old_correction=np.sign(g["error"])*np.minimum(30.,residual))


def fit_person(index,data,archive):
    obs,p,w=data.obs[index],data.paddle[index],data.width[index]
    assert data.ids[index]==archive["subject"]
    v=cue(obs,p,w)
    z,sign=v["z"],v["sign"]
    @lru_cache(None)
    def traj(sd,kind,b,k):
        mag=v["angular_magnitude"] if kind=="angular" else z
        full=np.exp2(mag*(b+k*sign))
        retain=np.exp2(b*mag) if kind=="immediate" and k else None
        return c.trajectory(obs,sd,full,retained=retain)

    logs={k:np.empty_like(z) for k in ARMS}
    extra={k:np.empty_like(z) for k in ("candidate_aim","frozen_immediate_aim","candidate_power","rival_power","reverse_power","free_power","opposing_innovation")}
    rows=[]
    maximum=0.
    for f,row in enumerate(archive["folds"]):
        sd=row["noise_sd"]
        train,test=c.fold_masks(f)
        assert np.flatnonzero(test).tolist()==row["test_blocks"]
        score=c.paper_scorer(obs,p,row["params"])
        @lru_cache(None)
        def run(kind,b,k):
            basekind="base" if (b==0 and k==0) or (kind=="immediate" and k==0) else kind
            if kind=="delayed":
                aim=(traj(sd,"base",b,0.)+k*v["old_correction"])%360.
            else:
                aim=traj(sd,basekind,b,k)
            lp=score(aim)
            return float(lp[train].sum()),aim,lp
        def pick(kind,allowed,intercepts=BGRID):
            best=(-np.inf,None,None)
            for k in allowed:
                for b in intercepts:
                    ll=run(kind,b,k)[0]
                    if ll>best[0]+1e-8:
                        best=(ll,b,k)
            return best
        fits={}
        for name in ARMS:
            if name=="delayed":
                kind="delayed"
                _,b,k=pick(kind,(0.,.25,.5,1.))
            elif name=="frozen_immediate":
                b,k=fits["candidate"]["b"],fits["candidate"]["k"]
                kind="immediate"
            else:
                kind="angular" if name=="angular" else "immediate" if name=="immediate" else "base"
                ks=(0.,) if name in ("neutral","rival") else tuple(k for k in KGRID if k<=0) if name=="reverse" else KGRID if name=="free" else tuple(k for k in KGRID if k>=0)
                _,b,k=pick(kind,ks,(0.,) if name=="neutral" else BGRID)
            ll,aim,lp=run(kind,b,k)
            logs[name][test]=lp[test]
            if name+"_aim" in extra:
                extra[name+"_aim"][test]=aim[test]
            if name+"_power" in extra:
                extra[name+"_power"][test]=np.exp2((b+k*sign[test])*z[test])
            fits[name]=dict(b=b,k=k,log2_multiplier_per_unit_over=b+k,
                         log2_multiplier_per_unit_under=b-k,train_loglik=ll,heldout_nll=-float(lp[test].mean()))
            if name=="delayed":
                fits[name].pop("log2_multiplier_per_unit_over")
                fits[name].pop("log2_multiplier_per_unit_under")
                fits[name]["target_shift_multiple"]=k
            if name=="neutral":
                opp=np.zeros_like(z)
                innovation=c.circ(obs[:,1:-1],aim[:,:-1])
                opp[:,1:]=(innovation*v["old_correction"][:,1:]<0)&(abs(innovation)<180.-TOL)
                extra["opposing_innovation"][test]=opp[test]
                maximum=max(maximum,abs(-lp[test].mean()-row["heldout_log_loss"]))
                assert maximum<1e-8,maximum
        rows.append(dict(fold=f,test=row["test_blocks"],sd=sd,params=row["params"],models=fits))
        run.cache_clear()
    traj.cache_clear()
    assert all(np.isfinite(x).all() for x in (*logs.values(),*extra.values()))
    np.savez_compressed(BUILD/f"{index:02}.npz",**logs,**extra,**v)
    (BUILD/f"{index:02}.json").write_text(json.dumps(dict(subject=data.ids[index],folds=rows,archive_max_error=maximum),
                                                    allow_nan=False))

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    opt=parser.parse_args()
    data,archive=c.inputs()
    for i in range(30):
        if not(opt.resume and (BUILD/f"{i:02}.json").exists()):
            fit_person(i,data,archive[i])
        print(f"Participant {i+1}/30",flush=True)
    from report import aggregate
    aggregate(data)
if __name__=="__main__":
    main()
