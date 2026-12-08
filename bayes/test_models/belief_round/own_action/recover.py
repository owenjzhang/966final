"""Conditional-design recovery with known movers and common 10-degree report scatter."""
from collections import Counter
import evaluate as m
import numpy as np

def run():
    rng=np.random.default_rng(966042)
    obs,pad=m.e.inputs()[0].obs,m.e.inputs()[0].paddle
    grid=[(r,sd) for r in m.R for sd in m.SD]
    truth={"action_only":(0.,5.,.68),"literal_faithful":(1.,17.,1.),"mixed":(.5,17.,.90)}
    stats={s:{k:[] for k in ("free_r","free_sd","free_g","squared_error_gain_literal_over_action","squared_error_gain_mixed_over_best_pure")} for s in truth}
    ns=[]
    for s in range(len(obs)):
        # Discard circular branch crossings for the unwrapped Gaussian experiment.
        x=np.array([m.e.engine.circ_diff(m.aims(obs[s],pad[s],sd,r)[:,:-1],pad[s,:,:-1]).ravel() for r,sd in grid])
        valid=np.abs(x).max(axis=0)<140
        fold=np.broadcast_to((np.arange(15)%5)[:,None],(15,99)).ravel()[valid]
        x=np.ascontiguousarray(x[:,valid])
        ns.append(int(valid.sum()))
        for name,(r,sd,g) in truth.items():
            y=g*x[grid.index((r,sd))]+rng.normal(0.,10.,(20,valid.sum()))
            scores={k:np.zeros(20) for k in ("action","literal","joint")}
            for f in range(5):
                train,test=fold!=f,fold==f
                xx=(x[:,train]**2).sum(axis=1)[:,None]
                xy=np.einsum("ij,kj->ik",x[:,train],y[:,train],optimize=False)
                assert np.isfinite(xy).all()
                yy=(y[:,train]**2).sum(axis=1)
                gains=np.clip(xy/xx,0.,2.)
                for group in scores:
                    idx=np.array([i for i,(r0,sd0) in enumerate(grid) if group=="joint" or r0==(1 if group=="literal" else 0)])
                    gv=np.ones_like(gains[idx]) if group=="literal" else gains[idx]
                    residual=yy+gv*gv*xx[idx]-2.*gv*xy[idx]
                    best=np.argmin(residual,axis=0)
                    gi=gv[best,np.arange(20)]
                    bi=idx[best]
                    pred=gi[:,None]*x[bi][:,test]
                    scores[group]+=((pred-y[:,test])**2).sum(axis=1)/valid.sum()
                    if group=="joint":
                        stats[name]["free_r"]+= [grid[i][0] for i in bi]
                        stats[name]["free_sd"]+= [grid[i][1] for i in bi]
                        stats[name]["free_g"]+=gi.tolist()
            stats[name]["squared_error_gain_literal_over_action"]+=(scores["action"]-scores["literal"]).tolist()
            stats[name]["squared_error_gain_mixed_over_best_pure"]+=(np.minimum(scores["action"],scores["literal"])-scores["joint"]).tolist()
    out=dict(seed=966042,replicates=20,subjects=30,retained=sum(ns),conditions={})
    for k,(r,sd,g) in truth.items():
        d=stats[k]
        gain=np.array(d["squared_error_gain_literal_over_action"])
        joint=np.array(d["squared_error_gain_mixed_over_best_pure"])
        rr=np.array(d["free_r"])
        ss=np.array(d["free_sd"])
        gg=np.array(d["free_g"])
        out["conditions"][k]=dict(truth=[r,sd,g],literal_beats_action=int((gain>0).sum()),of=len(gain),
              mean_squared_error_gain_literal_over_action=float(gain.mean()),joint_beats_best_pure=int((joint>0).sum()),
              mean_squared_error_gain_joint_over_best_pure=float(joint.mean()),r_recovered_fraction=float((rr==r).mean()),
              sd_recovered_fraction=float((ss==sd).mean()),joint_r_sd_recovered_fraction=float(((rr==r)&(ss==sd)).mean()),
              gain_10_50_90=np.quantile(gg,[.1,.5,.9]).tolist(),selected_r_counts=dict(Counter(map(str,rr))))
    m.e.save_json(m.HERE/"recovery.json",out)
    print(out)
if __name__=="__main__":
    run()
