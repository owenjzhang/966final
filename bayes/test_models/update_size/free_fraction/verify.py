"""Fold replay, geometric support, and independent trajectory/density checks."""
from pathlib import Path
import json
import numpy as np

from evaluate import HERE, MODELS, c, design, fraction, setup, arrays, unpack, paired


def main():
    res=json.loads((HERE/"results.json").read_text())
    data,archive=c.inputs()
    geo=c.features(data.obs,data.paddle,data.width)
    d=abs(geo["prior_move"])
    m=geo["size"]
    sign=geo["sign"]
    over=sign>0
    np.testing.assert_allclose(m[over],np.maximum(0,d[over]-abs(geo["u"][over])-geo["half"][over]),atol=1e-9)
    assert np.all(d[over]>=30-1e-9) and np.all(m[over]<d[over]) and not np.any(over&(d<=30))
    h=fraction(d,m,1)
    assert not np.any(h[over]>=.5)
    assert np.array_equal(fraction(np.array([10.,40.,10.,0.]),np.array([10.,10.,0.,0.]),1.),[.5,.2,0.,0.])
    # Explicit wraparound examples. The second forecast precedes a usable tag.
    p=np.array([[330.,20.,90.,60.,12.,20.]])
    o=np.array([[2.,338.,159.,145.,43.,60.]])
    w=np.full_like(p,60.)
    g=c.features(o,p,w)
    assert g["sign"][0,2]==1 and g["sign"][0,3]==-1 and not g["sign"][0,:2].any()
    altered=o.copy()
    altered[:,3:]+=121
    changed=c.features(altered,p,w)
    np.testing.assert_equal(g["sign"][:,:4],changed["sign"][:,:4])
    np.testing.assert_equal(g["size"][:,:4],changed["size"][:,:4])
    p2=(p+47)%360;o2=(o+47)%360
    for k in ("sign","size","prior_move"):
        np.testing.assert_allclose(g[k],c.features(o2,p2,w)[k])
    largest=0.
    checks=0
    independent=0.
    with np.load(HERE/"heldout.npz") as hold:
        assert hold["subjects"].tolist()==data.ids
        for f in range(5):
            cells=setup(data,archive,f,"test")
            for model in (*MODELS,"neutral"):
                family="shared" if model=="neutral" else model
                theta=[0.] if model=="neutral" else res["fold_fits"][f][family]["theta"]
                for s,idx,lp,b,aim in arrays(cells,family,theta,c.trajectory,True):
                    for k,source in ((model,lp),(model+"_beta",b),(model+"_aim",aim)):
                        largest=max(largest,float(abs(hold[k][s,idx]-source).max()))
                    checks+=lp.size
                    # Independent compiled archival response score for every held-out block.
                    fold=archive[s]["folds"][f]
                    pars=[fold["params"][k] for k in c.engine.PARAM_NAMES]
                    for j,bi in enumerate(idx):
                        full_aim=np.r_[aim[j],aim[j,-1]]
                        expected=c.engine.block_log_likelihood(data.obs[s,bi],data.paddle[s,bi],full_aim,pars)
                        independent=max(independent,float(abs(lp[j]-expected).max()))
        np.testing.assert_allclose((hold["fraction"]-hold["shared"]).mean((1,2)),
                                   res["contrasts"]["fraction_vs_shared"]["participant_gains"],atol=1e-13)
    assert largest<1e-12 and independent<1e-8
    support={}
    for name,tag in (("over",sign>0),("under",sign<0)):
        v=h[tag]
        r=m[tag]/d[tag]
        support[name]=dict(n=int(tag.sum()),fraction_quantiles=np.percentile(r,[0,10,50,90,100]).tolist(),
                           saturated_fraction_quantiles=np.percentile(v,[0,10,50,90,100]).tolist())
    model=res["descriptive_all_data"]["fraction"]
    examples=[]
    for name,distance in (("over",50.),("over",100.),("under",10.),("under",40.)):
        tag=1 if name=="over" else -1
        u=distance-30.-10 if tag==1 else distance+30.+10
        small=(sign==tag)&(abs(m-10.)<=5.)&(abs(d-distance)<=5.)
        beta=design("fraction",np.array(tag),np.array(10.),np.array(distance),model["theta"])
        examples.append(dict(label=name,move_deg=distance,excess_deg=10.,realized_beam_distance=u,
                closest_successful_move_deg=distance-tag*10.,exponent=float(beta),
                observations_within_5deg_both=int(small.sum()),participants_within_5deg_both=int(small.any(axis=(1,2)).sum())))
    result=dict(checked_trial_predictions=checks,max_score_target_beta_replay_err=largest,
                max_archived_compiled_response_density_error=independent,support=support,examples=examples)
    (HERE/"verification.json").write_text(json.dumps(result,indent=1)+"\n")
    print(result)


if __name__=="__main__":
    main()
