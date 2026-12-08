"""Descriptive clustered parameter uncertainty with fixed out-of-fold nuisance fits."""
import run as r
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from functools import lru_cache

@lru_cache(None)
def chunks():
    return r.blocks(5,"test")
def candidate(ab):
    return r.evaluate(chunks(),*ab)
if __name__=="__main__":
    fit=json.loads((r.HERE/"results.json").read_text())["all_data_fit"]
    # Cover a broad range, then include the continuous optimum and a local mesh to reduce grid rounding.
    a0,b0=np.log2([fit["A"],fit["B"]])
    coords=sorted(set([(a,b) for a in np.arange(-2.5,3.001,.25) for b in np.arange(-1.5,1.501,.125)]+
                    [(a0+d,b0+e) for d in np.arange(-.6,.601,.12) for e in np.arange(-.3,.301,.06)]+
                    [(a0,b0),(np.log2(fit["C"]),np.log2(fit["C"]))]))
    powers=np.exp2(np.asarray(coords))
    with ProcessPoolExecutor(3) as pool:
        scores=np.array(list(pool.map(candidate,powers,chunksize=10)))
    scores-=scores[0]
    rng=np.random.default_rng(96602)
    counts=rng.multinomial(30,np.full(30,1/30),size=3000)
    surface=np.einsum("ic,tc->ti",scores,counts,optimize=False)
    take=np.argmax(surface,axis=1);ests=powers[take]
    best=int(np.argmax(scores.sum(axis=1)))
    out=dict(bootstrap_samples=3000,grid_candidates=len(coords),A_percentiles=np.quantile(ests[:,0],[.025,.5,.975]).tolist(),
             B_percentiles=np.quantile(ests[:,1],[.025,.5,.975]).tolist(),
             difference_percentiles=np.quantile(ests[:,0]-ests[:,1],[.025,.5,.975]).tolist(),
             share_A_above_B=float((ests[:,0]>ests[:,1]).mean()),share_B_below_one=float((ests[:,1]<1.).mean()),
             edge_fraction=float(((ests==powers.min(axis=0))|(ests==powers.max(axis=0))).any(axis=1).mean()),
             peak_on_audit_grid=powers[best].tolist(),advantage_over_reported_pooled_fit=float(scores[best].sum()-scores[coords.index((a0,b0))].sum()))
    (r.HERE/"uncertainty.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(r.HERE/"pooled_surface.npz",powers=powers,relative_log_likelihoods=scores)
    print(out)
