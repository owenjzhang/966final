"""Independent payoff integration, fold scoring and summary reconstruction."""
from pathlib import Path
import json
import tempfile
import os
HERE = Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
for key in ("TMPDIR","TMP","TEMP","CLANG_MODULE_CACHE_PATH","XDG_CACHE_HOME"):
    os.environ[key]=str(HERE/".work")
tempfile.tempdir=str(HERE/".work")
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from scipy.special import log_expit
from evaluate import payoff,engine

def main():
    out = json.loads((HERE/"results.json").read_text())
    archive = np.load(HERE/"heldout.npz")
    data = engine.load_data()
    width = np.rint(data.width).astype(int)
    assert np.array_equal(np.unique(width),[60,120])
    assert np.array_equal(archive["subjects"],data.ids)
    arms = ["history","execution","anchored"]
    replay = 0.
    for i, row in enumerate(out["folds"]):
        s,f = divmod(i,5)
        assert row["subject"] == data.ids[s] and row["fold"]==f
        blocks=np.arange(f,15,5)
        a=data.paddle[s,blocks,:-1]
        x=data.obs[s,blocks,:-1]
        wide=width[s,blocks,:-1]==120
        nextwide=width[s,blocks,1:]==120
        rel=np.minimum(4,abs((x-a+180)%360-180)/(width[s,blocks,:-1]/2))
        for m in arms:
            w=row["width_slopes"][m]
            eta=w[0]+w[1]*wide+w[2]*data.hit[s,blocks,:-1]+w[3]*rel
            if m!="history":
                eta+=w[4]*archive[m+"_payoff"][s,blocks]
                assert w[4]>=0
            likelihood=np.where(nextwide,log_expit(eta),log_expit(-eta))
            replay=max(replay,float(abs(likelihood-archive[m][s,blocks]).max()))
    numerical=0.
    for mu,sigma in [(0,15),(24,25),(180,48),(-173,48),(61,24),(91,21)]:
        def density(x):
            return norm.pdf((x-mu+360*np.arange(-4,5))/sigma).sum()/sigma
        mass=quad(density,-180,180)[0]
        assert abs(mass-1)<1e-10
        wide=quad(density,-60,60)[0]
        narrow=quad(density,-30,30)[0]
        numeric=15*wide-20*narrow
        numerical=max(numerical,float(abs(numeric-payoff(np.array(mu,dtype=float),np.array(sigma)))))
    assert replay<1e-8 and numerical<1e-9
    human=(width[:,:,1:]==120)
    disagree=(archive["anchored_payoff"]>0)!=(archive["execution_payoff"]>0)
    assert int(disagree.sum())==out["disagreement_n"]
    contrast=(archive["anchored"]-archive["execution"]).mean(axis=(1,2))
    assert abs(contrast.mean()-out["width_comparisons"]["anchored_over_execution"]["mean"])<1e-12
    assert np.isfinite(archive["recursive_log_delta"]).all()
    print(dict(complete_width_score_replay=replay,independent_payoff_quadrature=numerical,
               near_equal_circular=int((archive["recursive_gap"]<=.1).sum()),n=human.size))
if __name__=="__main__":
    main()
