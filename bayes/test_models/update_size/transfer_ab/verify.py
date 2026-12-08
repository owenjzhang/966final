"""Independent dense-grid posterior/aim and normalized location-score replay."""
import fit
import json
import importlib.util
import numpy as np
from scipy.special import erf, i0e, i1e
from scipy.stats import vonmises
from scipy.optimize import brentq
spec=importlib.util.spec_from_file_location("previous_transfer_verify",fit.old.HERE/"verify.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

def check():
    r=json.loads((fit.HERE/"results.json").read_text())
    ids,data,_=fit.old.load("change-point-env")
    arrays=np.load(fit.HERE/"heldout.npz")
    prior=np.load(fit.old.HERE/"fitted_heldout.npz")
    assert ids==list(arrays["ids"])
    cat=np.stack([previous.geometry_independent(*(x[...,k] for k in range(3))) for x in data])
    assert np.array_equal(cat,fit.old.category(data[:,:,:,0],data[:,:,:,1],data[:,:,:,2]))
    worst=0.; literal=0.;total=0
    for fold in r["folds"]:
        f=fold["fold"]
        b=np.arange(f,15,5)
        idx=np.array([(i,j) for i in range(30) for j in b])
        batch=fit.Batch(data,cat,idx,f)
        for k,(A,B) in {"neutral":(1.,1.),"literal":(2.,.5),"literal_reverse":(.5,2.)}.items():
            ll=batch.score(A,B).reshape(30,3,99)
            literal=max(literal,float(np.max(abs(ll-prior[k][:,b]))))
        batch.close()
        for k,p in fold["models"].items():
            A,B=p["a"],p["b"]
            # Independent 3,600-location grid convolution for three representative
            # participants in every fold, all 99 within-block transitions.
            g,z=.5*np.log2(A*B),.5*np.log2(A/B)
            for s in (0,11,24):
                j=b[0];x=data[s,j];cal=fit.old.ARCHIVE[s]["folds"][f]
                aim=previous.dense(x[:-1,0],cat[s,j],cal["orthodox_sd"],(0.,g,z),False)
                sigma,lapse,sd=cal["decoder"]
                disp=np.abs((x[:-1,0]-x[:-1,1]+180)%360-180)
                move=(1-lapse)*erf(disp/sigma/np.sqrt(2))/erf(180/sigma/np.sqrt(2))
                kappa=brentq(lambda q:i1e(q)/i0e(q)-np.exp(-np.deg2rad(sd)**2/2),.001,20000)
                with np.errstate(divide="ignore"):
                    stay=np.log1p(-move)+vonmises.logpdf(np.deg2rad(x[1:,1]-x[:-1,1]),3283)
                    go=np.log(move)+vonmises.logpdf(np.deg2rad(x[1:,1]-aim),kappa)
                ll=np.logaddexp(stay,go)+np.log(np.pi/180)
                worst=max(worst,float(np.max(abs(ll-arrays[k][s,j]))));total+=len(ll)
    assert worst<1e-8 and literal<1e-8
    d={}
    for a,b in (("free","equal"),("free","unity"),("equal","unity")):
        v=(arrays[a]-arrays[b]).mean(axis=(1,2))
        d[a+"_over_"+b]=float(np.max(abs(v-r["contrasts"][a+"_over_"+b]["participant_differences"])))
    assert max(d.values())<1e-14
    out=dict(independent_full_grid_density_count=total,max_dense_logp_error=worst,
             archive_replay_count=3*44550,max_archive_replay_error=literal,
             all_category_codes_verified=True,participant_gain_errors=d)
    (fit.HERE/"checks.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
if __name__=="__main__":check()
