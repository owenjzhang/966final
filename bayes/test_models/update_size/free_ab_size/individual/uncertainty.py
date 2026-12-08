"""Block-resampling parameter uncertainty on an adaptive, jointly scored exact-likelihood grid."""
import csv
import json
import sys
from pathlib import Path

from fit import HERE,WORK
from evaluate import BOUND,Rows,MILES,c,np
from scipy.optimize import minimize


def run_person(s,data,archive,g,rec):
    rows=[Rows(data,archive,g,s,f,np.flatnonzero(c.fold_masks(f)[1])) for f in range(5)]
    base=np.asarray(rec["descriptive"]["fits"]["size"]["theta"])
    cache={}
    def per_block(theta):
        key=tuple(np.asarray(theta).round(11))
        if key not in cache:
            v=np.empty(15)
            for row in rows:v[row.blocks]=row.score_theta(key,True).sum(axis=1)
            cache[key]=v
        return cache[key]
    rng=np.random.default_rng(24323+s)
    counts=rng.multinomial(15,np.full(15,1/15),size=1000)
    fixed_pair=[]
    for j in (0,2):
        # Include edges, near-zero slopes and both coordinates of the continuous data fit.
        axes=[np.unique(np.r_[np.linspace(-BOUND,BOUND,11),base[k],
                              np.clip(base[k]+[-.18,.18],-BOUND,BOUND)]) for k in (j,j+1)]
        points=np.array(np.meshgrid(*axes,indexing="ij")).reshape(2,-1).T
        vals=[]
        for pair in points:
            trial=base.copy();trial[j:j+2]=pair
            vals.append(per_block(trial))
        scores=np.einsum("ij,kj->ik",counts,np.array(vals),optimize=True)
        fixed_pair.append(points[np.argmax(scores,axis=1)])
    joint=np.column_stack(fixed_pair)
    for p in np.unique(joint,axis=0):per_block(p)
    for fold in rec["folds"]:per_block(fold["fits"]["size"]["theta"])
    per_block(base)
    theta=np.array(list(cache))
    loglik=np.array(list(cache.values()))
    totals=np.einsum("ij,kj->ik",counts,loglik,optimize=True)
    selected=theta[np.argmax(totals,axis=1)]
    # Direct continuous exact refinements for selected draws quantify grid approximation.
    improvements=[]
    for i in range(3):
        initial=selected[i]
        startll=np.sum(counts[i]*per_block(initial))
        simplex=np.tile(initial,(5,1))
        for j in range(4):simplex[j+1,j]+= .15 if initial[j]+.15<=BOUND else -.15
        opt=minimize(lambda p:-float(np.sum(counts[i]*per_block(p))),initial,method="Nelder-Mead",
                     bounds=[(-BOUND,BOUND)]*4,options=dict(initial_simplex=simplex,maxiter=65,xatol=.01,fatol=.005))
        improvements.append(dict(bootstrap=i,max_abs_log_endpoint_change=float(np.max(abs(opt.x-initial))),
                                 loglik_gain=max(0.,float(-opt.fun-startll))))
    vals=dict(A0=np.exp(selected[:,0]),a=selected[:,1]-selected[:,0],
              B0=np.exp(selected[:,2]),b=selected[:,3]-selected[:,2])
    for j,lab in ((0,"over"),(2,"under")):
        for m in MILES:
            f=m/(m+30)
            vals[lab+"_"+str(int(m))+"deg"]=np.exp((1-f)*selected[:,j]+f*selected[:,j+1])
    out=dict(participant=data.ids[s],n_boot=1000,n_joint_candidates=len(theta),
             percentile_ranges={k:np.quantile(v,[.025,.5,.975]).tolist() for k,v in vals.items()},
             bound_hit_bootstrap_fraction=float(np.mean((abs(selected)>=BOUND-1e-7).any(axis=1))),
             refinement_checks=improvements)
    return out,selected


def main():
    data,archive=c.inputs();g=c.features(data.obs,data.paddle,data.width)
    rows=[];fits=[]
    fitted=json.loads((HERE/"results.json").read_text())["subjects"]
    for s in range(len(data.ids)):
        updated="audit_extra_gain" in fitted[s]["descriptive"]["fits"]["size"]
        prefix="uncert-polished" if updated else "uncert"
        path=WORK/f"{prefix}-{s:02d}.json";zpath=WORK/f"{prefix}-{s:02d}.npy"
        if "--resume" in sys.argv and path.is_file() and zpath.is_file():
            out=json.loads(path.read_text());chosen=np.load(zpath)
        else:
            rec=fitted[s]
            out,chosen=run_person(s,data,archive,g,rec)
            path.write_text(json.dumps(out));np.save(zpath,chosen)
        fits.append(chosen);rows.append(out)
        print("uncertainty",s+1,flush=True)
    (HERE/"uncertainty.json").write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(HERE/"bootstrap.npz",subjects=data.ids,log_power_endpoints=np.asarray(fits))
    table=[]
    for row in rows:
        d=dict(participant=row["participant"])
        for k,v in row["percentile_ranges"].items():
            d.update({k+"_p025":v[0],k+"_p50":v[1],k+"_p975":v[2]})
        d["resamples_touching_bound"]=row["bound_hit_bootstrap_fraction"]
        table.append(d)
    with (HERE/"participant_uncertainty.csv").open("w") as file:
        writer=csv.DictWriter(file,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)


if __name__=="__main__":main()
