"""A within-sequence local discontinuity in later reported positions, without a fitted observer."""
import hashlib
import json
import os
import sys
from pathlib import Path
from itertools import combinations
from collections import defaultdict

for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
sys.path.insert(0,str(BAYES))
from core import engine

OUTCOMES = ("delayed","immediate","prior_paddle","prior_move")
N_BOOT = 2500
SEED = 346911
CONFIGS = (("primary",0,10),("tight",0,5),("inner_placebo",-15,10),("outer_placebo",15,10))


def projected(angle, origin, side):
    return side*np.rad2deg(np.sin(np.deg2rad(engine.circ_diff(angle,origin))))


def setup(env):
    engine.DATA_DIR = BAYES.parent/"data"/env
    engine.BUILD_DIR = BAYES.parents[2]/"codex/966-final-bayes/belief_round/same_beams"/env
    data = engine.load_data()
    histories = defaultdict(list)
    for s,obs in enumerate(data.obs):
        for b,angles in enumerate(obs):
            key = hashlib.sha256(np.ascontiguousarray(angles,dtype="<f8").tobytes()).hexdigest()
            histories[key].append((s,b))
    groups = []
    for q in sorted(histories):
        refs = histories[q]
        assert len({s for s,b in refs})==len(refs)
        s,b = refs[0]
        assert all(np.array_equal(data.obs[s,b], data.obs[p,h]) for p,h in refs)
        groups.append(refs)
    return data,groups,sorted(histories)


def make_pairs(data,groups,offset,h):
    rows=[]
    occurrence_count,same_history,same_width_side,local_occurrences=0,0,0,0
    eligible_occurrences=set()
    stratum_id=0
    err=engine.circ_diff(data.obs,data.paddle)
    for seq,refs in enumerate(groups):
        for t in range(1,98):
            same_history += len(refs)*(len(refs)-1)//2
            occurrence_count+=len(refs)
            strata=defaultdict(list)
            for person,b in refs:
                e = err[person,b,t]
                width=round(data.width[person,b,t])
                side=int(np.sign(e))
                running=abs(e)-data.width[person,b,t]/2-offset
                if side:
                    strata[(width,side)].append((person,b,running))
                if abs(running)<=h and side: local_occurrences+=1
            for (width,side),members in strata.items():
                same_width_side+=len(members)*(len(members)-1)//2
                matches=[]
                for m,n in combinations(members,2):
                    inside,outside=sorted((m,n),key=lambda i:i[2])
                    p,bi,ri=inside
                    q,bo,ro=outside
                    if not ri<0<=ro or ro-ri>h: continue
                    assert p!=q and data.obs[p,bi,t]==data.obs[q,bo,t]
                    assert abs(abs(engine.circ_diff(data.paddle[p,bi,t],data.paddle[q,bo,t]))-(ro-ri))<1e-8
                    beam=data.obs[p,bi,t]
                    def endpoint(w,b,j):
                        return projected(data.paddle[w,b,t+j],beam,side)
                    def previous_move(w,b):
                        return projected(data.paddle[w,b,t],data.paddle[w,b,t-1],side)
                    dy=[endpoint(q,bo,j)-endpoint(p,bi,j) for j in (2,1,-1)]
                    dy.append(previous_move(q,bo)-previous_move(p,bi))
                    width_diff=(data.width[q,bo,t+1]-data.width[p,bi,t+1])/60
                    matches.append([stratum_id,seq,t,width,side,q,bo,p,bi,ro,-ri,beam,*dy,width_diff])
                    eligible_occurrences.update(((q,bo,t),(p,bi,t)))
                if matches:
                    rows.extend(matches)
                    stratum_id+=1
    names=("stratum","sequence","trial","width","side","outside_person","outside_block",
           "inside_person","inside_block","outside_distance","inside_distance","beam",*OUTCOMES,"first_width_diff")
    a=np.array(rows,dtype=float)
    cols={k:a[:,i].astype(int) if i<9 else a[:,i] for i,k in enumerate(names)}
    support=dict(eligible_person_trials=occurrence_count,eligible_trials_within_band=local_occurrences,
                 possible_same_history_pairs=same_history,possible_same_width_side_pairs=same_width_side,
                 matched_person_trials=len(eligible_occurrences),matched_strata=stratum_id,matched_pairs=len(rows))
    return cols,support


def matrix_fit(x,y,w):
    positive=w>0
    if not positive.any():return np.full(y.shape[1],np.nan)
    x,y,w=x[positive],y[positive],w[positive]
    mx=x.T * w
    gram=np.einsum("ik,kj->ij",mx,x,optimize=True)
    rhs=np.einsum("ik,kj->ij",mx,y,optimize=True)
    ev,v=np.linalg.eigh(gram)
    good=ev > ev[-1]*1e-10
    if np.linalg.norm(v[0,~good])>1e-6:return np.full(y.shape[1],np.nan)
    return np.einsum("i,ij,jk->k",v[0,good]/ev[good],v[:,good].T,rhs,optimize=True)


def full_fit(c, n_people, n_seq, h, nboot=N_BOOT):
    q,p=c["outside_person"],c["inside_person"]
    seq,g=c["sequence"],c["stratum"]
    d=np.eye(n_people)[q]-np.eye(n_people)[p]
    x=np.column_stack([np.ones(len(g)),c["outside_distance"]/h,c["inside_distance"]/h,d])
    y=np.column_stack([c[k] for k in OUTCOMES])
    x_cond=np.column_stack([x,c["immediate"]/30,c["first_width_diff"]])
    def solve(pp,ss):
        raw=pp[p]*pp[q]
        denom=np.bincount(g,weights=raw,minlength=g.max()+1)
        w=np.divide(raw,denom[g],out=np.zeros(len(g)),where=denom[g]>0)*ss[seq]
        return np.r_[matrix_fit(x,y,w),matrix_fit(x_cond,y[:,:1],w)]
    pp=np.ones(n_people)
    ss=np.ones(n_seq)
    point=solve(pp,ss)
    assert np.isfinite(point).all()
    rng=np.random.default_rng(SEED)
    boot=[]
    for i in range(nboot):
        bp=rng.multinomial(n_people,pp/n_people)
        bs=rng.multinomial(n_seq,ss/n_seq)
        boot.append(solve(bp,bs))
    sims=np.array(boot)
    names=list(OUTCOMES)+["delayed_given_first"]
    results={}
    loo_p=np.array([solve(1-(np.arange(n_people)==s),ss) for s in np.unique(np.r_[p,q])])
    loo_s=np.array([solve(pp,1-(np.arange(n_seq)==s)) for s in np.unique(seq)])
    w=1/np.bincount(g)[g]
    for j,k in enumerate(names):
        good=sims[:,j][np.isfinite(sims[:,j])]
        assert len(good)>.8*nboot
        results[k]=dict(estimate=point[j],bootstrap_ci95=np.quantile(good,[.025,.975]).tolist(),
                        successful_draws=len(good),bootstrap_se=good.std(ddof=1),
                        omit_one_person=[np.nanmin(loo_p[:,j]),np.nanmax(loo_p[:,j])],
                        omit_one_sequence=[np.nanmin(loo_s[:,j]),np.nanmax(loo_s[:,j])])
        if j<4:
            results[k]["raw_pair_difference"]=np.average(y[:,j],weights=w)
    # Each weighted observation is one matched stratum's contribution divided among its eligible pairs.
    nuisance=x[:,1:]; sw=np.sqrt(w)
    pred=np.einsum("ij,j->i",nuisance,np.linalg.lstsq(nuisance*sw[:,None],sw,rcond=1e-10)[0])
    residual=1-pred
    leverage=w*residual/np.sum(w*residual)
    assert abs(leverage.sum()-1)<1e-8
    diagnostics=dict(negative_extrapolation_weight=float(-leverage[leverage<0].sum()),
                     largest_abs_weight_per_pair=float(max(abs(leverage))),
                     intercept_effective_pairs=float(1/np.sum(leverage**2)),
                     weighted_mean_center_gap=np.average(c["outside_distance"]+c["inside_distance"],weights=w),
                     min_gap=float(min(c["outside_distance"]+c["inside_distance"])),
                     max_gap=float(max(c["outside_distance"]+c["inside_distance"])),
                     participants=len(np.unique(np.r_[p,q])),sequences=len(np.unique(seq)),
                     narrow_pairs=int((c["width"]==60).sum()),wide_pairs=int((c["width"]==120).sum()),
                     distinct_sequence_trials=len(set(zip(seq,c["trial"]))),
                     max_pairs_per_stratum=int(np.bincount(g).max()))
    return results,diagnostics,leverage


def main():
    overall={}
    for env in ("random-walk-env","change-point-env"):
        data,groups,hashes=setup(env)
        out={}
        for name,offset,h in CONFIGS:
            cols,support=make_pairs(data,groups,offset,h)
            effects,diagnostics,leverage=full_fit(cols,len(data.ids),len(groups),h)
            support.update(diagnostics)
            out[name]=dict(support=support,effects=effects,offset=offset,combined_band_deg=h)
            np.savez_compressed(HERE/f"{env}_{name}.npz",subjects=data.ids,sequence_sha256=hashes,
                                intercept_weights=leverage,**cols)
            print(env,name,support["matched_pairs"],effects["delayed"],flush=True)
        overall[env]=out
    (HERE/"results.json").write_text(json.dumps(dict(n_boot=N_BOOT,seed=SEED,cohorts=overall),
                                               indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
