"""Reflected terminal observation noise and the next block's initial report."""
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.stats import t
HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
sys.path.insert(0,str(BAYES))
from core import engine
DATA = BAYES.parent/"data"
BANK = BAYES.parents[2]/"codex/infer-pred-download/source/tasks/seq-data"
N = 200000
SEED = 19780412


def signature(block):
    h = hashlib.sha256()
    for name in ("hmean","hsd","obs"):
        h.update(np.ascontiguousarray(block[name],dtype="<f8").tobytes())
    return h.hexdigest()


def sin_gap(a,b):
    return np.sin(np.deg2rad(engine.circ_diff(a,b)))


def stats(arr):
    per = arr.mean(axis=1)
    mean = per.mean()
    se = per.std(ddof=1)/np.sqrt(len(per))
    rad = se*t.ppf(.975,len(per)-1)
    return dict(mean=mean,se=se,ci95=[mean-rad,mean+rad],participant_means=per.tolist(),
                participants_positive=int((per>0).sum()))


def make_moments(x):
    old = x["last_source"]
    signed = np.sign(engine.circ_diff(x["last_beam"],old))
    positive = np.sign(engine.circ_diff(x["penultimate_beam"],x["penultimate_source"]))
    next_sine = sin_gap(x["first_paddle"],old)
    assert not (signed==0).any() and not (positive==0).any()
    return dict(primary=signed*next_sine,
                prior_paddle_placebo=signed*sin_gap(x["last_paddle"],old),
                future_source_placebo=signed*sin_gap(x["first_source"],old),
                reset_only=signed*sin_gap(0.,old),
                beyond_reset=signed*(next_sine - sin_gap(0.,old)),
                relative_previous_paddle=signed*sin_gap(x["first_paddle"],x["last_paddle"]),
                within_block=positive*sin_gap(x["last_paddle"],x["penultimate_source"]))


def randomization(moments,cluster):
    """All participants have fourteen pairs, hence equal weight on every pair."""
    labels, inv = np.unique(cluster.ravel(),return_inverse=True)
    weighted = np.stack([np.bincount(inv,weights=a.ravel(),minlength=len(labels))/a.size
                         for a in moments.values()],axis=1)
    obs = np.abs(weighted.sum(axis=0))
    exceed = np.zeros(len(obs),int)
    rng = np.random.default_rng(SEED)
    for start in range(0,N,1000):
        refl = 2*rng.integers(0,2,size=(min(1000,N-start),len(labels)),dtype=np.int8)-1
        simulated = np.einsum("ik,kj->ij",refl,weighted,optimize=False)
        exceed += (abs(simulated)>=obs[None,:]-1e-14).sum(axis=0)
    p = (exceed+1)/(N+1)
    return {k:dict(randomization_p=p[j],mc_se=np.sqrt(p[j]*(1-p[j])/N),
                   null_sd=np.sqrt(np.sum(weighted[:,j]**2))) for j,k in enumerate(moments)}


def distribution(v):
    return dict(zip(("min","q25","median","q75","max"),np.quantile(v,[0,.25,.5,.75,1])))


def analyze(env):
    directory = DATA/env
    bank_file = BANK/f"seq-data_config-{env}_nseq-100_seed-1.json"
    bank_records = json.loads(bank_file.read_text())["seqs"] if bank_file.exists() else None
    bank_ids = {} if bank_records is None else {signature(seq):j for j,seq in enumerate(bank_records)}
    people,ids = [],[]
    seen = set()
    for subject in sorted(directory.glob("sub-*")):
        ids.append(subject.name.removeprefix("sub-"))
        blocks = [json.loads(p.read_text()) for p in subject.glob("*_block-*.json")]
        by_id = {b["blockIdx"]:b for b in blocks}
        events = json.loads(next(subject.glob("*exp-events*")).read_text())["events"]
        starts = sorted(events["startBlock"])
        finishes = sorted(events["finishBlock"])
        order = [idx for when,idx in starts]
        assert order == [idx for when,idx in finishes] == list(range(15))
        assert set(order)==set(by_id) and len(blocks)==15
        assert all(starts[j][0] < finishes[j][0] < starts[j+1][0] for j in range(14))
        assert starts[-1][0]<finishes[-1][0]
        signatures = [signature(by_id[idx]) for idx in order]
        assert len(set(signatures))==len(order)
        if bank_records is not None:
            assert set(signatures)<=set(bank_ids)
        seen.update(signatures)
        rows = []
        for j,(i,k) in enumerate(zip(order,order[1:])):
            b,c = by_id[i],by_id[k]
            assert b["trialIdx"]==list(range(100)) and c["trialIdx"]==list(range(100))
            rows.append(dict(last_source=b["hmean"][-1],last_beam=b["obs"][-1],last_paddle=b["betloc"][-1],
                             penultimate_source=b["hmean"][-2],penultimate_beam=b["obs"][-2],
                             last_hsd=b["hsd"][-1], first_source=c["hmean"][0],first_paddle=c["betloc"][0],
                             first_width=c["betwid"][0],preceding=i,following=k,
                             exposure_sequence=signatures[j],next_sequence=signatures[j+1],
                             break_seconds=(starts[j+1][0]-finishes[j][0])/1000))
        people.append(rows)
    fields = {k:np.asarray([[row[k] for row in rows] for rows in people]) for k in people[0][0]}
    moments = make_moments(fields)
    cluster = fields["exposure_sequence"]
    tests = randomization(moments,cluster)
    for k,v in moments.items():
        tests[k].update(stats(v))
    start_dist = abs(engine.circ_diff(fields["first_paddle"],0.))
    counts = np.unique(cluster,return_counts=True)[1]
    src_gap = engine.circ_diff(fields["first_source"],fields["last_source"])
    noise = engine.circ_diff(fields["last_beam"],fields["last_source"])
    unique = np.unique(cluster.ravel(),return_index=True)[1]
    # Detect reuse of a terminal additive innovation across otherwise distinct sequences.
    assert len(np.unique(abs(noise.ravel()[unique]).round(8)))==len(unique)
    standardized_noise = (noise/fields["last_hsd"]).ravel()[unique]
    assert len(np.unique(abs(standardized_noise).round(8)))==len(unique)
    output = dict(participants=ids,n_participants=len(ids),transitions=int(start_dist.size),
                  unique_sequences=int(len(seen)),n_exposure_sequences=int(len(counts)),
                  occurrences_per_exposure_sequence=distribution(counts),
                  bank_match=bank_records is not None, first_paddle_exactly_at_zero=int((start_dist<1e-8).sum()),
                  first_paddle_within_three_degrees=int((start_dist<=3+1e-8).sum()),
                  participants_all_resets=int((start_dist<1e-8).all(axis=1).sum()),
                  first_width_narrow=int((fields["first_width"]<90).sum()),start_distance_deg=distribution(start_dist),
                  nondefault_start_distance_deg=distribution(start_dist[start_dist>1e-8]),
                  break_seconds=distribution(fields["break_seconds"]),
                  last_abs_noise_deg=distribution(abs(noise)), positive_noise_exposures=int((noise>0).sum()),
                  sd30_exposures=int((fields["last_hsd"]==30).sum()),
                  positive_noise_sequences=int((noise.ravel()[unique]>0).sum()),
                  first_vs_last_source_mean_cos=float(np.cos(np.deg2rad(src_gap)).mean()),
                  tests=tests,n_reflections=N,seed=SEED)
    np.savez_compressed(HERE/f"{env}.npz",subjects=ids,**fields,**moments)
    return output


if __name__=="__main__":
    results = {e:analyze(e) for e in ("random-walk-env","change-point-env")}
    (HERE/"results.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")
    for e,r in results.items():
        print(e,{k:(round(v["mean"],5),v["ci95"],round(v["randomization_p"],4)) for k,v in r["tests"].items()})
