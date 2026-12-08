"""Audit retrospective signed misses and directly measure sensitivity to external next-beam noise."""
import os
import sys
from pathlib import Path
import json
import csv
from collections import Counter
HERE=Path(__file__).resolve().parent
WORK=HERE/".work";WORK.mkdir(exist_ok=True)
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
for key in ("TMPDIR","TMP","TEMP","CLANG_MODULE_CACHE_PATH"):
    os.environ[key]=str(WORK)
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent))
import common
from core import engine
engine.BUILD_DIR=WORK
import numpy as np
from scipy.stats import t
FINAL=HERE.parents[3];SOURCE=FINAL.parents[1]/"codex/infer-pred-download/source"
ENVS=("random-walk-env","change-point-env")
EPS=1e-9

def arc(a,b):
    v=np.deg2rad(a-b)
    return np.rad2deg(np.arctan2(np.sin(v),np.cos(v)))

def geometry(d,u,error,half):
    ok=(abs(d)>EPS)&(abs(u)>EPS)&(np.sign(d)==np.sign(u))&(abs(error)>=half)
    ok &= (abs(abs(d)-180)>EPS)&(abs(abs(u)-180)>EPS)&(abs(abs(d)-abs(u))>EPS)
    return np.where(ok,np.sign(abs(d)-abs(u)),0).astype(int)

def inputs(env):
    seqs=json.loads((SOURCE/"tasks/seq-data"/f"seq-data_config-{env}_nseq-100_seed-1.json").read_text())["seqs"]
    lookup={np.array(rec["obs"],dtype="<f8").tobytes():i for i,rec in enumerate(seqs)}
    ids=[]; allrows=[]; indexes=[]
    for path in sorted((FINAL/"data"/env).glob("sub-*")):
        ids.append(path.name[4:])
        rows=sorted((json.loads(p.read_text()) for p in path.glob("*_block-*.json")),key=lambda r:r["blockIdx"])
        assert [r["blockIdx"] for r in rows]==list(range(15))
        idx=[lookup[np.array(r["obs"],dtype="<f8").tobytes()] for r in rows]
        assert len(set(idx))==15
        for j,row in zip(idx,rows):
            assert row["hmean"]==seqs[j]["hmean"] and row["hsd"]==seqs[j]["hsd"]
        indexes.append(idx);allrows.append(rows)
    return ids,np.array(indexes),{key:np.array([[r[key] for r in rows] for rows in allrows]) for key in ("betloc","betwid","obs","hmean","hsd")}

def cluster(values,influence,pid,sid):
    def variance(groups):
        _,codes=np.unique(groups,return_inverse=True)
        totals=np.bincount(codes,weights=influence)
        n=len(totals)
        return (totals@totals)*n/(n-1)
    vp=variance(pid);vs=variance(sid);vi=variance(pid*100+sid)
    var=vp+vs-vi
    assert var>0
    se=np.sqrt(var);df=29  # Frozen cohort-level t reference for all comparisons.
    h=t.ppf(.975,df)*se
    return dict(mean=float(values),se=float(se),ci95=[float(values-h),float(values+h)],
                p_two=float(2*t.sf(abs(values/se),df)),n_people=len(np.unique(pid)),n_sequences=len(np.unique(sid)),
                participant_se=float(np.sqrt(vp)),sequence_se=float(np.sqrt(vs)))

def standardize(tag,ep,y,cell,pid,sid,per_degree=False):
    """Group x sign cell means; differentiate the dose ratio for the degrees-per-degree sensitivity."""
    groups=4*cell+2*(tag>0)+(ep>0)
    bins=np.max(cell)+1
    counts=np.bincount(groups,minlength=4*bins).reshape(-1,4)
    support=counts.min(axis=1)>=2
    n=counts.sum(axis=1)
    mass=np.zeros(bins)
    mass[support]=counts[support,:2].sum(axis=1)*counts[support,2:].sum(axis=1)/n[support]
    assert mass.sum()>0
    weight=mass/mass.sum()
    summary=[];inf=[];means=[]
    for i in (0,1):
        m=np.bincount(groups,weights=y,minlength=4*bins).reshape(-1,4)/np.maximum(counts,1)
        e=np.bincount(groups,weights=ep,minlength=4*bins).reshape(-1,4)/np.maximum(counts,1)
        g0,g1=2*i,2*i+1
        dy=m[:,g1]-m[:,g0]
        gap=e[:,g1]-e[:,g0]
        scale=np.where(support,gap,1.) if per_degree else np.full(bins,2.)
        theta=dy/scale
        value=float(weight@theta)
        same=(tag>0)==i
        residual=y-m.ravel()[groups]
        if per_degree:
            residual-=theta[cell]*(ep-e.ravel()[groups])
        phi=same*np.sign(ep)*weight[cell]*residual/(counts.ravel()[groups]*scale[cell])
        summary.append(value);inf.append(phi)
        means.append(float(weight@(gap/2)))
    ok=support[cell]
    return dict(over=summary[1],under=summary[0],over_minus_under=cluster(summary[1]-summary[0],(inf[1]-inf[0])[ok],pid[ok],sid[ok]),
                over_interval=cluster(summary[1],inf[1][ok],pid[ok],sid[ok]),under_interval=cluster(summary[0],inf[0][ok],pid[ok],sid[ok]),
                support_cells=int(support.sum()),n=int(ok.sum()),n_over=int((ok&(tag>0)).sum()),n_under=int((ok&(tag<0)).sum()),
                mean_noise_dose_deg=dict(over=means[1],under=means[0]))

def describe(value):
    return dict(mean=float(value.mean()),median=float(np.median(value)),q10=float(np.quantile(value,.1)),q90=float(np.quantile(value,.9)))

def compile_cohort(env):
    ids,idx,rec=inputs(env)
    p,w,x,m,s=(rec[k] for k in ("betloc","betwid","obs","hmean","hsd"))
    # t=1..97: old action just made, later one beam, two further placements available.
    old=p[:,:,:-3];a=p[:,:,1:-2];nxt=p[:,:,2:-1];later=p[:,:,3:]
    old_x=x[:,:,1:-2];new_x=x[:,:,2:-1];half=w[:,:,1:-2]/2
    d=arc(a,old);u=arc(old_x,old);err=arc(old_x,a)
    lab=geometry(d,u,err,half)
    tagref=common.features(x,p,w)["sign"]
    assert np.array_equal(tagref[:,:,:2],np.zeros_like(tagref[:,:,:2]))
    assert np.array_equal(lab,tagref[:,:,2:])
    raw=common.geometry(x,p,w)["sign"]
    assert np.array_equal(raw[:,:,1:-2],lab)
    oldmiss=abs(err)>=half
    before=arc(nxt,a);after=arc(later,nxt)
    noise=arc(new_x,m[:,:,2:-1]);sig=s[:,:,2:-1]
    assert np.all(abs(noise)>EPS)
    impulse=np.rad2deg(np.sin(np.deg2rad(after)));lead=np.rad2deg(np.sin(np.deg2rad(before)))
    mask=lab!=0
    # Uses the actual previous width converted to exact levels; floating 59.999... maps to 60.
    cells=np.ravel_multi_index((np.digitize(np.round(abs(d),8),[30,60,90]),(abs(err)-half>=15).astype(int),
                         (half>45).astype(int),(w[:,:,2:-1]>90).astype(int),(sig>20).astype(int),(abs(noise)/sig>=.67449).astype(int)),(4,2,2,2,2,2))
    pid=np.broadcast_to(np.arange(len(ids))[:,None,None],lab.shape)
    sid=np.broadcast_to(idx[:,:,None],lab.shape)
    def calculate(c,v,per_degree=False):
        return standardize(lab[mask],noise[mask],v[mask],c[mask],pid[mask],sid[mask],per_degree)
    out=dict(class_counts={},summaries={},unclassified={},subject_counts=[],all_scored_locations=int(tagref.size),
             eligible_window=int(mask.size),terminal_unusable=dict(over=int((raw[:,:,-2:]>0).sum()),under=int((raw[:,:,-2:]<0).sum())),
             core_geometry_mismatch=0,edge_equal_n=int(np.sum(abs(abs(err)-half)<EPS)))
    zz=np.zeros_like(cells)
    out["standardized"]=calculate(cells,impulse)
    out["unstratified"]=calculate(zz,impulse)
    out["per_degree"]=calculate(cells,impulse,True)
    out["pre_beam_placebo"]=calculate(cells,lead)
    for sign,key in [(1,"over"),(-1,"under")]:
        h=lab==sign;out["class_counts"][key]=int(h.sum())
        old_correction=np.sign(err)
        expect_sign=-np.sign(d) if sign==1 else np.sign(d)
        assert np.array_equal(old_correction[h],expect_sign[h])
        tag_gap=np.abs(abs(d[h])-abs(u[h]))
        assert np.max(abs(tag_gap-abs(err[h])))<1e-8
        new_pull=arc(new_x,nxt)
        out["summaries"][key]=dict(move=describe(abs(d[h])),old_error_beyond_half=describe(tag_gap-half[h]),abs_next_noise=describe(abs(noise[h])),
             next_noise_positive=float((noise[h]>0).mean()),wide_tag=float((half[h]>45).mean()),wide_next=float((w[:,:,2:-1][h]>90).mean()),
             next_low_sd=float((sig[h]==10).mean()),new_pull_opposes_old_repair=float((new_pull[h]*old_correction[h]<-EPS).mean()),
             new_pull_same_old_repair=float((new_pull[h]*old_correction[h]>EPS).mean()),
             intervening_action_same_repair=float((before[h]*old_correction[h]>EPS).mean()),intervening_stay=float((abs(before[h])<=EPS).mean()))
    partition=np.full(lab.shape,"classified",dtype="<U25")
    for name,cond in [("catch",~oldmiss),("antipode",(abs(abs(d)-180)<=EPS)|(abs(abs(u)-180)<=EPS)),
                      ("stay",abs(d)<=EPS),("beam_at_old",abs(u)<=EPS),("opposite",d*u<0),("tie",abs(abs(d)-abs(u))<=EPS)]:
        hits=(partition=="classified")&(lab==0)&cond
        partition[hits]=name
    assert np.all((partition=="classified")==mask)
    out["unclassified"]=dict(Counter(partition[~mask].ravel()))
    wrong=partition=="opposite"
    out["wrong_way_undo"]=dict(wrong_total=int(wrong.sum()),original_width_fixed=int((wrong&(abs(u)<half)).sum()),
                                undo_center_and_width=int((wrong&(abs(u)<w[:,:,:-3]/2)).sum()),
                                classified_over_original_center_would_catch=int(((lab==1)&(abs(u)<half)).sum()))

    out["all_tags_over_under_n"]=[int((raw>0).sum()),int((raw<0).sum())]
    out["raw_stationary_and_tie_flags"]={key:int(z.sum()) for key,z in dict(stay=abs(d)<=EPS,old_beam_tie=abs(u)<=EPS,
                               equal_distance=abs(abs(d)-abs(u))<=EPS,antipodal=(abs(abs(d)-180)<=EPS)|(abs(abs(u)-180)<=EPS)).items()}
    for person,id_ in enumerate(ids):
        hh=mask[person];groups=lab[person][hh];ns=noise[person][hh];yy=impulse[person][hh]
        betas=[]
        for z in (1,-1):
            plus=yy[(groups==z)&(ns>0)];minus=yy[(groups==z)&(ns<0)]
            betas.append(float((plus.mean()-minus.mean())/2) if len(plus) and len(minus) else None)
        out["subject_counts"].append(dict(subject=id_,over=int((groups==1).sum()),under=int((groups==-1).sum()),
                                         raw_response_over=betas[0],raw_response_under=betas[1]))
    assert sum(out["class_counts"].values())+sum(out["unclassified"].values())==out["eligible_window"]
    return out

def tests():
    # Columns are preceding paddle, new paddle, revealed beam, chosen width, expected tag.
    cases=[(350,45,10,60,1),(350,10,55,60,-1),(350,10,55,120,0),(10,350,305,60,-1),
           (0,0,90,60,0),(0,45,300,60,0),(5,5,5,60,0),(0,180,90,60,0),(0,60,180,60,0)]
    for p,a,x,w,z in cases:
        for rot in (0,73,-91,230):
            assert geometry(arc((a+rot)%360,(p+rot)%360),arc((x+rot)%360,(p+rot)%360),arc((x+rot)%360,(a+rot)%360),w/2)==z
    return len(cases)*4

if __name__=="__main__":
    checks=tests();out={env:compile_cohort(env) for env in ENVS}
    (HERE/"results.json").write_text(json.dumps(dict(check_cases=checks,environments=out),indent=2,allow_nan=False)+"\n")
    with (HERE/"participants.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=("environment",*out[ENVS[0]]["subject_counts"][0]))
        writer.writeheader()
        for env,row in out.items():
            for item in row["subject_counts"]:writer.writerow(dict(environment=env,**item))
    for env,v in out.items():
        print(env,v["class_counts"],v["unclassified"],{key:(sub["over_minus_under"]["mean"],sub["over_minus_under"]["ci95"],sub["n"]) for key,sub in v.items() if isinstance(sub,dict) and "over_minus_under" in sub})
