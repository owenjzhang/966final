"""Leave out the target participant and every test block when estimating shared update powers."""
from itertools import product
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
FINE="--fine" in sys.argv
OUTPUT=HERE/"fine" if FINE else HERE
OUTPUT.mkdir(exist_ok=True)
WORK=HERE/(".work_fine" if FINE else ".work")
WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.special import erf, i0e
from scipy.stats import t, ttest_1samp

BAYES=HERE.parents[2]
RICH=BAYES/"test_models/visible_target/author_gain/results.json"
STEP=.25 if FINE else .5
H_VALUES=np.arange(-.5,.5+STEP/2,STEP)
CLASS_VALUES=np.arange(-1,1+STEP/2,STEP)
GRID=np.array(sorted(product(H_VALUES,CLASS_VALUES,CLASS_VALUES),
                     key=lambda row:(sum(x*x for x in row),abs(row[2]-row[1]),row)))
MASKS={"candidate":GRID[:,1]>=GRID[:,2], "rival":GRID[:,1]==GRID[:,2],
       "reverse":GRID[:,1]<=GRID[:,2],"free":np.ones(len(GRID),bool),
       "neutral":(GRID==0).all(axis=1)}
LAYERS=("paper","rich")
FULL_ARMS=(*MASKS,"report_blind_storage","report_symmetric_storage")

def exponents(sign,miss,log_weights):
    hu,over,under=2.**np.asarray(log_weights,float)
    return np.select([sign>0,sign<0,miss],[over,under,hu],default=1.)

def rich_scorer(obs,paddle,pars,components):
    p0=paddle[:,:-1]
    moved=c.circ(paddle[:,1:],p0)
    err=abs(c.circ(obs[:,:-1],p0))
    sigma=pars["sigma_resp"]*np.sqrt(2)
    pm=(1-pars["p_stay_lapse"])*erf(err/sigma)/erf(180/sigma)
    def norm(k):
        return np.log(360*i0e(k))
    with np.errstate(divide="ignore"):
        stay=np.log1p(-pm)+3283*(np.cos(np.deg2rad(moved))-1)-norm(3283)
        terms=[]
        for arm in components:
            k=3283/(1+arm["extra_scale_deg"]**2)
            terms.append((arm["gain"],k,np.log(pm)+np.log(arm["move_share"])-norm(k)))
    def score(aim):
        delta=c.circ(aim,p0)
        vals=stay.copy()
        for gain,k,base in terms:
            vals=np.logaddexp(vals,base+k*(np.cos(np.deg2rad(moved-gain*delta))-1))
        return vals
    return score

def settings(data,archive,rich,s):
    o,p=data.obs[s],data.paddle[s]
    g=c.features(o,p,data.width[s])
    settings=[]
    assert data.ids[s]==rich[s]["subject"]
    for f,old in enumerate(archive[s]["folds"]):
        trained=rich[s]["folds"][f]
        tr,te=c.fold_masks(f)
        assert trained["test_blocks"]==old["test_blocks"]==np.where(te)[0].tolist()
        assert old["noise_sd"]==trained["noise_sd"]
        scorers=(c.paper_scorer(o,p,old["params"]),
                 rich_scorer(o,p,old["params"],trained["models"]["two_gains_two_widths"]["components"]))
        settings.append((old["noise_sd"],scorers,tr,te))
    return o,g,settings

def train_person(data,archive,rich,s):
    o,g,settings_s=settings(data,archive,rich,s)
    train=np.empty((5,len(GRID),2))
    for ix,weights in enumerate(GRID):
        b=exponents(g["sign"],g["miss"],weights)
        by_sd={}
        for f,(sd,scorers,tr,te) in enumerate(settings_s):
            if sd not in by_sd:
                by_sd[sd]=c.trajectory(o,sd,b)
            for l,score in enumerate(scorers):
                train[f,ix,l]=score(by_sd[sd])[tr].sum()
    return train

def select(scores,mask):
    eligible=np.flatnonzero(mask)
    return int(eligible[np.argmax(scores[eligible])])

def paired(delta):
    per=delta.mean(axis=(1,2))
    m=per.mean()
    se=per.std(ddof=1)/np.sqrt(len(per))
    h=t.ppf(.975,len(per)-1)*se
    return dict(mean=m,sem=se,ci=[m-h,m+h],p=1. if np.all(abs(per)<1e-14) else ttest_1samp(per,0).pvalue,
                wins=int((per>1e-10).sum()),losses=int((per < -1e-10).sum()))

def run():
    data,archive=c.inputs()
    rich=json.loads(RICH.read_text())["subjects"]
    train=[]
    for s in range(len(data.ids)):
        cache=WORK/f"train-{s}.npy"
        if not cache.exists():
            np.save(cache,train_person(data,archive,rich,s))
        train.append(np.load(cache))
    train=np.stack(train)  # participant, fold, shared coefficients, motor layer
    donor=train.sum(axis=0)[None]-train
    n,b,j=data.obs.shape
    assert len(data.ids)==30
    saved={name:np.full((n,b,j-1),np.nan) for l in LAYERS for a in FULL_ARMS
           for name in [a if l=="paper" else l+"_"+a]}
    selections=np.full((n,5,2,len(MASKS)),-1,int)
    counts=np.zeros((n,5,2),int)
    for s in range(n):
        o,g,ss=settings(data,archive,rich,s)
        for f,(sd,scorers,tr,te) in enumerate(ss):
            sign=g["sign"][te]
            miss=g["miss"][te]
            counts[s,f]=[(g["sign"][tr]==label).sum() for label in (1,-1)]
            for l,layer in enumerate(LAYERS):
                choices={a:select(donor[s,f,:,l],m) for a,m in MASKS.items()}
                selections[s,f,l]=list(choices.values())
                aims={}
                for arm in FULL_ARMS:
                    ix=choices.get(arm,choices["candidate"])
                    weights=GRID[ix]
                    b_read=exponents(sign,miss,weights)
                    b_store=None
                    if arm=="report_blind_storage":
                        b_store=exponents(sign,miss,GRID[choices["rival"]])
                    if arm=="report_symmetric_storage":
                        unsigned=weights[1:].mean()
                        b_store=exponents(sign,miss,[weights[0],unsigned,unsigned])
                    key=(ix,arm if b_store is not None else None)
                    if key not in aims:
                        aims[key]=c.trajectory(o[te],sd,b_read,retained=b_store)
                    # Extend to the held-out block positions to reuse precomputed score terms.
                    target=np.zeros_like(g["sign"],dtype=float)
                    target[te]=aims[key]
                    saved[arm if layer=="paper" else layer+"_"+arm][s,te]=scorers[l](target)[te]
    assert all(np.isfinite(a).all() for a in saved.values())
    summary={}
    for l,layer in enumerate(LAYERS):
        prefix="" if l==0 else layer+"_"
        scores={a:saved[prefix+a] for a in FULL_ARMS}
        ab=[("candidate","rival"),("reverse","rival"),("free","rival"),("candidate","reverse"),
            ("rival","neutral"),("candidate","report_blind_storage"),("candidate","report_symmetric_storage")]
        summary[layer]=dict(loss={a:-v.mean() for a,v in scores.items()},
                            contrasts={a+"_vs_"+b:paired(scores[a]-scores[b]) for a,b in ab},
                            selected={})
        for k,a in enumerate(MASKS):
            rows,freq=np.unique(GRID[selections[:,:,l,k]].reshape(-1,3),axis=0,return_counts=True)
            summary[layer]["selected"][a]=[{"h_over_under_log2":r.tolist(),"target_folds":int(v)} for r,v in zip(rows,freq)]
    summary["sparse"]={label:dict(zero=int((counts[:,:,i]==0).sum()),under_five=int((counts[:,:,i]<5).sum()),
                                  minimum=int(counts[:,:,i].min()),maximum=int(counts[:,:,i].max()))
                       for i,label in enumerate(("over","under"))}
    fp=OUTPUT/"heldout.npz"
    np.savez_compressed(fp,subjects=data.ids,**saved)
    np.savez_compressed(OUTPUT/"profiles.npz",grid=GRID,arms=list(MASKS),layers=LAYERS,
                        counts=counts,train=train,selected=selections)
    (OUTPUT/"results.json").write_text(json.dumps(summary,indent=2)+"\n")
    for layer in LAYERS: print(layer,summary[layer]["contrasts"]["candidate_vs_rival"])
    print(summary["sparse"])

if __name__=="__main__":
    run()
