"""Exact crossed timing study of signed updates and direct corrections."""
import itertools
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
from scipy.stats import t

# Low-complexity candidates precede competing ties. Model tuple is g0,g1,a,b,v0,v1.
PARAM=np.array(list(itertools.product((0,-1,1),repeat=4)),float)
MOTOR=np.array(list(itertools.product((0,-.5,.5),repeat=2)))
GRID=np.array([(*v,*m) for v in PARAM for m in MOTOR])
G0,G1,A,B,V0,V1=GRID.T
allrows=np.ones(len(GRID),bool)
no_motor=(V0==0)&(V1==0)
unsigned=(A==0)&(B==0)
MODELS={
    "ordinary":(GRID==0).all(axis=1),
    "motor_only":(GRID[:,:4]==0).all(axis=1),
    "unsigned_plain":unsigned&no_motor,
    "unsigned_motor":unsigned,
    "concurrent":B==0,
    "concurrent_user":(B==0)&(A>=0),
    "concurrent_reverse":(B==0)&(A<=0),
    "lag_user":(A==0)&(B>=0),
    "lag_reverse":(A==0)&(B<=0),
    "both_user":B>=0,
    "both_reverse":B<=0,
    "both_free":allrows,
    "both_user_no_motor":(B>=0)&no_motor,
}
MATRIX_NAMES=(*MODELS,"frozen_drop_lag","frozen_discard_lag")
CONTRASTS=[
    ("both_user","concurrent"),("both_reverse","concurrent"),("both_free","concurrent"),
    ("concurrent","unsigned_motor"),("concurrent_user","unsigned_motor"),
    ("concurrent_reverse","unsigned_motor"),("lag_user","unsigned_motor"),
    ("lag_reverse","unsigned_motor"),("both_user","lag_user"),("lag_user","concurrent"),
    ("unsigned_motor","unsigned_plain"),("unsigned_plain","ordinary"),("motor_only","ordinary"),
    ("both_user","both_user_no_motor"),("both_user","frozen_drop_lag"),
    ("both_user","frozen_discard_lag"),
]


def histories(obs,paddle,width):
    current=c.geometry(obs,paddle,width)
    current={k:v[...,:-1] for k,v in current.items()}
    lagged=c.features(obs,paddle,width)
    cc=current["sign"]; lc=lagged["sign"]
    def repair(g):
        return -g["sign"]*np.sign(g["prior_move"])*np.minimum(abs(g["error"]),30.)
    return cc,lc,repair(current),repair(lagged)


def beta(v,cc,lc):
    return np.exp2(np.clip(v[0]*abs(cc)+v[1]*abs(lc)+v[2]*cc+v[3]*lc,-2,2))


def paired(gain,mask):
    n=mask.sum(axis=(1,2))
    val=np.sum(np.where(mask,gain,0.),axis=(1,2))[n>0]/n[n>0]
    avg=val.mean(); se=val.std(ddof=1)/np.sqrt(len(val))
    ci=t.ppf(.975,len(val)-1)*se
    return dict(gain=avg,se=se,ci=[avg-ci,avg+ci],n=int(n.sum()),people=len(val),
                p=2*t.sf(abs(avg)/se,len(val)-1) if se else 1.,
                better=int((val>1e-10).sum()),worse=int((val< -1e-10).sum()),
                tied=int((abs(val)<=1e-10).sum()),per_person=val.tolist())


def run():
    d,archive=c.inputs(); shape=d.obs[:,:,:-1].shape
    assert shape==(30,15,99)
    held={a:np.full(shape,np.nan) for a in MATRIX_NAMES}
    aligned=np.zeros(shape,bool); conflict=aligned.copy()
    c_all,l_all,u_all,v_all=histories(d.obs,d.paddle,d.width)
    sub=[]
    for i,record in enumerate(archive):
        o,p=d.obs[i],d.paddle[i]
        cc,lc,rc,rl=c_all[i],l_all[i],u_all[i],v_all[i]
        betas=np.stack([beta(v,cc,lc) for v in PARAM])
        adjustments=MOTOR[:,0,None,None]*rc+MOTOR[:,1,None,None]*rl
        cache={}
        folds=[]
        for f,row in enumerate(record["folds"]):
            sd=row["noise_sd"]; params=row["params"]
            tr,te=c.fold_masks(f)
            score=c.paper_scorer(o,p,params)
            if sd not in cache:
                cache[sd]=c.trajectory(o[None,:,:-1],sd,betas)
            aims=cache[sd]
            all_ll=score(aims[:,None]+adjustments[None]).reshape(-1,*lc.shape)
            assert np.isfinite(all_ll).all()
            total=all_ll[:,tr].sum(axis=(1,2))-.5*np.sum(GRID**2,axis=1)
            fits={}
            for name,mask in MODELS.items():
                idx=np.flatnonzero(mask)[np.argmax(total[mask])]
                pars=GRID[idx]
                held[name][i,te]=all_ll[idx,te]
                fits[name]=dict(params=pars.tolist(),train_objective=float(total[idx]),
                        train_ll=float(all_ll[idx,tr].sum()),test_ll=float(all_ll[idx,te].sum()),
                        isolated_lag_over=2**(pars[1]+pars[3]),isolated_lag_under=2**(pars[1]-pars[3]),
                        isolated_current_over=2**(pars[0]+pars[2]),isolated_current_under=2**(pars[0]-pars[2]))
            winner=np.array(fits["both_user"]["params"])
            ab=winner.copy(); ab[3]=0
            adjust=winner[4]*rc+winner[5]*rl
            abidx=np.flatnonzero((PARAM==ab[:4]).all(axis=1))[0]
            held["frozen_drop_lag"][i,te]=score(aims[abidx]+adjust)[te]
            b=beta(winner,cc,lc); mem=beta(ab,cc,lc)
            held["frozen_discard_lag"][i,te]=score(c.trajectory(o,sd,b,retained=mem)+adjust)[te]
            prior=np.roll(aims[0],1,axis=-1)
            innovation=c.circ(o[:,:-1],prior); innovation[:,0]=0
            signal=lc*innovation
            eligible=(lc!=0)&(abs(innovation)>2)&(abs(innovation)<180-1e-9)
            aligned[i,te]=(eligible&(signal*rl>0))[te]
            conflict[i,te]=(eligible&(signal*rl<0))[te]
            folds.append(dict(f=f,test_blocks=np.flatnonzero(te).tolist(),sd=sd,models=fits))
        sub.append(dict(subject=record["subject"],folds=folds))
        print(i+1,flush=True)
    full=np.ones(shape,bool)
    masks={"over":l_all>0,"under":l_all<0,"unclassified":l_all==0,
           "previous_only":(l_all!=0)&(c_all==0),"both_classified":(l_all!=0)&(c_all!=0),
           "aligned":aligned,"conflict":conflict}
    summary={a+"_over_"+b:paired(held[a]-held[b],full) for a,b in CONTRASTS}
    subsets={k:paired(held["both_user"]-held["concurrent"],m) for k,m in masks.items()}
    losses={k:float(-np.mean(x)) for k,x in held.items()}
    assert all(np.isfinite(x).all() for x in held.values())
    out=dict(primary="both_user_over_concurrent",contrasts=summary,subsets=subsets,losses=losses,subjects=sub)
    np.savez_compressed(HERE/"heldout.npz",subjects=d.ids,current= c_all,lag=l_all,
                        aligned=aligned,conflict=conflict,**held)
    (HERE/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    print(summary["both_user_over_concurrent"])
if __name__=="__main__":run()
