"""Exploratory beam-noise rival. Width-only fits with a common direction readout."""
from evaluate import *

def run():
    data=engine.load_data()
    source=np.load(HERE/"heldout.npz")
    fits=json.loads((HERE/"results.json").read_text())["subjects"]
    observed=source["wide"].astype(float)
    direction=source["clockwise"].astype(float)
    eligible=source["eligible"]
    F=all_filters(data,variable_noise=True)
    arms=("neutral","transient","recurrent")
    width_ll={a:np.zeros_like(observed) for a in arms}
    dir_ll={a:np.zeros_like(observed) for a in arms}
    subjects=[]
    for i,subject in enumerate(data.ids):
        base=base_width(data,i)
        common={p[:2]:shared_width(base,F[p][:,i]) for p in settings() if p[2]==1}
        widths={p:width_design(common[p[:2]],v[:,i]) for p,v in F.items()}
        folds=[]
        for f in range(5):
            test=FOLDS==f
            choice={}
            for p,X in widths.items():
                off=(*p[:2],1,False)
                start=choice[off][0] if off in choice else None
                choice[p]=fit(X[~test].reshape(-1,X.shape[-1]),observed[i,~test].ravel(),start)
            dcoeff=fits[i]["folds"][f]["direction_coeff"]
            results={}
            for a in arms:
                adm=[p for p in choice if p[2]==1 or (a!="neutral" and p[3]==(a=="recurrent"))]
                p=min(adm,key=lambda k:choice[k][1])
                width_ll[a][i,test]=log_scores(widths[p][test],observed[i,test],choice[p][0])
                dir_ll[a][i,test]=log_scores(dir_design(data,i,F[p][:,i])[test],direction[i,test],dcoeff)
                results[a]=dict(setting=p,width_coeff=choice[p][0].tolist(),penalized_train_loss=choice[p][1])
            folds.append(dict(test_blocks=np.flatnonzero(test).tolist(),arms=results))
        subjects.append(dict(subject=subject,folds=folds))
    full=np.ones_like(observed,dtype=bool)
    summary=dict(noise_over_volatility_width=paired(width_ll["recurrent"]-source["recurrent"],full),
                 noise_over_volatility_direction=paired(dir_ll["recurrent"]-source["direction_recurrent"],eligible),
                 within_noise_recurrent_width=paired(width_ll["recurrent"]-width_ll["transient"],full),
                 within_noise_recurrent_direction=paired(dir_ll["recurrent"]-dir_ll["transient"],eligible),
                 noise_width_loss={a:float(-v.mean()) for a,v in width_ll.items()},
                 noise_direction_loss={a:float(-np.mean((v*eligible).sum(axis=(1,2))/eligible.sum(axis=(1,2)))) for a,v in dir_ll.items()})
    np.savez_compressed(HERE/"noise_heldout.npz",subjects=data.ids,**width_ll,**{"direction_"+a:v for a,v in dir_ll.items()})
    (HERE/"noise_results.json").write_text(json.dumps(dict(summary=summary,subjects=subjects),indent=1,allow_nan=False)+"\n")
    print({k:v.get("gain",v) for k,v in summary.items()})
if __name__=="__main__":run()
