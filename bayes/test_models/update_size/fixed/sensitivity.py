"""Secondary eligibility definition and separate interventions for each literal sign."""
from evaluate import HERE,WORK,ARMS,c,np,json,write,categories,targets,fit_problem
from report import paired

LITERAL={'literal':(0,0,4),'literal_reverse':(0,0,-4),'neutral':(0,0,0),
         'over_2_only':(0,2,2),'under_half_only':(0,-2,2),
         'over_half_only':(0,-2,-2),'under_2_only':(0,2,-2)}


def person(i):
    data,archive=c.inputs();obs,paddle,width=data.obs[i],data.paddle[i],data.width[i]
    g=c.features(obs,paddle,width);base=categories(g);wide=base.copy()
    stay=(g['miss']&(abs(g['prior_move'])<=1e-9)&(abs(g['u'])>1e-9)&(abs(g['u'])<180.-1e-9))
    stay[:,:2]=False
    assert (base[stay]==1).all()
    wide[stay]=3
    out={f'{tag}_{a}':np.empty(base.shape) for tag in ('nominal','stay') for a in LITERAL}
    for a in ('candidate','rival','reverse','free','straddle','immediate'): out['stay_'+a]=np.empty(base.shape)
    folds=[]
    for f,old in enumerate(archive[i]['folds']):
        train,test=c.fold_masks(f);sd=old['noise_sd'];params=old['params']
        score=c.paper_scorer(obs[test],paddle[test],params)
        detail=fit_problem(obs[train],paddle[train],wide[train],sd,params)
        for tag,kind in [('nominal',base),('stay',wide)]:
            for a,q in LITERAL.items():out[tag+'_'+a][test]=score(targets(obs[test],kind[test],sd,q,False))
        for a in ('candidate','rival','reverse','free','straddle','immediate'):
            val=score(targets(obs[test],wide[test],sd,detail[a]['q'],a=='immediate'))
            out['stay_'+a][test]=val
            detail[a]['heldout_nll']=-val.mean()
        folds.append(dict(fold=f,test_blocks=old['test_blocks'],models=detail))
    np.savez_compressed(WORK/f'stay-{i:02}.npz',**out,added_under=stay)
    write(WORK/f'stay-{i:02}.json',dict(subject=data.ids[i],folds=folds))
    print(f'Secondary {i+1}/30',flush=True)


def aggregate():
    data,_=c.inputs();rec=[];arr={}
    for i in range(30):
        rec.append(json.loads((WORK/f'stay-{i:02}.json').read_text()))
        with np.load(WORK/f'stay-{i:02}.npz') as z:
            for k in z.files: arr.setdefault(k,[]).append(z[k])
    arr={k:np.stack(v) for k,v in arr.items()}
    assert all(v.shape==(30,15,99) and np.isfinite(v).all() for v in arr.values())
    with np.load(HERE/'heldout.npz') as z:
        old=z['kind'];assert np.array_equal(z['subjects'],data.ids)
        for a in ('literal','literal_reverse','neutral'): assert np.max(abs(z[a]-arr['nominal_'+a]))<1e-10
        pairs={f'{tag}_{a}_over_{b}':paired(arr[f'{tag}_{a}']-arr[f'{tag}_{b}'])
               for tag in ('stay','nominal') for a,b in [(x,'neutral') for x in LITERAL if x!='neutral']+[('literal','literal_reverse')]}
        for a,b in [('candidate','rival'),('reverse','rival'),('free','rival'),('candidate','immediate')]:
            pairs[f'stay_{a}_over_{b}']=paired(arr['stay_'+a]-arr['stay_'+b])
        for a in ('candidate','rival','literal','literal_reverse'):
            pairs[f'stay_{a}_over_nominal_{a}']=paired(arr['stay_'+a]-z[a])
        for a,b in [('literal','neutral'),('literal_reverse','neutral'),('candidate','rival')]:
            for j,label in [(2,'over'),(3,'under')]:pairs[f'nominal_{a}_over_{b}_at_{label}']=paired(z[a]-z[b],old==j)
    added=arr['added_under'];counts=dict(nominal_overs=int((old==2).sum()),nominal_unders=int((old==3).sum()),
               added_stay_unders=int(added.sum()),stay_inclusive_unders=int((old==3).sum()+added.sum()),
               people_with_extra=int(np.any(added,axis=(1,2)).sum()))
    np.savez_compressed(HERE/'sensitivity_heldout.npz',subjects=data.ids,**arr)
    write(HERE/'sensitivity_results.json',dict(n_responses=44550,counts=counts,subjects=rec,
                                     mean_nll={k:-v.mean() for k,v in arr.items() if k!='added_under'},contrasts=pairs))
    for k,r in pairs.items():print(k,round(r['mean'],6),np.round(r['ci95'],6),r['better'],r['tied'],r['worse'])
    print(counts)

if __name__=='__main__':
    for i in range(30):person(i)
    aggregate()
