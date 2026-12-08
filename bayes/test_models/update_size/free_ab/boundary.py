"""Check whether broad finite search boundaries materially change predictions."""
from evaluate import HERE,c,np,json,write,aim
from report import paired
from scipy.optimize import minimize


def main():
    data,_=c.inputs();r=json.loads((HERE/'results.json').read_text());rec=[]
    with np.load(HERE/'heldout.npz') as z:stored={k:z[k].copy() for k in ('free','blind','neutral')}
    original={k:v.copy() for k,v in stored.items()}
    for i,sub in enumerate(r['subjects']):
        sign=c.features(data.obs[i],data.paddle[i],data.width[i])['sign']
        for f,fold in enumerate(sub['folds']):
            tr,te=c.fold_masks(f);sd=fold['sd'];params=fold['params']
            for arm,pars in [('free',[fold['logA'],fold['logB']]),('blind',[fold['logC']])]:
                pars=np.asarray(pars);hit=abs(pars)>=11.9
                if not hit.any():continue
                score_tr=c.paper_scorer(data.obs[i,tr],data.paddle[i,tr],params)
                def coeff(q):return tuple(q) if arm=='free' else (q[0],q[0])
                def ll(q):return score_tr(aim(data.obs[i,tr],sign[tr],sd,*coeff(q))).sum()
                start=ll(pars);best=(start,pars)
                for shift in (.5,1.,2.):
                    seed=np.clip(pars+np.sign(pars)*hit*shift,-14.,14.)
                    simplex=np.repeat(seed[None,:],len(seed)+1,axis=0)
                    for j in range(len(pars)):
                        simplex[j+1,j]+=-.1 if seed[j]+.1>14. else .1
                    opt=minimize(lambda q:-ll(q),seed,method='Nelder-Mead',bounds=[(-14.,14.)]*len(pars),
                                 options={'initial_simplex':simplex,'maxiter':100,'xatol':.0005,'fatol':1e-8})
                    for q in (seed,opt.x):
                        val=ll(q)
                        if val>best[0]+1e-9:best=(val,q.copy())
                score_te=c.paper_scorer(data.obs[i,te],data.paddle[i,te],params)
                extended=score_te(aim(data.obs[i,te],sign[te],sd,*coeff(best[1])))
                stored[arm][i,te]=extended
                rec.append(dict(person=sub['subject'],fold=f,arm=arm,base_log2=pars.tolist(),wider_log2=best[1].tolist(),
                    train_ll_gain=best[0]-start,heldout_gain=(extended-original[arm][i,te]).mean(),
                    training_over=fold['n_over'],training_under=fold['n_under']))
    out=dict(expanded_bound_log2=14,changes=rec,
             max_training_ll_improvement=max(x['train_ll_gain'] for x in rec),
             full_sample_change={k:paired(stored[k]-original[k]) for k in ('free','blind')},
             wider_box_free_over_blind=paired(stored['free']-stored['blind']),wider_box_free_over_neutral=paired(stored['free']-stored['neutral']))
    write(HERE/'boundary_checks.json',out)
    print(len(rec),out['max_training_ll_improvement'],out['wider_box_free_over_blind']['mean'],
          out['wider_box_free_over_neutral']['mean'],[(k,v['mean']) for k,v in out['full_sample_change'].items()])

if __name__=='__main__':main()
