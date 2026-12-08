"""Post-hoc sensitivity to intended-amplitude-dependent landing scatter."""
from evaluate import *

ARMS = ("repair","fixed","rounded")
BOUNDS_S = [*BOUNDS[:2],(np.log(.5),np.log(40)),(0,1),(0,1),(0,6.25)]

def build():
    lib=WORK/"regret_scatter.dylib"
    deps=[HERE/"scatter.cpp",BAYES/"test_models/movement_precision/precision.cpp",BAYES/"core/response.hpp"]
    if not lib.exists() or lib.stat().st_mtime<max(p.stat().st_mtime for p in deps):
        subprocess.run([*engine.COMPILE,"-I",str(BAYES/"core"),str(deps[0]),"-o",str(lib)],check=True)
    engine.library()
    fn=ctypes.CDLL(str(lib)).with_scatter
    ar=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[ar,ctypes.c_int,ar,ctypes.c_int,ar,ar]
    fn.restype=ctypes.c_double
    return fn

def score(fn,rows,x,strict=False):
    g=np.empty(6)
    terms=np.empty(len(rows))
    ll=fn(rows,len(rows),x,strict,g,terms)
    return ll,g,terms

def run():
    fn=build()
    rows=rows_for(np.array([25.,48.,-70.]),np.array([10.,6.,-12.]),np.array([8.,9.,-6.]),np.array([2.,18.,0.]))
    x=np.array([2.4,.2,2.,.7,.3,1.2])
    numeric=approx_fprime(x,lambda p:score(fn,rows,p)[0],1e-7)
    np.testing.assert_allclose(score(fn,rows,x)[1],numeric,atol=1e-5)
    data=engine.load_data()
    main=json.loads((HERE/"results.json").read_text())['subjects']
    logs={a:np.empty((30,15,99)) for a in ARMS}
    people=[]
    max_error=0.
    for i,s in enumerate(main):
        obs,loc=data.obs[i],data.paddle[i]
        half=data.width[i,:,:-1]/2
        e=engine.circ_diff(obs[:,:-1],loc[:,:-1])
        actual=engine.circ_diff(loc[:,1:],loc[:,:-1])
        cache={}
        folds=[]
        for f,rec in enumerate(s['folds']):
            held=FOLD==f
            assert np.array_equal(rec['test_blocks'],np.flatnonzero(held))
            sd0=rec['models']['null']['noise_sd']
            candidates=dict.fromkeys([sd0,float(np.clip(sd0*.65,2,60)),float(np.clip(sd0*1.5,2,60)),8.,20.,40.])
            fr={}
            for a in ARMS:
                prev=rec['models'][a]
                start=np.array([np.log(prev['sigma_resp']),prev['p_stay_lapse'],np.log(prev['move_sd_deg']),prev['bayes_gain'],prev['repair_gain'],0.])
                corr=excess(e,half if a=='repair' else half[~held].mean())
                if a=='rounded':
                    corr=np.sign(e)*10*(np.logaddexp(0,(abs(e)-half)/10)-np.logaddexp(0,-half/10))
                best_ll=-np.inf
                for sd in candidates:
                    if sd not in cache: cache[sd]=calc_ideal(obs,loc,sd)
                    r=rows_for(e,actual,cache[sd],corr)[~held].reshape(-1,5)
                    def objective(xx):
                        ll,g,_=score(fn,r,xx)
                        return -ll/len(r),-g/len(r)
                    current=start.copy()
                    current[5]=.8
                    result=minimize(objective,current,jac=True,method='L-BFGS-B',bounds=BOUNDS_S,options=dict(ftol=2e-11,gtol=1e-6,maxls=40,maxiter=160))
                    for ll,xx in [(-result.fun*len(r),result.x),(score(fn,r,start)[0],start)]:
                        if ll>best_ll: best_ll,best_sd,best_x=ll,sd,xx
                rows=rows_for(e,actual,cache[best_sd],corr)
                r=rows[held].reshape(-1,5)
                held_terms=score(fn,r,best_x,True)[2]
                err=float(abs(held_terms-score(fn,r,best_x)[2]).max())
                max_error=max(err,max_error)
                assert err<.0001
                train_exact=score(fn,rows[~held].reshape(-1,5),best_x,True)[0]
                assert abs(train_exact-best_ll)<.001
                assert train_exact>=prev['train_ll']-.001
                logs[a][i,held]=held_terms.reshape(3,99)
                fr[a]=dict(noise_sd=best_sd,sigma_resp=np.exp(best_x[0]),p_stay_lapse=best_x[1],floor_sd_deg=np.exp(best_x[2]),bayes_gain=best_x[3],repair_gain=best_x[4],signal_slope=.2*np.sqrt(best_x[5]),train_ll=train_exact,heldout_loss=-held_terms.mean())
            folds.append(dict(fold=f,test_blocks=rec['test_blocks'],models=fr))
        people.append(dict(subject=s['subject'],folds=folds,loss={a:-logs[a][i].mean() for a in ARMS}))
        print(i+1,flush=True)
    loss={a:-v.mean(axis=(1,2)) for a,v in logs.items()}
    summary=dict(loss={a:v.mean() for a,v in loss.items()},gains={a:paired(loss[a]-loss['repair']) for a in ('fixed','rounded')},max_abs_interpolation_error=max_error)
    (HERE/'scatter_results.json').write_text(json.dumps(dict(summary=summary,subjects=people),allow_nan=False,indent=1)+'\n')
    np.savez_compressed(HERE/'scatter_heldout.npz',subjects=data.ids,**logs)
    print(summary)
if __name__=='__main__':run()
