"""Independent filter, state enumeration, normalization, causal and historical checks."""
import itertools
from evaluate import *
from scipy.special import erf, logsumexp

def independent(rows,x):
    a,stay,actual,aim,surprise,position,loss,cm=np.moveaxis(rows,-1,0)
    p=(1-x[1])*erf(a/(np.exp(x[0])*np.sqrt(2)))/erf(180/(np.exp(x[0])*np.sqrt(2)))
    k=np.exp(x[2])
    def emission(g,m):
        with np.errstate(divide="ignore"):
            return np.logaddexp(np.log1p(-m*p)+stay,
                            np.log(m*p)+k*(np.cos(actual-g*aim)-1)-np.log(360*i0e(k)))
    el,et=emission(x[3],x[4]),emission(1.,1.)
    q=1e-10+(1-2e-10)*expit(x[5]+x[6]*surprise+x[7]*position+x[8]*loss)
    rho=x[9]
    block_count,n=stay.shape
    result=np.empty((block_count,n,3))
    previous=np.zeros(block_count)
    for t in range(n):
        w=q[:,t] if t==0 else (1-rho)*q[:,t]+rho*previous
        lt=np.log(w)+et[:,t]
        ll=np.logaddexp(lt,np.log1p(-w)+el[:,t])
        previous=np.exp(lt-ll)
        result[:,t]=np.stack([ll,w,previous],axis=1)
    return result,el,et,q

def synthetic(lib):
    x=np.array([np.log(12),.12,np.log(45),.30,.40,-.5,.3,.3,1.4,.72])
    obs=np.array([[358,4,8,60,63,49,165,177]],float)
    pad=np.array([[347,350,4,8,12,30,62,143]],float)
    width=np.full_like(obs,60.)
    miss=(abs(engine.circ_diff(obs,pad))>=width/2).astype(float)
    rows=features(lib,obs,pad,width,miss,15)
    ll,grad,out=score(lib,rows,x)
    ref,el,et,q=independent(rows,x)
    assert np.max(abs(out[:,:,:3]-ref))<1e-10
    # Joint likelihood by summing all 2^7 complete state paths.
    terms=[]
    for states in itertools.product(range(2),repeat=rows.shape[1]):
        prob=0.
        for t,on in enumerate(states):
            w=q[0,t] if t==0 else (1-x[9])*q[0,t]+x[9]*states[t-1]
            prob+=np.log(w if on else 1-w)+(et if on else el)[0,t]
        terms.append(prob)
    enumeration_error=abs(logsumexp(terms)-ll)
    assert enumeration_error<1e-10
    d=1e-6
    numeric=np.array([(score(lib,rows,x+step)[0]-score(lib,rows,x-step)[0])/(2*d) for step in d*np.eye(10)])
    grad_error=float(np.max(abs(numeric-grad)))
    assert grad_error<1e-5
    impulse=rows.copy()
    impulse[0,2,6]=1
    quiet=rows.copy()
    quiet[0,2,6]=0
    _,_,with_loss=score(lib,impulse,x)
    _,_,with_catch=score(lib,quiet,x)
    change=with_loss[0,:,1]-with_catch[0,:,1]
    assert (change[:2]==0).all() and change[2]>0 and change[3]>0
    memoryless=x.copy()
    memoryless[9]=0
    _,_,m=score(lib,impulse,memoryless)
    _,_,m0=score(lib,quiet,memoryless)
    assert np.array_equal(m[0,3:,1],m0[0,3:,1])
    pad2=pad.copy()
    pad2[0,4:]+=10
    obs2=obs.copy()
    obs2[0,4:]-=10
    rerows=features(lib,obs2,pad2,width,(abs(engine.circ_diff(obs2,pad2))>=width/2).astype(float),15)
    _,_,altered=score(lib,rerows,x)
    assert np.array_equal(altered[0,:3],out[0,:3]) and altered[0,3,1]==out[0,3,1]
    assert abs(altered[0,3,0]-out[0,3,0])>.00001
    # Direct summation of the discrete Bayesian learner's predictive density.
    loc=np.arange(360.)
    transition=np.exp(-.5*(engine.circ_diff(loc[:,None],loc[None,:])/15.)**2)
    transition/=transition.sum(axis=0)
    prior=np.full(360,1/360)
    expected=[]
    for beam in obs[0]:
        likelihood=np.exp(-.5*(engine.circ_diff(beam,loc)/15)**2)
        evidence=np.dot(prior,likelihood)
        expected.append(-np.log(evidence/(15*np.sqrt(2*np.pi)*erf(180/(15*np.sqrt(2))))))
        prior=np.sum(transition*(prior*likelihood/evidence)[None,:],axis=1)
    direct=np.empty_like(obs)
    ideal=np.empty_like(obs)
    lib.history(obs,1,obs.shape[1],15,ideal,direct)
    surprise_error=float(np.max(abs(expected-direct[0])))
    assert surprise_error<1e-9
    # Numerically integrate the forecast density at one trial, 0.02 degree mesh.
    grid=np.linspace(-180,180,18000,endpoint=False)
    mesh=np.tile(rows[:,2:3],(len(grid),1,1))
    mesh[:,0,2]=np.deg2rad(grid)
    mesh[:,0,1]=3283*(np.cos(mesh[:,0,2])-1)-np.log(360*i0e(3283))
    mesh[:,0,7]=np.cos(mesh[:,0,2]-mesh[:,0,3])-1
    norm=np.exp(independent(mesh,x)[0][:,0,0]).sum()*.02
    assert abs(norm-1)<1e-10
    return dict(state_enumeration_abs_error=enumeration_error,max_gradient_error=grad_error,
                surprise_vs_dense_abs_error=surprise_error,normalization=norm,synthetic_tracking_difference=change.tolist(),
                future_beam_and_paddle_perturbation_pass=True)

def main():
    lib=native()
    report=synthetic(lib)
    data=engine.load_data()
    result=json.loads((HERE/"results.json").read_text())
    files=np.load(HERE/"heldout.npz")
    maxerr=0.
    baseline_error=0.
    max_ideal_error=0.
    authors=json.loads(ARCHIVE.read_text())["subjects"]
    for s,person in enumerate(result["subjects"]):
        assert person["subject"]==data.ids[s]==files["subjects"][s]
        for f,fold in enumerate(person["folds"]):
            test=np.array(fold["test_blocks"])
            obs,pad,w=data.obs[s,test],data.paddle[s,test],data.width[s,test]
            loss=1-data.hit[s,test]
            for a,model in fold["models"].items():
                x=np.array(model["x"])
                sd=model["noise_sd"]
                rows=features(lib,obs,pad,w,loss,sd)
                independent_logs=independent(rows,x)[0][:,:,0]
                maxerr=max(maxerr,float(np.max(abs(independent_logs-files[a][s,test]))))
                if a=="authors":
                    baseline_error=max(baseline_error,abs(-independent_logs.mean()-authors[s]["folds"][f]["heldout_log_loss"]))
                    # Compare local learner wrapper's target with unchanged core's public call.
                    cond=np.zeros(obs.shape[1],dtype=np.uint8)
                    ideal=np.array([engine.ideal_locations(b,cond,engine.constant_noise(sd)) for b in obs])
                    error=engine.circ_diff(np.rad2deg(rows[:,:,3])+pad[:,:-1],ideal[:,:-1])
                    max_ideal_error=max(max_ideal_error,float(np.max(abs(error))))
    assert maxerr<2e-7 and baseline_error<1e-9 and max_ideal_error<1e-9
    report.update(heldout_count_per_arm=int(files["full"].size),max_trial_score_difference=maxerr,
                  max_fold_null_error=baseline_error,max_core_target_difference_deg=max_ideal_error)
    (HERE/"checks.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
