"""Check the filter against dense positive drift and an exhaustive reward grid; independently rescore all folds."""
import argparse
from evaluate import ARMS, BAYES, COST, HERE, LAYERS, NOISE, WORK, build, engine, history, json, native, np
from core import reference
from scipy.special import expit, ndtr
from scipy.stats import vonmises

MEANS = np.arange(360.)
DRIFT = np.exp(-.5*(engine.circ_diff(MEANS[:,None], MEANS)/15)**2)
DRIFT /= DRIFT.sum(axis=0)


def payoff(center, width, sd):
    delta = engine.circ_diff(center, MEANS)
    low, high = delta-width/2, delta+width/2
    # Sum the intersections of three periodic copies with the experiment's [-180,180] support.
    prob = np.zeros(360)
    for turns in (-1, 0, 1):
        a, b = np.maximum(low+360*turns, -180), np.minimum(high+360*turns, 180)
        prob += np.where(b>a, ndtr(b/sd)-ndtr(a/sd), 0.)
    return -10+(20 if width==60 else 15)*prob


def direct(obs, paddle, width, sd, cost, transient):
    grid = reference._expected_reward_table((sd,))
    prior = np.ones(360)/360
    out = []
    with np.errstate(all="ignore"):
        for x, center, w in zip(obs, paddle, np.rint(width)):
            post = prior*np.exp(-.5*(engine.circ_diff(x, MEANS)/sd)**2)
            post /= post.sum()
            exact_prediction = DRIFT @ post
            rewards = (exact_prediction @ grid).reshape(3600,2)
            top = rewards[:,int(w==120)].max()
            staying = exact_prediction @ payoff(center,w,sd)
            benefit = max(top-staying,0.)
            share = benefit/(benefit+cost) if cost else 1.
            pred = DRIFT @ (share*post+(1-share)*prior)
            rewards = pred @ grid
            loc = np.argmax(rewards)//2*.1
            if cost and np.ptp(pred)<1e-14:
                loc = center
            out.append((loc,benefit,top,staying))
            prior = exact_prediction if transient else pred
    return np.asarray(out).T


def mechanism():
    build()
    lib = native()
    d = engine.load_data()
    maximum = 0.
    for i in range(len(d.ids)):
        b=i%15
        for sd in NOISE:
            args = [a[i,b] for a in (d.obs,d.paddle,d.width)]
            fast = history(lib,*args,sd,0)[0]
            core = engine.ideal_locations(args[0], d.hit[i,b], engine.constant_noise(sd))
            maximum=max(maximum,float(np.abs(engine.circ_diff(fast,core)).max()))
    assert maximum==0,maximum
    obs=np.array([359.93,1.81,179.73,182.56,28.54,339.23,280.12,95.14,94.97,302.14,225.1])
    paddle=np.array([7.741,359.81,179.941,183.71,192.53,81.551,20.645,2.343,92.927,95.749,230.31])
    width=np.array([60,120,60,120,120,120,60,60,120,60,120.])
    max_loc=max_value=0.
    n=0
    for sd in (2,8,17,60):
        for cost in COST:
            for transient in (False,True):
                f = np.array(history(lib,obs,paddle,width,sd,cost,transient))
                slow = direct(obs,paddle,width,sd,cost,transient)
                max_loc=max(max_loc,float(np.abs(engine.circ_diff(f[0],slow[0])).max()))
                max_value=max(max_value,float(np.abs(f[1:]-slow[1:]).max()))
                n+=len(obs)
                assert np.isfinite(f).all() and np.isfinite(slow).all()
                np.testing.assert_allclose(f[1:],slow[1:],atol=1e-8,rtol=0)
                np.testing.assert_allclose(engine.circ_diff(f[0],slow[0]),0,atol=.10000001)
    a=np.array(history(lib,obs,paddle,width,17,4,False))
    b=np.array(history(lib,obs,paddle,width,17,4,True))
    assert np.allclose(a[:,0],b[:,0]) and abs(engine.circ_diff(a[0,1:],b[0,1:])).max()>1
    obs[6:]+=37
    width[6:]=180-width[6:]
    paddle[6:]+=14.4
    changed=np.array(history(lib,obs,paddle,width,17,4))
    np.testing.assert_array_equal(a[:,:6],changed[:,:6])
    # Zero-benefit first observation leaves a uniform memory even under an acute next surprise.
    centr=np.array([12.3,38.2])
    beam=np.array([12.3,201.7])
    narrow=history(lib,beam,centr,np.full(2,60.),2,4)
    wide=history(lib,beam,centr,np.full(2,120.),2,4)
    assert narrow[1][0]<1e-10 and abs(narrow[0][0]-centr[0])<1e-10
    assert abs(narrow[0][1]-beam[1])<.10000001
    assert narrow[1][1] > wide[1][1]+3
    return dict(null_max_degree_error=maximum, null_trials=len(NOISE)*len(d.ids)*100,
                independent_trials=n, max_reward_or_benefit_error=max_value, max_aim_error_deg=max_loc,
                exact_same_first_aim_across_storage=True, future_perturbation_preserves_prefix=True,
                acute_surprise_benefit_narrow=float(narrow[1][1]), acute_surprise_benefit_wide=float(wide[1][1]),
                zero_benefit_first_update_keeps_paddle_center=True)


def rich_scores(x,p,w,ideal,pars):
    # Rebuild each recorded history from observations and responses strictly earlier than the target.
    move=engine.circ_diff(p[1:],p[:-1])
    e=engine.circ_diff(x[:-1],p[:-1])
    half=w[:-1]/2
    caught=np.abs(e)<half
    recent=.6
    stay_rate=.3
    last_move=False
    shift=engine.circ_diff(ideal[:-1],p[:-1])
    inside=np.clip(shift,-half,half)
    odds=np.empty_like(move)
    intended=np.empty_like(move)
    for t in range(len(move)):
        odds[t]=pars["stay_rate"]*stay_rate
        if caught[t]:
            odds[t]+=pars["floor"]+pars["slope"]*abs(e[t])/half[t]+pars["moved_last_time"]*last_move
        else:
            odds[t]+=pars["after_miss"]
        intended[t]=(pars["share_inside"]+pars["recent_gain"]*(recent-.6))*inside[t]+pars["share_outside"]*(shift[t]-inside[t])
        last_move=bool(abs(move[t])>1e-9)
        stay_rate+=((not last_move)-stay_rate)/10
        if last_move and abs(e[t])>5:
            recent+=(np.clip(move[t]/e[t],-.5,1.5)-recent)/5
    loc=np.sign(intended)*np.hypot(intended,pars["min_move_deg"])
    factor=(1+abs(loc)/15)**pars["distance_power"]
    def logpdf(delta, kappa):
        return vonmises.logpdf(np.deg2rad(delta),kappa)+np.log(np.pi/180)
    logn=logpdf(move-loc,3283/(1+(pars["move_sd_deg"]*factor)**2))
    logw=logpdf(move-loc,3283/(1+(pars["wide_sd_deg"]*factor)**2))
    share=pars["wide_share"]
    moving=np.logaddexp(np.log1p(-share)+logn, np.log(share)+logw)
    pm=np.clip(expit(odds),.0001,.9999)
    return np.logaddexp(np.log(pm)+moving,np.log1p(-pm)+logpdf(move,3283))


def scores():
    res=json.loads((HERE/"results.json").read_text())
    saved=np.load(HERE/"heldout.npz")
    d=engine.load_data()
    assert d.ids==saved["subjects"].tolist()
    maxerr={layer:0. for layer in LAYERS}
    maxfold=0.
    n=0
    lib=native()
    total_subgroup=0
    for s,subject in enumerate(res["subjects"]):
        assert d.ids[s]==subject["subject"]
        x,p,w = [a[s] for a in (d.obs,d.paddle,d.width)]
        subset=np.zeros_like(p[:,:-1],bool)
        subset[:,1:]=(np.abs(engine.circ_diff(x[:,:-2],p[:,:-2]))<w[:,:-2]/2) & (np.abs(engine.circ_diff(p[:,1:-1],p[:,:-2]))<=1e-9)
        np.testing.assert_array_equal(subset,saved["after_caught_stay"][s])
        assert subset.sum()==subject["after_caught_stay_count"]
        total_subgroup+=int(subset.sum())
        cache={}
        for layer in LAYERS:
            for arm in ARMS:
                record=subject[layer][arm]
                arr=saved[layer+"_"+arm][s]
                for f,fold in enumerate(record["folds"]):
                    if arm=="current_only":
                        source=subject[layer]["durable"]["folds"][f]
                        assert all(fold[k]==source[k] for k in ("sd","cost","params"))
                    elif arm=="durable":
                        assert fold["train_selection_score"]>=subject[layer]["control"]["folds"][f]["train_selection_score"]
                    blocks=fold["test_blocks"]
                    assert blocks==[f,f+5,f+10]
                    key=fold["sd"],fold["cost"],arm=="current_only" and fold["cost"]>0
                    if key not in cache:
                        cache[key]=history(lib,x,p,w,*key)[0]
                    ideal=cache[key]
                    for b in blocks:
                        args=(x[b],p[b],ideal[b])
                        if layer=="paper":
                            lp=reference.base.location_log_likelihood(*args,**fold["params"])
                        else:
                            lp=rich_scores(x[b],p[b],w[b],ideal[b],fold["params"])
                        assert np.isfinite(lp).all() and np.isfinite(arr[b]).all()
                        maxerr[layer]=max(maxerr[layer],float(np.abs(lp-arr[b]).max()))
                        n+=len(lp)
                    maxfold=max(maxfold,abs(fold["heldout_nll"]+arr[blocks].mean()))
                    if subset[blocks].any():
                        maxfold=max(maxfold,abs(fold["after_caught_stay_nll"]+arr[blocks][subset[blocks]].mean()))
                    else:
                        assert fold["after_caught_stay_nll"] is None
                assert abs(record["heldout_nll"]+arr.mean())<1e-12
    assert max(maxerr.values())<1e-6, maxerr
    assert maxfold<1e-12
    assert total_subgroup==res["summary"]["after_caught_stay_count"]
    assert n==30*15*99*6
    return dict(independently_rescored=n, max_trialwise_log_density_error=maxerr,
                max_fold_summary_error=maxfold, subgroup_count=total_subgroup)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scores",action="store_true")
    args=parser.parse_args()
    result={"learner":mechanism()}
    if args.scores:
        result["scores"]=scores()
    dest=HERE/"checks.json" if args.scores else WORK/"mechanism.json"
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
