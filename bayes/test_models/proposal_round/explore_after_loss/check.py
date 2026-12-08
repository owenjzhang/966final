"""Independent Bessel inversion, archived scores, event timing, and synthetic recovery."""
from fit import *
from scipy.special import i0e,i1e,logsumexp
from scipy.stats import vonmises

def kappa(sd):
    s=np.deg2rad(sd)
    target=np.exp(-.5*s*s)
    lo=np.zeros_like(s)
    hi=np.maximum(1,2/s**2)
    for _ in range(58):
        k=(lo+hi)/2
        below=i1e(k)/i0e(k)<target
        lo=np.where(below,k,lo)
        hi=np.where(below,hi,k)
    return (lo+hi)/2

def density(obs,pad,ideal,p,high):
    before,after=pad[:,:-1],pad[:,1:]
    amp=engine.circ_diff(ideal,before)
    sd=np.hypot(p["s0_deg"],p["k"]*amp)
    gate=(1-p["p_stay_lapse"])*erf(abs(engine.circ_diff(obs[:,:-1],before))/(np.sqrt(2)*p["sigma_resp"]))/erf(180/(np.sqrt(2)*p["sigma_resp"]))
    stay=vonmises.logpdf(np.deg2rad(after-before),3283)
    q=np.where(high,p.get("high_wide_share",p["wide_share"]),p["wide_share"])
    err=np.deg2rad(after-ideal)
    with np.errstate(divide="ignore"):
        terms=[np.log1p(-gate)+stay,np.log(gate)+np.log1p(-q)+vonmises.logpdf(err,kappa(sd)),
               np.log(gate)+np.log(q)+vonmises.logpdf(err,kappa(sd*p["wide_sd_ratio"]))]
    return logsumexp(terms,axis=0)+np.log(np.pi/180)

def synth(fn):
    rng=np.random.default_rng(966)
    n=18000
    high=rng.random(n)<.3
    q=np.where(high,.55,.1)
    broad=rng.random(n)<q
    width=np.where(broad,32.,8.)
    errors=np.rad2deg(rng.vonmises(0.,kappa(width)))
    move=rng.random(n)>.05
    act=np.where(move,errors+25,np.rad2deg(rng.vonmises(0.,3283,n)))
    rows=np.column_stack([np.full(n,50),vonmises.logpdf(np.deg2rad(act),3283)+np.log(np.pi/180),
                          np.cos(np.deg2rad(act-25))-1,np.full(n,625)])
    seed=np.array([np.log(8),.05,np.log(8),0,.25,np.log(4),0])
    x=fit(fn,rows[:9000],high[:9000],seed)
    valid=rows[9000:]
    score=evaluate(fn,valid,high[9000:],x)
    wrong=evaluate(fn,valid,np.roll(high[9000:],1),x)
    assert shares(x)[1]-shares(x)[0]>.30 and np.mean(score-wrong)>.02
    return dict(truth=[.1,.55],estimated=list(shares(x)),gain_over_shifted_flags=(score-wrong).mean())

def diagnostic(z):
    residual=z["oriented_residual"]/z["main_width"]
    event=z["miss_event"].astype(bool)
    out={}
    for period,mask,loc in (("post",slice(None),slice(None)),("pre",slice(1,None),slice(None,-1)),
                            ("one_response_later",slice(None,-1),slice(1,None))):
        r=residual[:,:,loc]
        moved=z["moved"][:,:,loc].astype(bool)
        for subgroup,e in (("all",np.ones_like(moved)),("edge5",abs(z["edge"][:,:,mask])<=5)):
            rows={}
            values=[]
            for what,flag in (("catch",False),("miss",True)):
                keep=(event[:,:,mask]==flag)&e&moved
                counts=keep.sum(axis=(1,2))
                measures=(r,abs(r),r>1,r< -1)
                sub=np.array([(v*keep).sum(axis=(1,2))/np.maximum(1,counts) for v in measures])
                rows[what]=dict(trials=int(keep.sum()),participants=int((counts>0).sum()),means=sub[:,counts>0].mean(axis=1).tolist())
                values.append((sub,counts))
            ok=(values[1][1]>0)&(values[0][1]>0)
            rows["miss_minus_catch"]=[prec.paired(v[ok]) for v in values[1][0]-values[0][0]]
            out[period+"_"+subgroup]=rows
    return out

def main_checks():
    prec.build()
    data=engine.load_data()
    res=json.loads((HERE/"results.json").read_text())
    z=np.load(HERE/"heldout.npz")
    assert list(z["subjects"])==data.ids
    worst=0.
    for i,sub in enumerate(res["subjects"]):
        for f,r in enumerate(sub["folds"]):
            test=FOLDS==f
            obs=data.obs[i,test]
            pad=data.paddle[i,test]
            for a in ARMS:
                sd=r[a]["noise_sd"] if a=="null" else r["noise_sd"]
                cond=np.zeros(100,np.uint8)
                ideal=np.stack([engine.ideal_locations(b,cond,engine.constant_noise(sd))[:-1] for b in obs])
                p=r[a]["params"]
                flag=z["high_surprise" if a=="surprise" else "miss_event"][i,test].astype(bool)
                chk=density(obs,pad,ideal,p,flag)
                worst=max(worst,abs(chk-z[a][i,test]).max())
    assert worst<1e-8
    obs=data.obs[0,:3].copy()
    obs[:,43:]+=80
    old=beam_surprise(data.obs[0,:3],19)
    alt=beam_surprise(obs,19)
    assert np.array_equal(old[:,:43],alt[:,:43])
    out=dict(independent_max_trial_nats=float(worst),equal_prefix_beams=43,synthetic=synth(prec.scorer()),diagnostics=diagnostic(z))
    (HERE/"checks.json").write_text(json.dumps(out,allow_nan=False,indent=1)+"\n")
    print(worst,out["synthetic"])

if __name__=="__main__":
    main_checks()
