"""Reconstruct leave-target-out selections, likelihood normalization and chronological scoring."""
from evaluate import HERE, OUTPUT, RICH, GRID, MASKS, LAYERS, FULL_ARMS, c, np, json, exponents, rich_scorer, settings

def main():
    a=np.load(OUTPUT/"heldout.npz")
    p=np.load(OUTPUT/"profiles.npz")
    data,archive=c.inputs()
    rich=json.loads(RICH.read_text())["subjects"]
    old=np.load(RICH.with_name("heldout.npz"))
    assert list(old["subjects"])==a["subjects"].tolist()==data.ids
    err=[np.max(abs(a["neutral"]-old["authors"])),np.max(abs(a["rich_neutral"]-old["two_gains_two_widths"]))]
    assert max(err)<1e-7
    anti=np.array([[330.,5.,80.,100.,10.],[7.,90.,275.,4.,80.]])
    paddle=np.array([[350.,40.,40.,50.,50.],[0.,179.,179.,359.,359.]])
    widths=np.full_like(anti,60.)
    f=c.features(anti,paddle,widths)
    # Move across zero from 350 to 40, passing beam 5. Its label affects beam 2.
    assert (f["sign"][:,:2]==0).all() and f["sign"][0,2]==1
    b=exponents(f["sign"],f["miss"],[0,1,-1])
    aim=c.trajectory(anti,20,b)
    neutral=c.trajectory(anti,20,np.ones_like(b))
    np.testing.assert_array_equal(aim[:,:2],neutral[:,:2])
    np.testing.assert_allclose(c.trajectory(anti[:1],20,b[:1]),aim[:1])

    # Rebuild the coded density on all 360 possible next reports in one-degree bins.
    loc=np.arange(360.)
    o=np.column_stack([np.full(360,85.),np.zeros(360)])
    pos=np.column_stack([np.full(360,15.),loc])
    pred=np.full((360,1),35.)
    par=archive[0]["folds"][0]["params"]
    comp=rich[0]["folds"][0]["models"]["two_gains_two_widths"]["components"]
    norm=[abs(np.exp(score).sum()-1) for score in (c.paper_score(o,pos,pred,par),rich_scorer(o,pos,par,comp)(pred))]
    assert max(norm)<1e-7
    selected=p["selected"]
    profiles=p["train"]
    assert np.array_equal(GRID,p["grid"])
    profile_error=0
    for s,f in ((0,1),(19,4),(29,0)):
        o,g,cfg=settings(data,archive,rich,s)
        sd,scorers,tr,_=cfg[f]
        for ix in (0, len(GRID)//2, len(GRID)-1):
            beta=exponents(g["sign"],g["miss"],GRID[ix])
            # Compute trajectories on training blocks only and score those blocks.
            targets=np.zeros_like(beta)
            targets[tr]=c.trajectory(o[tr],sd,beta[tr])
            for l,scorer in enumerate(scorers):
                profile_error=max(profile_error,abs(scorer(targets)[tr].sum()-profiles[s,f,ix,l]))
    assert profile_error<1e-8
    if OUTPUT!=HERE:
        original=np.load(HERE/"profiles.npz")
        matched=[np.where((GRID==row).all(axis=1))[0].item() for row in original["grid"]]
        np.testing.assert_allclose(original["train"],profiles[:,:,matched,:],rtol=0,atol=1e-8)
    max_replay=0
    for s in range(30):
        other=np.arange(30)!=s
        o,g,cfg=settings(data,archive,rich,s)
        for f,(sd,scorers,tr,te) in enumerate(cfg):
            assert p["counts"][s,f].tolist()==[np.sum(g["sign"][tr]==k) for k in (1,-1)]
            for l,layer in enumerate(LAYERS):
                # Explicitly drop participant s before the sum.
                score=profiles[other,f,:,l].sum(axis=0)
                for k,(arm,eligible) in enumerate(MASKS.items()):
                    ix=selected[s,f,l,k]
                    assert eligible[ix] and abs(score[ix]-score[eligible].max())<1e-7
                for arm in FULL_ARMS:
                    idx=list(MASKS).index(arm) if arm in MASKS else 0
                    coef=GRID[selected[s,f,l,idx]]
                    beta=exponents(g["sign"],g["miss"],coef)
                    retain=None
                    if arm=="report_blind_storage":
                        retain=exponents(g["sign"],g["miss"],GRID[selected[s,f,l,1]])
                    if arm=="report_symmetric_storage":
                        retain=exponents(g["sign"],g["miss"],[coef[0],coef[1:].mean(),coef[1:].mean()])
                    target=c.trajectory(o,sd,beta,retained=retain)
                    observed=a[arm if l==0 else "rich_"+arm][s,te]
                    max_replay=max(max_replay,np.max(abs(scorers[l](target)[te]-observed)))
    assert max_replay<1e-12
    checks=dict(max_trial_error_neutral_paper=err[0],max_trial_error_neutral_rich=err[1],
                heldout_replay_max_error=max_replay,training_profile_max_replay=profile_error,all_donor_optima="verified",
                density_normalization_max_error=max(norm),wrap_and_block_timing="verified")
    (OUTPUT/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks)

if __name__=="__main__":
    main()
