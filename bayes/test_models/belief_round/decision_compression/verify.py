"""Direct dense probability recursion, seam and mass-preservation checks."""
from evaluate import ARMS,BLOCK,HERE,READOUTS,engine,json,native,np,rule,score,targets
from core import reference

def oracle(o,p,w,lo,hi,a,mode,region):
    grid=np.arange(360.)
    states=1 if lo==hi else 2
    sigma=np.array([lo] if states==1 else [lo,hi])
    switch=np.array([[1.]]) if states==1 else np.array([[15.,1.],[1.,15.]])/16
    drift=np.exp(-.5*(engine.circ_diff(grid[:,None],grid[None,:])/15.)**2)
    drift/=drift.sum(0)
    rewards=reference._expected_reward_table(tuple(sigma))
    moments=np.exp(1j*np.deg2rad(grid))
    def mean(post): return np.angle(np.sum(post,axis=1)@moments,deg=True)%360
    def diffuse(post): return (drift@post)@switch
    def update(prior,x):
        ll=np.exp(-.5*(engine.circ_diff(x,grid)[:,None]/sigma)**2)/sigma
        q=prior*ll
        return q/q.sum()
    def compress(q,i):
        center=mean(q) if region==1 else p[i]
        width=360 if region==3 else 90 if region==2 else w[i]
        mask=(grid-center+width/2)%360<width
        v=q.copy()
        v[mask]=(1-a)*q[mask]+a*q[mask].mean(0)
        return v
    base=np.full((360,states),1/(360*states))
    previous=None
    m,u=[],[]
    with np.errstate(all="ignore"):
        for i,x in enumerate(o):
            clean=update(base,x)
            read=compress(update(previous,x),i) if mode==2 and i else compress(clean,i)
            m.append(mean(read))
            pred=diffuse(read)
            u.append(float(reference.base.LOC_GRID[np.argmax(pred.ravel()@rewards)//2]))
            previous=diffuse(compress(clean,i))
            base=pred if mode==0 else diffuse(clean)
    return m,u

def main():
    o=np.array([[351.4,18.7,341.,355.6,9.4,63.4,40.2]])
    p=np.array([[350.2,21.7,33.2,359.,4.,58.6,7.4]])
    w=np.array([[60.,120.,60.,60.,120.,60.,120.]])
    mass_errors=[]
    rng=np.random.default_rng(7194)
    for w0 in (60,90,120):
        for c in (359.7,0.,.1,44.8):
            for a in (0,.35,1.):
                q=rng.random((4,360));q/=q.sum()
                before=q.copy()
                native().coarsen(q,4,c,w0,a)
                inside=(np.arange(360.)-c+w0/2)%360<w0
                assert inside.sum()==w0
                outside_err=abs(q[:,~inside]-before[:,~inside]).max()
                expected=(1-a)*before[:,inside]+a*before[:,inside].mean(1)[:,None]
                mass_errors.extend([float(outside_err),float(abs(q.sum(1)-before.sum(1)).max()),
                                    float(abs(q[:,inside]-expected).max()),float(abs(q[:,inside].sum(1)-before[:,inside].sum(1)).max())])
    assert max(mass_errors)<1e-14
    errs=[]
    for lo,hi in ((8,8),(10,30)):
        for a in (0.,.35,1.):
            for mode,region in ((0,0),(1,0),(2,0),(0,1),(0,2),(0,3)):
                m,u,_=targets(o,p,w,lo,hi,a,mode,region)
                expected=oracle(o[0],p[0],w[0],lo,hi,a,mode,region)
                errs.append((float(abs(engine.circ_diff(m[0],expected[0])).max()),
                             float(abs(engine.circ_diff(u[0],expected[1])).max())))
                # Each width of the payoff function is symmetric. An exactly uniform circle is
                # excluded from this readout check because target is intrinsically unidentified.
                if region==3 and a==1:
                    errs.pop()
                    continue
                assert max(errs[-1])<1e-7,(lo,hi,a,mode,region,errs[-1])
    out=dict(dense_mean_max_error_deg=max(x[0] for x in errs),dense_utility_max_error_deg=max(x[1] for x in errs),
        dense_cases=len(errs),arc_conditional_regime_or_location_max_error=max(mass_errors))
    if (HERE/"heldout.npz").exists():
        data=engine.load_data()
        rows=json.loads((HERE/"results.json").read_text())["subjects"]
        replay=0.
        count=0
        with np.load(HERE/"heldout.npz") as z:
            np.testing.assert_array_equal(z["subjects"],data.ids)
            # Read the compressed arrays once, so replay remains linear in trial count.
            arrays={k:z[k] for k in z.files if k.endswith(("_aim","_lp"))}
        for i,row in enumerate(rows):
            d=engine.Data([data.ids[i]],*(v[i:i+1] for v in (data.obs,data.paddle,data.width,data.hit)))
            tr=rule.Trials(d)
            for f in row["folds"]:
                test=BLOCK[BLOCK%5==f["fold"]]
                for readout in READOUTS:
                    for arm in ("ordinary",*ARMS,"frozen_immediate","last_only"):
                        key=f["env"]+"_"+readout+"_"+arm
                        aim=np.pad(arrays[key+"_aim"][i],((0,0),(0,1)),mode="edge")
                        lp=score(tr,d,aim,f["params"])[test]
                        err=abs(lp-arrays[key+"_lp"][i,test]).max()
                        replay=max(replay,float(err))
                        count+=lp.size
        assert replay<1e-10
        out.update(replayed_log_density_count=count,replay_max_abs_error=replay)
    print(out)
    (HERE/"verification.json").write_text(json.dumps(out,indent=1)+"\n")
if __name__=="__main__":
    main()
