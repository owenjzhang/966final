"""Check powered circular histories against direct probability calculations."""
from evaluate import HERE, engine, history, directions, np
from core import reference


def main():
    obs=np.array([[354.1,8.3,345.2,20.7,48.6,75.2,91.6,110.3]])
    paddle=np.array([[350.,32.,10.,21.,60.,62.,71.,89.]])
    sd=17.
    grid=np.arange(360.)
    diff=engine.circ_diff(grid[:,None],grid[None,:])
    kernel=np.exp(-.5*(diff/15.)**2)
    kernel/=kernel.sum(0)
    rewards=reference._expected_reward_table((sd,))
    ordinary=history(obs,sd,np.ones_like(obs))
    gates=directions(obs,paddle,ordinary)[0]
    assert gates["confirmation"][0,0]==0
    err=0.
    for name in ("confirmation","immediate","reverse","robust","motor","environment"):
        for a in (.5,1.):
            beta=np.exp2(a*gates[name])
            prior=np.ones(360)/360.
            expected=[]
            for t,o in enumerate(obs[0]):
                loglike=-.5*(engine.circ_diff(o,grid)/sd)**2
                def step(power):
                    p=prior*np.exp(power*loglike)
                    with np.errstate(all="ignore"):
                        return kernel@(p/p.sum())
                q=step(beta[0,t])
                with np.errstate(all="ignore"):
                    winner=int(np.argmax(q@rewards))
                expected.append(reference.base.LOC_GRID[winner//2])
                prior=step(1.) if name=="immediate" else q
            actual=history(obs,sd,beta,name=="immediate")
            err=max(err,float(abs(engine.circ_diff(actual,expected)).max()))
    assert err<1e-8,err
    p=np.ones_like(obs)
    p[0,2]=2.
    ac=history(obs,sd,p,True)
    durable=history(obs,sd,p)
    np.testing.assert_allclose(ac[:,:2],ordinary[:,:2])
    np.testing.assert_allclose(ac[:,3:],ordinary[:,3:])
    np.testing.assert_allclose(ac[:,2],durable[:,2])
    assert abs(engine.circ_diff(durable[:,3],ac[:,3]))>.1
    # The same forecast offset paired with equal and opposite innovations changes sign.
    aim=np.full((1,3),20.)
    o=np.array([[10.,35.,5.]])
    p=np.full((1,3),35.)
    np.testing.assert_allclose(directions(o,p,aim)[0]["confirmation"],[[0.,.75,-.75]])
    print("Direct probability vs compiled maximum degrees",err)
    print("Isolated perturbation next-step residual, degrees",float(engine.circ_diff(durable[:,3],ac[:,3])[0]))

if __name__=="__main__":
    main()
