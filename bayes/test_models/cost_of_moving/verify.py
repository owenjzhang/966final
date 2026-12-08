"""Independent direct-convolution oracle, temporal-order and curvature checks."""
import numpy as np
from evaluate import COSTS, engine, predict, score
from core import reference


def verify():
    obs=np.array([[354.3,2.4,13.1,43.7,142.1,132.7],[89.8,86.5,123.1,146.3,42.1,305.2]])
    paddle=np.array([[324.34,358.11,6.37,3.87,74.91,12.22],[239.37,58.83,181.49,96.33,169.87,359.996]])
    policies=[0.,COSTS[0],.025,.05,.1,.2,.4]
    grid=np.arange(3600)*.1
    biggest=0.; cases=0
    for sd in (4.,17.,39.,60.):
        a,_,_=predict(obs,paddle,sd,policies)
        for b in range(2):
            belief=reference.predictive_beliefs(obs[b],np.zeros(6,int),np.ones(1),[sd],[15.])
            with np.errstate(all="ignore"):
                reward=(belief.reshape(6,360)@reference._expected_reward_table([sd])).reshape(6,3600,2).max(2)
            for j,p in enumerate(policies):
                distance=np.abs(engine.circ_diff(grid[None,:],paddle[b,:,None]))
                net=reward-p*distance
                predicted=np.rint(10*a[j,b]).astype(int)
                regret=net.max(1)-net[np.arange(6),predicted]
                biggest=max(biggest,float(regret.max()))
                assert regret.max()<1e-9,(sd,p,regret)
                cases+=len(net)
        # Mutating the future of one block cannot change its earlier targets or
        # targets anywhere in the other block. Mutating historical paddle only
        # changes the cost decision on that step, never posterior-learning.
        altered_obs=obs.copy(); altered_obs[0,3:]+=50
        altered_paddle=paddle.copy(); altered_paddle[0,3:]+=17
        altered=predict(altered_obs,altered_paddle,sd,policies)[0]
        np.testing.assert_array_equal(a[:,0,:3],altered[:,0,:3])
        np.testing.assert_array_equal(a[:,1],altered[:,1])
        altered_paddle=paddle.copy(); altered_paddle[0,1]+=40
        changed=predict(obs,altered_paddle,sd,policies)[0]
        np.testing.assert_array_equal(a[:,:,2:],changed[:,:,2:])
    matched=[]
    for sd in (4.,12.,24.,40.):
        x=np.full((1,10),15.); current=np.full_like(x,345.)
        a,ideal,bend=predict(x,current,sd,[.05])
        desired=float(abs(engine.circ_diff(ideal[0,-1],345.)))
        assert abs(desired-30.)<1e-9
        matched.append(dict(noise_sd=sd,desired=desired,curvature=float(bend[0,-1]),
                            intended=float(abs(engine.circ_diff(a[0,0,-1],345.)))))
    assert np.ptp([r["intended"] for r in matched])>1
    # The shared fitter normally initializes at an all-block solution. Verify
    # this experiment physically isolates the training initialization and fit.
    data = engine.load_data(1)
    training_signatures = []
    for perturb in (False,True):
        beams, old = data.obs[0].copy(), data.paddle[0].copy()
        if perturb:
            beams[::5] = (beams[::5]+95.)%360.
            old[::5,1::2] = (old[::5,1::2]-37.)%360.
        ll, held, params = score(beams,old,14.,[.05,-.2])
        training_signatures.append(np.c_[ll[:,0],params[:,0]])
    np.testing.assert_array_equal(*training_signatures)
    return dict(heldout_perturbation_training_fit_exact=True,
                oracle_center_policy_comparisons=cases,maximum_reward_regret=biggest,
                suffix_block_and_paddle_independence=True,matched_displacement_cost_005=matched)
