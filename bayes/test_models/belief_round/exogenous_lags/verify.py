"""Independent score, crossing and transition checks for exogenous probes."""
import evaluate as e
import json
import sys
import numpy as np
from scipy.stats import t as student
import warnings
def main():
    h=json.loads((e.HERE/"human.json").read_text())
    b=np.load(e.HERE/"bayes.npz")
    result={}
    for env in e.ENVS:
        ids,idx,pad,bank=e.read(env)
        assert np.array_equal(ids,b[env+"_subjects"])
        m=bank[1,idx]
        eps=e.wrap(bank[0,idx],m)
        aim=b[env+"_prebeam_aim"]
        differences={}
        for k in range(1,6):
            angle=m[:,:,:-k]
            d=np.sign(eps[:,:,:-k])*(e.sine(pad[:,:,k:]-angle)-e.sine(pad[:,:,:-k]-angle)
                                      -e.sine(aim[:,:,k:]-angle)+e.sine(aim[:,:,:-k]-angle))
            differences[str(k)]={k:v for k,v in e.inference(d,idx).items() if k in ["mean","ci95"]}
        # Complex-number construction with a global rotation; project signed before/after differences.
        U=lambda a:np.exp(1j*np.deg2rad(a+137.))
        true=U(m[:,:,:-2])
        outcome=(U(pad[:,:,2:])-U(pad[:,:,:-2]))*np.conj(true)
        sign=np.sign((U(bank[0,idx][:,:,:-2])*np.conj(true)).imag)
        block=(sign*outcome.imag).mean(axis=2)
        pt=block.mean()
        assert abs(pt-h[env]["curve"]["2"]["adjusted"]["mean"])<1e-13
        from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
        from statsmodels.api import OLS
        model=OLS(block.ravel(),np.ones((block.size,1))).fit()
        v=cov_cluster_2groups(model,np.repeat(np.arange(30),15),idx.ravel())[0][0,0]
        np.testing.assert_allclose(np.sqrt(v),h[env]["curve"]["2"]["adjusted"]["se"],rtol=1e-10)
        result[env]=dict(checked_primary_mean=float(pt),checked_two_way_se=float(np.sqrt(v)),
                         human_minus_ideal=differences)
        assert np.isfinite(aim).all() and (aim[:,:,0]==0).all()
    # Validate a subset of CP targets against explicit normalized Bayes updates and reward sums,
    # using non-BLAS sums to catch a numerical failure in the authors' local math backend.
    sys.path.insert(0,str(e.SOURCE/"analysis"))
    import infer_pred_model,utils
    task=utils.config.load_config_with_name("change-point-env.yaml","task")
    spec=utils.config.load_config_with_name("change-point.yaml","model/main")
    model=infer_pred_model.get_model(utils.config.create_joint_config(task,spec))
    model._compute_cached_computations_if_needed()
    gen=model.inference_model.generative_model
    maxsum=0.;maxa=0.;n=0
    env=e.ENVS[-1];ids,idx,pad,bank=e.read(env)
    for i in (0,1,8,16,66,99):
        s,bl=np.argwhere(idx==i)[0]
        aim=b[env+"_prebeam_aim"][s,bl]
        prior=gen.init_state_dist
        for j,obs in enumerate(bank[0,i,:99]):
            post=prior*gen.obs_dist_p_fun(obs,model.inference_model.hidden_state_values)
            post/=post.sum()
            prior=np.einsum("ij,j->i",gen.state_dynamics_dist_mat,post,optimize=False)
            maxsum=max(maxsum,abs(prior.sum()-1.))
            if j in (0,1,5,20,49,98):
                reward=np.einsum("i,ij->j",prior,model._expct_rewards_given_hidstate_and_bet,optimize=False)
                exact=model.bet_space.values[np.argmax(reward),0]
                gap=abs(e.wrap(exact,aim[j+1]))
                maxa=max(maxa,gap);n+=1
    assert maxsum<1e-10 and maxa<1e-8,(maxsum,maxa)
    result["cp_explicit_matrix_replay"]=dict(probed_aims=n,max_angle_error=float(maxa),max_mass_error=float(maxsum))
    (e.HERE/"checks.json").write_text(json.dumps(result,indent=1)+"\n")
    print(json.dumps(result,indent=1))
if __name__=="__main__": main()
