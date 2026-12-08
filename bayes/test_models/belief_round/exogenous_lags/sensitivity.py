"""Prespecified post-primary observer-scale and closed-loop action benchmarks."""
import evaluate as e
import numpy as np
import json
import sys
from scipy.special import erf,i1e,i0e
from scipy.optimize import brentq
from functools import cache
phase=lambda deg:np.exp(1j*np.deg2rad(deg))
SCALES=(.7,1.,1.4)

def scale_aims(env,scale,bank):
    if env==e.ENVS[0]:
        point=e.engine.point(tuple(x*scale for x in e.engine.MAIN_LEVELS),e.engine.MAIN_LEVELS)
        aims=np.stack([e.engine.ideal_locations(o,np.zeros(len(o),np.uint8),point) for o in bank[0]])
    else:
        sys.path.insert(0,str(e.SOURCE/"analysis"))
        import infer_pred_model,utils
        task=utils.config.load_config_with_name("change-point-env.yaml","task")
        spec=utils.config.load_config_with_name("change-point.yaml","model/main")
        spec["inference"]["state_space"]["hsd"]["values"]=[10*scale,30*scale]
        model=infer_pred_model.get_model(utils.config.create_joint_config(task,spec))
        aims=np.stack([model.compute_ideal_bet_given_obs(o)[:,0] for o in bank[0]])
    return np.c_[np.zeros(len(aims)),aims[:,:-1]]

def trajectory(obs,aim,p,step):
    """Enumerate circular reports. A stay convolves previous mass with the 1-degree kernel."""
    grid=np.arange(0,360,step)
    ang=phase(grid)
    norm=lambda a:a/a.sum(axis=-1,keepdims=True)
    stationary=np.fft.rfft(norm(np.exp(3283*(ang.real-1))))
    k=brentq(lambda a:i1e(a)/i0e(a)-np.exp(-.5*np.deg2rad(p["move_sd_deg"])**2),.001,20000)
    z=np.sqrt(2)*p["sigma_resp"]
    dist=np.zeros((len(obs),len(grid)))
    dist[:,0]=1.
    moments=np.full(obs.shape,1.+0j)
    for j in range(obs.shape[1]-1):
        pm=(1-p["p_stay_lapse"])*erf(np.abs(e.wrap(obs[:,j,None],grid))/z)/erf(180/z)
        moving=(dist*pm).sum(axis=1)
        stay=np.fft.irfft(np.fft.rfft(dist*(1-pm),axis=1)*stationary,n=len(grid),axis=1)
        vm=norm(np.exp(k*((ang[None,:]*np.conj(phase(aim[:,j,None]))).real-1)))
        dist=stay+moving[:,None]*vm
        assert np.isfinite(dist).all() and abs(dist.sum(axis=1)-1.).max()<3e-10
        moments[:,j+1]=np.einsum("bg,g->b",dist,ang)
    return moments

def report(pad,idx,bank,pred):
    delta=phase(pad)-pred
    out={}
    for k in (1,2):
        h=bank[1,idx][:,:,:-k]
        sign=np.sign(e.wrap(bank[0,idx][:,:,:-k],h))
        unit=np.conj(phase(h))
        moment=sign*((pred[:,:,k:]-pred[:,:,:-k])*unit).imag
        diff=sign*((delta[:,:,k:]-delta[:,:,:-k])*unit).imag
        out[str(k)]={"model_moment":float(moment.mean()),"human_minus_model":{k:v for k,v in e.inference(diff,idx).items() if k in ("mean","ci95")}}
    return out

def run():
    full={}
    for env in e.ENVS:
        ids,idx,pad,bank=e.read(env)
        choices=np.load(e.HERE.parent/"replication"/(env+".npz"))
        by_id={sid:i for i,sid in enumerate(choices["ids"])}
        ch=choices["scale_choices"][[by_id[sid] for sid in ids]]
        cblock=ch[:,np.arange(15)%5]
        curves=[]
        base=np.load(e.HERE/"bayes.npz")[env+"_prebeam_aim"]
        res={}
        for i,scale in enumerate(SCALES):
            pred=base if scale==1. else scale_aims(env,scale,bank)[idx]
            curves.append(pred)
            res[f"scale_{scale}"]=report(pad,idx,bank,phase(pred))
        adaptive=np.choose(cblock[:,:,None],curves)
        res["external_train_selected"]=report(pad,idx,bank,phase(adaptive))
        res["external_scale_fold_counts"]=np.bincount(ch.ravel(),minlength=3).tolist()
        if env==e.ENVS[0]:
            for model_folder in ("baseline_paper","constant_noise"):
                arc=json.loads((e.BAYES/f"models/{model_folder}/results.json").read_text())["subjects"]
                assert [r["subject"] for r in arc]==ids.tolist()
                m1=np.empty(pad.shape,complex);m2=np.empty_like(m1);ideals=np.empty_like(pad)
                for s,record in enumerate(arc):
                    for f,fold in enumerate(record["folds"]):
                        test=fold["test_blocks"]
                        assert test==[f,f+5,f+10]
                        obs=bank[0,idx[s,test]]
                        if model_folder=="baseline_paper":
                            aims=np.c_[base[s,test,1:],np.zeros(3)]
                        else:
                            point=e.engine.constant_noise(fold["noise_sd"])
                            aims=np.stack([e.engine.ideal_locations(o,np.zeros(100,np.uint8),point) for o in obs])
                        ideals[s,test]=np.c_[np.zeros(3),aims[:,:-1]]
                        m1[s,test]=trajectory(obs,aims,fold["params"],.5)
                        m2[s,test]=trajectory(obs,aims,fold["params"],.25)
                res[model_folder+"_closed_loop"]=report(pad,idx,bank,m1)
                res[model_folder+"_ideal"]=report(pad,idx,bank,phase(ideals))
                fine=report(pad,idx,bank,m2)
                res[model_folder+"_max_lag_mean_grid_error"]=float(max(abs(fine[str(k)]["model_moment"]-res[model_folder+"_closed_loop"][str(k)]["model_moment"]) for k in (1,2)))
                assert res[model_folder+"_max_lag_mean_grid_error"]<1e-5
        full[env]=res
        print(env,json.dumps(res),flush=True)
    (e.HERE/"sensitivity.json").write_text(json.dumps(full,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    run()
