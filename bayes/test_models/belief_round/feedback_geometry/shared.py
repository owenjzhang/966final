"""Exploratory common boundary shift transferred from other participants' training blocks."""
from evaluate import (ARCHIVE, HERE, FOLD, PRIOR_SD, engine, rule, tolerance, features, ordinary,
                      evaluate, selected)
from scipy.optimize import minimize_scalar
import numpy as np
import json


def main():
    data = engine.load_data()
    trials = rule.Trials(data)
    controls = trials.recent_fraction(5)-rule.NEUTRAL_FRACTION
    gates = tolerance.gate(trials)[0]
    fits = json.loads((HERE/"results.json").read_text())["subjects"]
    archive = json.loads((ARCHIVE/"results.json").read_text())["subjects"]
    old = np.load(HERE/"heldout.npz")
    reported = np.empty_like(old["smooth"])
    coefficients = np.empty((len(fits), 5))
    for f in range(5):
        training, testing = FOLD!=f, FOLD==f
        train, test = [], []
        for s,(r,a) in enumerate(zip(fits,archive)):
            fold = a["folds"][f]
            obs,paddle,error,half = data.obs[s],data.paddle[s],trials.error[s],trials.half[s]
            ideal = np.array([engine.ideal_locations(b, np.zeros(len(b),np.uint8), engine.constant_noise(fold["noise_sd"]))
                              for b in obs])
            delta = engine.circ_diff(ideal[:,:-1],paddle[:,:-1])
            z = np.zeros_like(delta)
            z[:,1:] = engine.circ_diff(obs[:,1:-1],ideal[:,:-2])
            inside = np.clip(delta,-half,half)
            cols = np.stack([inside,delta-inside,controls[s]*inside],axis=-1)
            density,mu = ordinary(fold["models"]["scaled_beam"]["theta"],trials.move[s],cols,gates[s],error)
            x = features(error,half,trials.move[s],z)[0]["step"]
            density[:,:,0] -= rule._dot(x[:,:,:-1],np.asarray(r["folds"][f]["fits"]["smooth"]["coefs"]))
            arr = np.concatenate([density,x[:,:,-1:]],axis=-1)
            tr = arr[training].reshape(-1,7)
            train.append(tr[tr[:,-1]!=0])
            test.append(arr[testing].reshape(-1,7))
        for s in range(len(fits)):
            other = np.concatenate([a for j,a in enumerate(train) if j!=s])
            def obj(b):
                return -evaluate(np.array([b]),other[:,-1:],other[:,:-1]).sum() + .5*(b/PRIOR_SD)**2
            res = minimize_scalar(obj,bounds=(-20,20),method="bounded", options=dict(xatol=1e-7))
            assert res.success and abs(res.x)<19.99
            coefficients[s,f] = res.x
            arr = test[s]
            assert np.max(abs(evaluate(np.zeros(1),arr[:,-1:],arr[:,:-1])-old["smooth"][s,testing].ravel()))<1e-10
            reported[s,testing] = evaluate(np.array([res.x]),arr[:,-1:],arr[:,:-1]).reshape(3,99)
    mask = old["near_edge"]
    gain = reported-old["smooth"]
    out = dict(mean_coefficient=coefficients.mean(), minimum=coefficients.min(), maximum=coefficients.max(),
               all=selected(gain,np.ones_like(mask,bool)),near=selected(gain,mask))
    np.savez_compressed(HERE/"shared_heldout.npz",subjects=data.ids,shared=reported,beta=coefficients)
    (HERE/"shared_results.json").write_text(json.dumps(out,indent=1)+"\n")
    print(out)


if __name__ == "__main__":
    main()
