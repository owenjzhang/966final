"""Reconstruct primary and rival trial predictions using original response likelihood."""
from evaluate import *

def verify():
    engine.library()
    data=engine.load_data()
    results=json.loads((HERE/"results.json").read_text())
    saved=np.load(HERE/"heldout.npz")
    peak=0.
    for i,participant in enumerate(results["subjects"]):
        obs,loc=data.obs[i],data.paddle[i]
        h=.5*data.width[i]
        e=engine.circ_diff(obs,loc)
        assert np.array_equal(abs(e)<=h,data.hit[i].astype(bool))
        for rec in participant["folds"]:
            blocks=rec['test_blocks']
            a=np.arange(15)%5!=rec['fold']
            assert np.array_equal(np.flatnonzero(~a),blocks)
            anchor=h[a,:-1].mean()
            for arm,p in rec["models"].items():
                errors={"null":e*0,"underreach":e*0,"fixed":excess(e,anchor),"jump":np.sign(e)*30*(abs(e)>h),"repair":excess(e,h),"rounded":np.sign(e)*10*(np.logaddexp(0,(abs(e)-h)/10)-np.logaddexp(0,-h/10))}
                for b in blocks:
                    ideal=engine.ideal_locations(obs[b],np.zeros(100,np.uint8),engine.constant_noise(p['noise_sd']))
                    aim=loc[b]+p['bayes_gain']*engine.circ_diff(ideal,loc[b])+p['repair_gain']*errors[arm][b]
                    expected=engine.block_log_likelihood(obs[b],loc[b],aim,[p[k] for k in engine.PARAM_NAMES])
                    peak=max(peak,float(np.max(abs(expected-saved[arm][i,b]))))
    assert peak<1e-8,peak
    output=dict(heldout_responses=44550,max_abs_original_core_log_density_error=peak,
                matched_recorded_hits=True,models=list(ARMS))
    (HERE/"checks.json").write_text(json.dumps(output,allow_nan=False,indent=2)+"\n")
    print(output)
if __name__=="__main__":verify()
