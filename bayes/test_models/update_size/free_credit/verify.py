"""Independently reconstruct every held-out likelihood and effective exponent."""
from run import ARMS,HERE,c,credit,inputs,json,np,powers,weights

def main(population=False):
    d,archive,sign,q=inputs()
    prefix="population_" if population else ""
    result=json.loads((HERE/(prefix+"results.json")).read_text())
    worst=0.;power_err=0.;num=0
    normalizer={sid:0. for sid in d.ids}
    angle_grid=np.arange(0.,360.,.125)
    with np.load(HERE/(prefix+"heldout.npz")) as z:
        np.testing.assert_array_equal(z["subjects"],d.ids)
        saved={k:z[k] for name in ARMS for k in (name,name+"_power")}
    for f in range(5):
        for i in range(len(d.ids)):
            row=result["folds"][f] if population else result["participants"][i]["folds"][f]
            test=row["test"]
            o=d.obs[i,test];p=d.paddle[i,test]
            ar=archive[i]["folds"][f];sd=ar["noise_sd"]
            theta=[ar["params"][k] for k in c.engine.PARAM_NAMES]
            for name,rec in row["models"].items():
                s=sign[i,test];qq=q[i,test]
                w=qq if name=="q_weighted" else np.ones_like(qq) if name.startswith("raw") else np.maximum(2*qq-1,0.)
                expected=np.where(s>0,rec["A"]**w,np.where(s<0,rec["B"]**w,1.))
                power_err=max(power_err,float(abs(expected-saved[name+"_power"][i,test]).max()))
                aim=c.trajectory(o,sd,expected,retained=1. if name in ("readout","frozen_readout") else None)
                lp=np.array([c.engine.block_log_likelihood(ob,pb,np.r_[targ,0.],theta) for ob,pb,targ in zip(o,p,aim)])
                worst=max(worst,float(abs(lp-saved[name][i,test]).max()))
                if not population and name=="credit":
                    # One complete circular quadrature for the individual density
                    # in each held-out block, selecting a largest-deviation powered observation.
                    for block in range(len(test)):
                        t=int(np.argmax(abs(np.log(expected[block]))))
                        ob=np.full((len(angle_grid),2),o[block,t])
                        pb=np.column_stack((np.full(len(angle_grid),p[block,t]),angle_grid))
                        am=np.full((len(angle_grid),1),aim[block,t])
                        integral=float(np.exp(c.paper_score(ob,pb,am,theta)).sum()*.125)
                        normalizer[d.ids[i]]=max(normalizer[d.ids[i]],abs(integral-1.))
                num+=lp.size
    # The direct positive matrix and FFT smoother agree; altering the current input beam
    # cannot change its retrospective cue, which ends at the preceding observation.
    o=d.obs[0,:1,:10].copy();p=d.paddle[0,:1,:10];w=d.width[0,:1,:10]
    def smooth(o,direct=False):return credit.probabilities(o,p,c.features(o,p,w),direct=direct)
    q0=smooth(o)
    direct_err=float(abs(q0-smooth(o,True)).max())
    o[:,5:]=(o[:,5:]+61)%360
    assert np.array_equal(q0[:,:6],smooth(o)[:,:6])
    assert worst<2e-8 and power_err<1e-12 and direct_err<1e-10
    out=dict(replayed_scores=num,independent_response_max_abs_error=worst,independent_power_max_error=power_err,
             direct_posterior_probability_error=direct_err)
    if not population:
        assert max(normalizer.values())<1e-10
        out["participant_density_normalization_max_abs_error"]=normalizer
        out["quadrature_integrals"]=450
        out["normalization_max_abs_error"]=max(normalizer.values())
        import csv
        csvpath=HERE/"participants.csv"
        with csvpath.open() as tab:
            participant_table=list(csv.DictReader(tab))
        for row in participant_table:
            row["max_response_normalization_error"]=normalizer[row["participant"]]
        with csvpath.open("w",newline="") as tab:
            writer=csv.DictWriter(tab,fieldnames=participant_table[0].keys())
            writer.writeheader()
            writer.writerows(participant_table)
    (HERE/(prefix+"verification.json")).write_text(json.dumps(out,indent=1)+"\n")
    print(out)
if __name__=="__main__":
    main()
    main(True)
