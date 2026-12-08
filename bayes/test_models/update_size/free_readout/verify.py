"""Replay all 150 immediate fits with the full trajectory, and audit the high-exponent plateau."""
from evaluate import HERE,Profile,c,np,json,paired
import csv

def main():
    r=json.loads((HERE/"person_results.json").read_text());data,archive=c.inputs()
    with np.load(HERE/"person_heldout.npz") as a:
        assert list(a["subjects"])==data.ids
        err=0.;trainerr=0.;nest=0.
        for z in r["folds"]:
            s=data.ids.index(z["subject"]);f=z["fold"];tr,te=c.fold_masks(f);old=archive[s]["folds"][f]
            for mode,sel in (("train",tr),("test",te)):
                x=data.obs[s,sel];p=data.paddle[s,sel]
                g=c.features(x,p,data.width[s,sel])["sign"]
                for arm,A,B,key in (("ab",z["A"],z["B"],"tagged_train_ab"),("shared",z["C"],z["C"],"tagged_train_c"),("unity",1.,1.,"tagged_train_unity")):
                    aim=c.trajectory(x,old["noise_sd"],np.where(g>0,A,np.where(g<0,B,1.)),retained=1.)
                    # Independent paper component-density calculation through scalar SciPy functions.
                    ll=[]
                    for xx,pp,bb in zip(x,p,aim):
                        ll.append(c.engine.block_log_likelihood(xx,pp,np.r_[bb,bb[-1]],[old["params"][k] for k in c.engine.PARAM_NAMES]))
                    ll=np.stack(ll)
                    if mode=="test":err=max(err,float(abs(a[arm][s,te]-ll).max()))
                    else:trainerr=max(trainerr,abs(float(ll[g!=0].sum())-z[key]))
        assert err<1e-7 and trainerr<1e-7
    rows=list(csv.DictReader((HERE/"person_estimates.csv").open()))
    findings=[]
    for s,row in enumerate(rows):
        obj=Profile(None,s)
        for i,name in enumerate(("A","B")):
            v=float(row[name+"_all"])
            if v<=16:continue
            best=obj.evaluate(np.log2(v))[i]
            findings.append({"subject":row["subject"],"parameter":name,"estimate":v,
                             "log_likelihood_above_16":float(best-obj.evaluate(4.)[i]),
                             "log_likelihood_above_256":float(best-obj.evaluate(8.)[i]),
                             "difference_from_upper_bound":float(best-obj.evaluate(12.)[i])})
    d=dict(training_nll_replay=trainerr,heldout_nll_replay=err,high_descriptive_parameters=findings)
    (HERE/"checks.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)
if __name__=="__main__":main()
