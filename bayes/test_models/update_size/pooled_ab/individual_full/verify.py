"""Independent original-core replay and checks of participant likelihood support."""
from evaluate import HERE,WORK,DATA,ARCH,c,np,json,write,Person,BOUND,CUT,line
import csv

def verify_profile(p,r,key):
    axis=int(key=="B")
    other=r["logA"] if axis else r["logB"]
    errors=[]; changes=[]
    for boundary in ("low","high"):
        opened=r[key+"_open_"+boundary]
        v=(-BOUND if boundary=="low" else BOUND) if opened else np.log2(r[key+"_support_"+boundary])
        def f(q): return p.ll(q,v) if axis else p.ll(v,q)
        _,val=line(f,other,quick=False)
        delta=r["full_ll"]-val
        if opened:
            assert delta<CUT+.15
        else:
            errors.append(abs(delta-CUT))
        changes.append(delta)
    return errors,changes

def main():
    refs=[json.loads((WORK/f"profile-{s}.json").read_text()) for s in range(30)]
    csvs=list(csv.DictReader((HERE/"participant_full_estimates.csv").open()))
    assert len(csvs)==30 and [r["subject"] for r in csvs]==DATA.ids
    score_error=0.; nesting=0.; endpoint_errors=[]; open_counts={}; best_improve=0.
    examples=[]
    for s,r in enumerate(refs):
        assert r["subject"]==DATA.ids[s]
        fit=np.zeros(3)
        counts=np.zeros(2,int)
        for b in range(15):
            f=b%5;old=ARCH[s]["folds"][f]
            assert b in old["test_blocks"]
            o,p,w=DATA.obs[s,b],DATA.paddle[s,b],DATA.width[s,b]
            d=c.circ(p[1:],p[:-1]); u=c.circ(o[1:],p[:-1]); gap=abs(d)-abs(u)
            eligible=(d*u>0)&(abs(d)>1e-9)&(abs(u)>1e-9)&(abs(d)<180-1e-9)&(abs(u)<180-1e-9)&(abs(gap)>1e-9)
            eligible &= abs(c.circ(o[1:],p[1:]))>=w[1:]/2
            tags=np.zeros(len(p),np.uint8);tags[2:]=np.where(eligible[:-1],np.where(gap[:-1]>0,1,2),0)
            counts+=[(tags[:-1]==1).sum(),(tags[:-1]==2).sum()]
            param=[old["params"][k] for k in c.engine.PARAM_NAMES]
            for j,wts in enumerate(((1,r["A"],r["B"]),(1,r["C"],r["C"]),(1,1,1))):
                point=c.engine.constant_noise(old["noise_sd"],mults=wts)
                aim=c.engine.ideal_locations(o,tags,point)
                fit[j]+=c.engine.block_log_likelihood(o,p,aim,param).sum()
        assert counts.tolist()==[r["n_over"],r["n_under"]]
        score_error=max(score_error,np.max(abs(fit-np.array([r["full_ll"],r["shared_ll"],r["unity_ll"]]))))
        nesting=min(nesting,fit[0]-fit[1],fit[1]-fit[2])
        for key in "AB":
            lo=r[key+"_support_low"];hi=r[key+"_support_high"]
            assert (lo or 0)<=r[key]<=(hi or np.inf)
            best_improve=max(best_improve,r["profiles"][key]["best_profile_above_full"])
        if s in (0,4,5,14,19,29):
            person=Person(s)
            xx={}
            for key in "AB":
                er,vals=verify_profile(person,r,key)
                endpoint_errors.extend(er);xx[key]=vals
            examples.append(dict(subject=r["subject"],fuller_endpoint_profile_drops=xx))
    assert score_error<1e-7 and nesting>=-1e-8
    ck=dict(independent_core_score_max_error=score_error,minimum_nested_gain=nesting,
            total_locations=44550,independent_CSV_rows_replayed=30,
            highest_reported_profile_ll_minus_point_ll=best_improve,
            max_abs_drop_error_on_checked_closed_endpoints=max(endpoint_errors),
            checked_six_people=examples)
    write(HERE/"checks.json",ck)
    print(ck)

if __name__=="__main__":main()
