"""All-15-block continuous estimates and approximate nuisance-profile support for each person."""
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
WORK=HERE/".work"
WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parents[1]))
import common as c
import numpy as np
from scipy.optimize import minimize_scalar, minimize

BOUND=12.
CUT=1.92
ANCHOR=np.array([-12.,-8.,-4.,-2.,0.,2.,4.,8.,12.])
DATA,ARCH=c.inputs()
SOURCE=json.loads((HERE.parents[1]/"free_ab/results.json").read_text())["subjects"]

def write(path,r):
    path.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")

class Person:
    def __init__(self,s):
        self.groups=[]
        self.n=np.zeros(2,int)
        for f,old in enumerate(ARCH[s]["folds"]):
            _,hold=c.fold_masks(f)
            o,p,w=(a[s,hold] for a in (DATA.obs,DATA.paddle,DATA.width))
            sign=c.features(o,p,w)["sign"]
            self.n+=[(sign>0).sum(),(sign<0).sum()]
            self.groups.append((o,sign,old["noise_sd"],c.paper_scorer(o,p,old["params"])))
        self.calls=0
        self.cache={}
    def ll(self,a,b):
        key=(float(a),float(b))
        if key not in self.cache:
            self.calls+=1
            x,y=2.**np.array(key)
            value=0.
            for obs,sign,sd,score in self.groups:
                beta=np.where(sign>0,x,np.where(sign<0,y,1.))
                value+=score(c.trajectory(obs,sd,beta)).sum()
            self.cache[key]=value
        return self.cache[key]

def line(fun,center,quick=False):
    anchors=[-12.,-5.,-1.5,0.,1.5,5.,12.] if quick else ANCHOR
    x=np.unique(np.clip(np.r_[anchors,center,center-.35,center+.35],-BOUND,BOUND))
    y=np.array([fun(v) for v in x])
    sort=np.argsort(-y,kind="stable")
    i=sort[0]
    best=(x[i],y[i])
    polished=0
    for j in sort:
        if y[j]<best[1]-1.: break
        left=max(j-1,0); right=min(j+1,len(x)-1)
        if y[j]<max(y[left],y[right]) or x[right]<=x[left]:continue
        if j>0 and y[j]==y[left]: continue
        if j<len(x)-1 and y[j]==y[right]:continue
        opt=minimize_scalar(lambda z:-fun(z),method="bounded",bounds=(x[left],x[right]),
                            options={"xatol":.035 if quick else .001,"maxiter":23 if quick else 45})
        if -opt.fun>best[1]:best=(opt.x,-opt.fun)
        polished+=1
        if polished >= (1 if quick else 3):break
    return best

def points(s,person):
    ll=person.ll
    old=SOURCE[s]
    assert old["subject"]==DATA.ids[s]
    common,llc=line(lambda v:ll(v,v),0.)
    seeds=[(0.,0.),(common,common)]
    seeds+= [(r["logA"],r["logB"]) for r in old["folds"]]
    seeds+=[(a,b) for a in (-10.,-3.,0.,3.,10.) for b in (-10.,-3.,0.,3.,10.)]
    seeds=sorted(seeds,key=lambda p:ll(*p),reverse=True)
    chosen=[]
    for seed in seeds:
        if all(np.linalg.norm(np.array(seed)-q)>.75 for q in chosen):
            chosen.append(np.array(seed))
        if len(chosen)==3:break
    def simplex(point,step):
        point=np.asarray(point)
        simplex=[point.copy()]
        for j in range(2):
            v=point.copy()
            v[j]+=step if v[j]+step<=BOUND else -step
            simplex.append(v)
        return minimize(lambda v:-ll(*v),point,bounds=[(-BOUND,BOUND)]*2,method="Nelder-Mead",
                        options=dict(initial_simplex=simplex,maxiter=95,xatol=.001,fatol=.0005)).x
    candidates=[*chosen,*[simplex(z,.4) for z in chosen]]
    a,b=max(candidates,key=lambda p:ll(*p))
    a,_=line(lambda v:ll(v,b),a)
    b,_=line(lambda v:ll(a,v),b)
    candidates.extend([(a,b),simplex([a,b],.07)])
    a,b=max(candidates,key=lambda p:ll(*p))
    return dict(subject=DATA.ids[s],s=s,logA=a,logB=b,logC=common,A=2.**a,B=2.**b,C=2.**common,
                ratio=2.**(a-b),n_over=int(person.n[0]),n_under=int(person.n[1]),n_responses=1485,
                full_ll=ll(a,b),shared_ll=llc,unity_ll=ll(0.,0.),point_evaluations=person.calls)

def intervals(person,row,axis):
    ab=np.array([row["logA"],row["logB"]])
    middle=ab[axis]; other=ab[1-axis]
    @lru_cache(None)
    def profile(q):
        def f(p):
            return person.ll(q,p) if axis==0 else person.ll(p,q)
        return line(f,other,quick=True)[1]
    threshold=row["full_ll"]-CUT
    # Outward steps resolve narrow central intervals; remote anchors probe plateaux.
    grid=np.unique(np.clip(np.r_[ANCHOR,middle,middle+np.array([-.5,.5,-1,1,-2,2,-4,4])],-BOUND,BOUND))
    ll=np.array([profile(q) for q in grid])
    center=np.where(grid==middle)[0].item()
    endpoints=[]
    opened=[]
    detached=[]
    for step in (-1,1):
        side=np.arange(center,len(grid) if step>0 else -1,step)
        below=np.flatnonzero(ll[side]<threshold)
        if not len(below):
            endpoints.append(grid[side[-1]]);opened.append(True);detached.append(False)
            continue
        j=below[0]
        assert j>0
        inside=grid[side[j-1]]; outside=grid[side[j]]
        # Bisection leaves a bracket at most 0.04 log2 units wide, or ~2.8% in weight.
        while abs(inside-outside)>.04:
            mid=(inside+outside)/2
            if profile(mid)>=threshold:
                inside=mid
            else:
                outside=mid
        endpoints.append((inside+outside)/2)
        opened.append(False)
        detached.append(bool((ll[side[j+1:]]>=threshold).any()))
    name="A" if axis==0 else "B"
    summary={name+"_support_low":None if opened[0] else 2.**endpoints[0],
             name+"_support_high":None if opened[1] else 2.**endpoints[1],
             name+"_open_low":opened[0],name+"_open_high":opened[1],
             name+"_detached_grid_support":any(detached)}
    check=dict(log2_grid=grid.tolist(),relative_ll=(ll-row["full_ll"]).tolist(),
               endpoint_log2=endpoints,endpoint_relative_ll=[profile(q)-row["full_ll"] for q in endpoints],
               best_profile_above_full=np.max(ll)-row["full_ll"])
    return summary,check

def collect(with_profiles):
    name="profile" if with_profiles else "point"
    records=[json.loads((WORK/f"{name}-{s}.json").read_text()) for s in range(30)]
    fields=["subject","n_responses","n_over","n_under","A","B","C","ratio","over_gt_under","over_gt_1_under_lt_1",
            "loglik_gain_separate_vs_shared","ratio_one_in_1_92_nats_support","full_ll","shared_ll","unity_ll"]
    if with_profiles:
        for k in "AB":
            fields.extend(k+"_"+x for x in ("support_low","support_high","open_low","open_high","detached_grid_support"))
    out="participant_full_estimates.csv" if with_profiles else "point_estimates.csv"
    with (HERE/out).open("w",newline="") as fp:
        wr=csv.DictWriter(fp,fieldnames=fields,extrasaction="ignore");wr.writeheader()
        for r in records:
            gain=r["full_ll"]-r["shared_ll"]
            wr.writerow(dict(r,over_gt_under=r["A"]>r["B"],over_gt_1_under_lt_1=r["A"]>1>r["B"],
                             loglik_gain_separate_vs_shared=gain,ratio_one_in_1_92_nats_support=gain<=CUT))
    A,B=[np.array([r[k] for r in records]) for k in ("A","B")]
    summary=dict(subjects=30,n_locations=44550,over_gt_under=int((A>B).sum()),strict=int(((A>1)&(B<1)).sum()),
                 reverse_straddle=int(((A<1)&(B>1)).sum()),both_gt=int(((A>1)&(B>1)).sum()),
                 both_lt=int(((A<1)&(B<1)).sum()),over_lt_under=int((A<B).sum()),
                 quartiles={k:np.percentile([r[k] for r in records],[25,50,75]).tolist() for k in ("A","B","C","ratio")})
    summary["A_equals_B"]=int((A==B).sum())
    summary["ratio_one_outside_support"]=int(sum(r["full_ll"]-r["shared_ll"]>CUT for r in records))
    if with_profiles:
        write(HERE/"profile_curves.json",{r["subject"]:r["profiles"] for r in records})
        for k in "AB":
            summary[k+"_open_low"]=sum(r[k+"_open_low"] for r in records)
            summary[k+"_open_high"]=sum(r[k+"_open_high"] for r in records)
            summary[k+"_support_includes_one"]=sum((r[k+"_support_low"] or 0)<=1<=(r[k+"_support_high"] or np.inf) for r in records)
    write(HERE/"summary.json",summary)
    print(name,summary,flush=True)

def main():
    for phase in ("point","profile"):
        for s in range(30):
            path=WORK/f"{phase}-{s}.json"
            if path.exists():continue
            p=Person(s)
            if phase=="point":row=points(s,p)
            else:
                row=json.loads((WORK/f"point-{s}.json").read_text())
                row["profiles"]={}
                for axis,key in enumerate("AB"):
                    info,check=intervals(p,row,axis)
                    row.update(info);row["profiles"][key]=check
            write(path,row)
        collect(phase=="profile")

if __name__=="__main__":
    main()
