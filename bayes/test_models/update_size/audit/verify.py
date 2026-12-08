"""Independent signed-angle classification and cluster-precision replay."""
from evaluate import np,json,HERE,ENVS,inputs,arc,geometry,standardize,EPS

def main():
    out=json.loads((HERE/"results.json").read_text())
    for env in ENVS:
        ids,idx,b=inputs(env)
        labels=np.zeros((len(ids),15,97),int)
        # Reimplement the geometry with modular arcs and an interval-membership test,
        # without the atan2 displacement comparison used by the audit.
        wrap=lambda a: (a+180)%360-180
        for s in range(len(ids)):
            for j in range(15):
                p=b["betloc"][s,j];x=b["obs"][s,j];w=b["betwid"][s,j]
                for t in range(1,98):
                    vel=wrap(p[t]-p[t-1]);obs=wrap(x[t]-p[t-1]);error=wrap(x[t]-p[t])
                    if abs(error)<w[t]/2 or min(abs(vel),abs(obs))<EPS or vel*obs<=0 or max(abs(vel),abs(obs))>=180-EPS:
                        continue
                    labels[s,j,t-1]=-np.sign(vel)*np.sign(error)
        ref=out["environments"][env]
        assert np.sum(labels>0)==ref["class_counts"]["over"] and np.sum(labels<0)==ref["class_counts"]["under"]
        people=np.broadcast_to(np.arange(len(ids))[:,None,None],labels.shape)
        sequence=np.broadcast_to(idx[:,:,None],labels.shape)
        nz=labels!=0
        v=np.rad2deg(np.sin(np.deg2rad(wrap(b["betloc"][:,:,3:]-b["betloc"][:,:,2:-1]))))[nz]
        noise=wrap(b["obs"][:,:,2:-1]-b["hmean"][:,:,2:-1])[nz]
        tag=labels[nz]
        categories=2*(tag>0)+(noise>0)
        group=[v[categories==j] for j in range(4)]
        scales=np.array([1,-1,-1,1])/2
        avg=np.array([np.mean(g) for g in group])
        assert abs(scales@avg-ref["unstratified"]["over_minus_under"]["mean"])<1e-12
        scores=np.array([scales[g]*(vv-avg[g])/len(group[g]) for g,vv in zip(categories,v)])
        def cvar(gr):
            keys,inv=np.unique(gr,return_inverse=True)
            return sum(scores[inv==j].sum()**2 for j in range(len(keys)))*len(keys)/(len(keys)-1)
        se=np.sqrt(cvar(people[nz])+cvar(sequence[nz])-cvar(100*people[nz]+sequence[nz]))
        assert abs(se-ref["unstratified"]["over_minus_under"]["se"])<1e-12
    print("Independent modular labels and raw crossed-cluster SEs agree in both environments.")
if __name__=="__main__":
    main()
