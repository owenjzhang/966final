"""Fix wider sensory SDs to measure the effect on carryover leverage and absolute fit."""
import fit as m
from motor import trace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json

SDS=(17.,30.)
MODES=("action","current","durable","motor")
def subject(s):
    archive,anc,_=m.archive();data=m.rich.inputs()[0]
    obs,pad=data.obs[s,:,:-1],data.paddle[s,:,:-1]
    saved={k+str(int(sd)):np.empty_like(pad) for k in MODES+("matched_separation",) for sd in SDS}
    records=[]
    for f,rec in enumerate(archive[s]["folds"]):
        test=np.arange(15)%5==f
        x=np.array(rec["theta"]); hidden=anc[s*5+f]["models"]["paddle"]; x[15]=hidden["gain"]
        rows=m.rich.features(s,rec["noise_sd"])[0]
        pack,cues,*_=m.prepare(s,f,rows,x,hidden)
        cc=cues["precise"]
        fits={}
        for sd in SDS:
            targets={}
            offset=trace(cc,sd)
            for b in m.BETAS:
                for mode in (("action",) if not b else ("current","durable","motor")):
                    target=(m.circ(targets[("action",0)]+b*offset,0) if mode=="motor" else
                            m.circ(m.targets(obs,cc,sd,b,mode!="current"),pad))
                    targets[(mode,b)]=target
                    for direct in m.M:
                        # Global target scaling lets both move components compensate for greater smoothing.
                        for scale in (.8,1.,1.2,1.4):
                            tar=m.circ(scale*target+direct*cc,0.)
                            tar[:,0]=rows[:,0,11]
                            ll=m.logs(pack,tar,x,x[15])
                            tr=float(ll[~test].sum())
                            for a in (MODES if mode=="action" else [mode]):
                                k=a+str(int(sd))
                                if k not in fits or tr>fits[k]["train_ll"]+1e-8:
                                    fits[k]=dict(beta=b,m=direct,scale=scale,train_ll=tr)
                                    saved[k][test]=ll[test]
            d=fits["durable"+str(int(sd))]
            b=d["beta"]
            sep=abs(m.circ(targets[("durable",b)],targets[("current",b)]))*d["scale"] if b else np.zeros_like(obs)
            saved["matched_separation"+str(int(sd))][test]=sep[test]
        records.append(fits)
    np.savez_compressed(m.WORK/f"wider-{s}.npz",**saved)
    m.write(m.WORK/f"wider-{s}.json",dict(subject=data.ids[s],folds=records))
if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(subject,range(30)))
    people=[json.loads((m.WORK/f"wider-{s}.json").read_text()) for s in range(30)]
    vals={k:np.stack([np.load(m.WORK/f"wider-{s}.npz")[k] for s in range(30)]) for k in np.load(m.WORK/"wider-0.npz").files}
    np.savez_compressed(m.HERE/"wider_heldout.npz",subjects=[p["subject"] for p in people],**vals)
    out={"subjects":people,"fixed_sd":{}}
    for sd in SDS:
        sk=str(int(sd))
        comb=lambda a:vals[a+sk]
        sep=comb("matched_separation")
        out["fixed_sd"][sk]=dict(means={a:float(-comb(a).mean()) for a in MODES},durable_over_current=m.paired((comb("durable")-comb("current")).mean((1,2))),
            durable_over_motor=m.paired((comb("durable")-comb("motor")).mean((1,2))),
            durable_over_action=m.paired((comb("durable")-comb("action")).mean((1,2))),separation_mean=float(sep.mean()),separation_over_1=int((sep>1).sum()))
    m.write(m.HERE/"wider_results.json",out)
    print({k:(v["means"],v["durable_over_current"]["mean"],v["separation_mean"]) for k,v in out["fixed_sd"].items()})
