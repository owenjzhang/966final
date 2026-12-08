"""Post-fit timing check: remove only the preceding response's loss indicator."""
from evaluate import *

def measure():
    d=engine.load_data()
    result=json.loads((HERE/"results.json").read_text())
    lib=native()
    scores=np.zeros((len(d.ids),15,99))
    masks=np.zeros_like(scores,dtype=bool)
    for i,person in enumerate(result["subjects"]):
        for fold in person["folds"]:
            test=fold["test_blocks"]
            model=fold["models"]["full"]
            x=np.array(model["x"])
            rows=features(lib,d.obs[i,test],d.paddle[i,test],d.width[i,test],1-d.hit[i,test],model["noise_sd"])
            _,_,out=score(lib,rows,x)
            w=out[:,:,1]
            w_cf=np.clip(w-diagnostics(rows,out,x),1e-14,1-1e-14)
            def mixture_log_ratio(weight):
                return np.logaddexp(np.log1p(-weight),np.log(weight)+out[:,:,4])
            scores[i,test]=mixture_log_ratio(w)-mixture_log_ratio(w_cf)
            masks[i,test,1:]=(rows[:,1:,6]==0)&(rows[:,:-1,6]==1)
    vals=(scores*masks).sum(axis=(1,2))/masks.sum(axis=(1,2))
    record=dict(catch_after_loss_count=int(masks.sum()),full_over_last_loss_erased=compare(vals),
                subject_ids=d.ids,subject_gains=vals.tolist())
    (HERE/"carryover.json").write_text(json.dumps(record,indent=1,allow_nan=False)+"\n")
    print(record["full_over_last_loss_erased"])
if __name__=="__main__":measure()
