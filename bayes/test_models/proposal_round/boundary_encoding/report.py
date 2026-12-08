"""Aggregate held-out trials, including width-matched and lagged contrasts."""
from evaluate import HERE, WORK, ARMS, engine, np, json


def describe(v):
    v = np.asarray(v, dtype=float)
    return dict(n=len(v), mean=float(v.mean()) if len(v) else None,
                se=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None)


def gain(x, y):
    v = np.asarray(x) - np.asarray(y)
    return dict(**describe(v), better=int((v>1e-10).sum()), tied=int((abs(v)<=1e-10).sum()),
                worse=int((v < -1e-10).sum()))


def aggregate():
    data = engine.load_data()
    rows = [json.loads((WORK/f"{i:02}.json").read_text()) for i in range(30)]
    assert [r["subject"] for r in rows] == data.ids
    archives = [np.load(WORK/f"{i:02}.npz") for i in range(30)]
    logs = {k:np.stack([p[k] for p in archives]) for k in archives[0].files}
    for p in archives:
        p.close()
    np.savez_compressed(HERE/"heldout.npz", subjects=data.ids, **logs)
    d = engine.circ_diff(data.obs[:,:,:-1],data.paddle[:,:,:-1])
    width = data.width[:,:,:-1]
    edge = abs(d) - width/2
    move = engine.circ_diff(data.paddle[:,:,1:], data.paddle[:,:,:-1])
    moved = abs(move)>1e-9
    def subject_mean(v, mask):
        count = mask.sum(axis=(1,2))
        return np.where(mask,v,0).sum(axis=(1,2))/np.where(count>0,count, np.nan)
    def cell(mask, value):
        means = subject_mean(value, mask)
        return describe(means[np.isfinite(means)])
    def contrasts(mask):
        return {k:cell(mask, logs["encoding"]-logs[k])
                for k in ("archived","transient","smooth","transient_common")}
    near = {}
    equal_cell = []
    for w in (60,120):
        for hit in (True,False):
            m = (np.isclose(width, w)) & (abs(edge)<=5) & ((edge<0)==hit)
            label = f"{w}_{'inside' if hit else 'outside'}"
            near[label] = dict(n_trials=int(m.sum()), gains=contrasts(m),
                               n_moves=int((m & moved).sum()))
            equal_cell.append({k:subject_mean(logs["encoding"]-logs[k],m)
                               for k in ("archived","transient","smooth","transient_common")})
            outshift = {"observed":move}
            for k in ARMS[:2]:
                outshift[k]=engine.circ_diff(logs[k+"_aim"],data.paddle[:,:,:-1])
            near[label]["outward_signed_move_deg"]={k:cell(m & moved,v*np.sign(d)) for k,v in outshift.items()}
    balanced = {}
    for k in equal_cell[0]:
        v = np.array([m[k] for m in equal_cell]).mean(axis=0)
        balanced[k]=describe(v[np.isfinite(v)])
    lag = np.zeros_like(moved)
    lag[:,:,1:] = (abs(edge[:,:,:-1])<=5) & (abs(edge[:,:,1:])>=15)
    previous_move = np.zeros_like(moved)
    previous_move[:,:,1:] = moved[:,:,:-1]
    carryover = {label:dict(n_trials=int(m.sum()),gains=contrasts(m)) for label,m in
                 (("all",lag),("after_move",lag & previous_move),("after_stay",lag & ~previous_move))}
    mean_logp = {k:logs[k].mean(axis=(1,2)) for k in (*ARMS,"transient_common")}
    assert all(np.isfinite(v).all() for v in logs.values())
    assert logs["encoding"].shape==(30,15,99)
    assert abs(mean_logp["archived"].mean()+3.48538373699)<1e-10
    counts = {k:{str(a):sum(f["models"][k]["amplitude"]==a for r in rows for f in r["folds"])
                 for a in (0,3,6,12)} for k in ARMS[1:]}
    summary=dict(n_responses=logs["encoding"].size,n_participants=30,
                 heldout_nll={k:-float(v.mean()) for k,v in mean_logp.items()},
                 gain_encoding_over={k:gain(mean_logp["encoding"],mean_logp[k]) for k in mean_logp if k!="encoding"},
                 selected_amplitude_counts=counts, near_edge=near,
                 equal_weight_near_edge=balanced,carryover=carryover)
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,subjects=rows), indent=1,allow_nan=False)+"\n")
    print(json.dumps({k:summary[k] for k in ("heldout_nll","gain_encoding_over")},indent=1))
