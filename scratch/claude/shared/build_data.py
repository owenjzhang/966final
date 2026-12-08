"""Build the tidy trial-level table for the random-walk experiment (Exp 2).
Output: shared/rw_trials.csv (+ .parquet if available), shared/rw_blocks.csv, shared/rw_events.json
"""
import json, os, numpy as np, pandas as pd
ROOT = '/Users/owenjz/Workspace/Docs/966/final'
D = f'{ROOT}/data/random-walk-env'
OUT = f'{ROOT}/scratch/claude/shared'

def cdiff(a, b):
    """signed circular difference a-b in (-180, 180]"""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0

subs = pd.read_csv(f'{D}/subjects.csv')
rows, brow, events = [], [], {}
for si, r in subs.iterrows():
    sid = r.sub_id
    main = json.load(open(f'{ROOT}/{r.data_file}'))
    sdir = os.path.dirname(f'{ROOT}/{r.data_file}')
    ev = json.load(open(f'{sdir}/{main["expEventDataFile"]}'))
    events[sid] = ev['events']
    for bf in main['blockDataFiles']:
        b = json.load(open(f'{sdir}/{bf}'))
        n = b['nTrials']
        df = pd.DataFrame({k: b[k] for k in ['trialIdx', 'obs', 'hmean', 'hsd', 'betloc', 'betwid']})
        df.insert(0, 'block', b['blockIdx'])       # 0-based
        df.insert(0, 'sub', si)                    # 0..29 in subjects.csv order
        df.insert(0, 'sub_id', sid)
        df = df.rename(columns={'trialIdx': 'trial', 'betloc': 'betloc_raw'})
        df['betwid'] = df.betwid.round().astype(int)
        rows.append(df)
        brow.append(dict(sub_id=sid, sub=si, block=b['blockIdx'], score=b['score'], pounds=b['pounds'],
                         totalScore=main['totalScore'], totalPounds=main['totalPounds']))
T = pd.concat(rows, ignore_index=True)
T['betloc'] = T.betloc_raw % 360.0                      # paddle centre on the circle
T.loc[T.betloc >= 360.0, 'betloc'] = 0.0                 # -1e-14 % 360 == 360.0 in floating point
T['large'] = (T.betwid == 120).astype(int)
T['hi'] = (T.hsd == 30).astype(int)
T['pe'] = cdiff(T.obs, T.betloc)                        # prediction error: obs - paddle centre
T['err_mean'] = cdiff(T.betloc, T.hmean)                # paddle centre - generative mean (tracking error)
T['noise'] = cdiff(T.obs, T.hmean)                      # obs - generative mean
T['hit'] = (T.pe.abs() <= T.betwid / 2).astype(int)
T['points'] = np.where(T.hit == 1, np.where(T.large == 1, 5, 10), -10)
g = T.groupby(['sub', 'block'], sort=False)
# update made AFTER seeing obs[t]: betloc[t+1] - betloc[t]
T['upd'] = g.betloc_raw.shift(-1) - T.betloc_raw        # signed, unwrapped (raw rotation incl. full turns)
T['upd_c'] = cdiff(g.betloc.shift(-1), T.betloc)        # signed, circular shortest-path
T['next_large'] = g.large.shift(-1)
T['prev_large'] = g.large.shift(1)
T['prev_hit'] = g.hit.shift(1)
T['prev_pe'] = g.pe.shift(1)
T['d_hmean'] = cdiff(T.hmean, g.hmean.shift(1))         # random-walk step into trial t
T['hsd_switch'] = (T.hsd != g.hsd.shift(1)).astype(int) * (T.trial > 0)
T['gtrial'] = T.block * 100 + T.trial
# sequence identity: only 100 distinct (obs,hmean,hsd) sequences exist; they are reused across participants
key = T.groupby(['sub', 'block'], sort=False).obs.apply(lambda x: tuple(np.round(x, 6)))
ids = {h: i for i, h in enumerate(pd.unique(key))}
seqmap = key.map(ids).rename('seq').reset_index()
T = T.merge(seqmap, on=['sub', 'block'], how='left')
# input device: keyboard users' paddle positions sit on a 1.5-degree grid
ongrid = np.isclose((T.betloc_raw / 1.5) % 1, 0) | np.isclose((T.betloc_raw / 1.5) % 1, 1)
T['on_grid'] = ongrid.astype(int)
T.to_csv(f'{OUT}/rw_trials.csv', index=False)
B = pd.DataFrame(brow).merge(seqmap, on=['sub','block']); B.to_csv(f'{OUT}/rw_blocks.csv', index=False)
json.dump(events, open(f'{OUT}/rw_events.json', 'w'))
print(T.shape); print(T.head(12).to_string()); print(T.describe().T.to_string())
