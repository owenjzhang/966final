"""Load full-precision raw betloc/betwid from the JSON block files (the shared CSV may round)."""
import json, glob, os
import numpy as np, pandas as pd
D = '/Users/owenjz/Workspace/Docs/966/final/data/random-walk-env'
def load_raw():
    subs = pd.read_csv(f'{D}/subjects.csv').sub_id.astype(str).tolist()
    rows = []
    for s, sid in enumerate(subs):
        for k in range(1, 16):
            f = glob.glob(f'{D}/sub-{sid}/*_block-{k}.json')[0]
            d = json.load(open(f))
            for t in range(len(d['betloc'])):
                rows.append((sid, s, k - 1, t, d['betloc'][t], d['betwid'][t], d['obs'][t]))
    return pd.DataFrame(rows, columns=['sub_id', 'sub', 'block', 'trial', 'raw', 'wid_raw', 'obs_raw'])
