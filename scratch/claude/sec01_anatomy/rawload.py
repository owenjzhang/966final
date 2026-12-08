"""Independent loader that reads the raw JSON directly (used for integrity checks)."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import ROOT

D = f'{ROOT}/data/random-walk-env'

def raw():
    """Returns (R, BL, M): trial rows (raw values, betwid unrounded), block rows, main-file rows."""
    subs = pd.read_csv(f'{D}/subjects.csv')
    rows, brows, mrows = [], [], []
    for si, r in subs.iterrows():
        m = json.load(open(f'{ROOT}/{r.data_file}'))
        sdir = os.path.dirname(f'{ROOT}/{r.data_file}')
        mrows.append(dict(sub=si, sub_id=r.sub_id, totalScore=m['totalScore'], totalPounds=m['totalPounds'], version=m['version']))
        for bf in m['blockDataFiles']:
            b = json.load(open(f'{sdir}/{bf}'))
            df = pd.DataFrame({k: b[k] for k in ['trialIdx', 'obs', 'hmean', 'hsd', 'betloc', 'betwid']})
            df['sub'] = si; df['block'] = b['blockIdx']
            rows.append(df)
            brows.append(dict(sub=si, block=b['blockIdx'], score=b['score'], pounds=b['pounds']))
    R = pd.concat(rows, ignore_index=True).rename(columns={'trialIdx': 'trial'})
    return R, pd.DataFrame(brows), pd.DataFrame(mrows)
