import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
T,B=load()
t0=T[T.trial==0]
print(t0[(t0.betloc_raw!=0)&(np.abs(t0.betloc_raw)<1e-9)][['sub','block','betloc_raw']])
print(t0.assign(z=t0.betloc_raw==0).groupby('sub').z.mean().sort_values().tail(3))
# dist definitions
for lo,hi in [(1,99),(3,96),(0,99)]:
  for k in [-1,0]:
    o=T.groupby(['sub','block']).obs.shift(-k)
    mk=(T.trial>=lo)&(T.trial<=hi)&o.notna()
    d=T[mk].assign(d=np.abs(cdiff(T.betloc,o))[mk]).groupby('sub').d.median()
    print(lo,hi,k,d.mean(),sem(d.values))
print('large share', T.groupby('sub').large.mean().agg(['min','idxmin','max','idxmax']))
