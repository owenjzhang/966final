import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
T,B=load()
lrs=[]
for (s,b),g in T.groupby(['sub','block']):
    n=g.noise.values; H=g.hi.values; L=g.large.values; lr=(g.upd_c/g.pe).values
    for t in range(6,99):
        if np.all(H[t-6:t+2]==0) and abs(n[t])>=30 and L[t]==0: lrs.append(lr[t])
lrs=np.array(lrs); print(len(lrs),'chased>=0.8',(lrs>=0.8).sum(),'ignored<=0.2',(np.abs(lrs)<=0.2).sum())
e=np.abs(T.err_mean).values; same=(T.groupby(['sub','block']).trial.transform('count')>0)
prev=T.groupby(['sub','block']).err_mean.shift(1).abs(); nxt=T.groupby(['sub','block']).err_mean.shift(-1).abs()
iso=(e>90)&(prev<45)&(nxt<45); print('isolated',iso.sum(), T[iso].groupby('sub').size().sort_values().tail(5).to_dict())
