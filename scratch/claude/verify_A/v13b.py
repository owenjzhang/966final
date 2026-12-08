import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
T,B=load()
rows=[]
for (s,b),g in T.groupby(['sub','block']):
    L=g.large.values; H=g.hi.values
    for t in np.where(g.hsd_switch.values==1)[0]:
        if t==0: continue
        tgt=H[t]  # want large if hi
        prev=L[t-1]
        idx=[j for j in range(t,min(t+21,100)) if L[j]!=prev]
        idx2=[j for j in range(t,min(t+21,100)) if L[j]==tgt]
        rows.append(dict(dir='lh' if tgt==1 else 'hl',prevok=prev==tgt,lag=(idx[0]-t) if idx else np.nan,lag2=(idx2[0]-t) if idx2 else np.nan, room=100-t))
R=pd.DataFrame(rows)
for d,g in R.groupby('dir'):
    g2=g[~g.prevok]
    print(d,len(g),'n mismatch-before',len(g2),'median lag (any change) among changed',g2.lag.median(),'frac no change in 20',g2.lag.isna().mean(),'| room>=20', g2[g2.room>=21].lag.isna().mean(), '| all switches any change median', g.lag.median(), g.lag.isna().mean())
# fastest drift: unwrapped hmean displacement over 6 trials
best=(0,);  run=(0,)
cross=(0,)
for (s,b),g in T.groupby(['sub','block']):
    h=g.hmean.values; u=np.concatenate([[0],np.cumsum(cdiff(h[1:],h[:-1]))])
    d=np.abs(u[6:]-u[:-6]); 
    if d.max()>best[0]: best=(d.max(),s,b)
    miss=(g.hit.values==0).astype(int); c=0;mx=0
    for x in miss: c=c+1 if x else 0; mx=max(mx,c)
    if mx>run[0]: run=(mx,s,b)
    cr=(np.abs(np.diff(h))>180).astype(int)
    if len(cr)>=27:
        w=np.convolve(cr,np.ones(27),'valid').max()
        if w>cross[0]: cross=(w,s,b)
print('drift6',best,'missrun',run,'seam in 28-trial window',cross)
# 6-trial: maybe 6 steps; also 5 steps
# long miss runs count
# outliers
cnt=0;ch=0;ig=0;lrs=[]
for (s,b),g in T.groupby(['sub','block']):
    n=g.noise.values; H=g.hi.values; lr=(g.upd_c/g.pe).values
    for t in range(6,99):
        if abs(n[t])>=30 and np.all(H[t-6:t+1]==0) and np.all(np.abs(n[t-6:t])<30):
            cnt+=1; lrs.append(lr[t])
print('outliers',cnt,np.round(lrs,2))
lrs=np.array(lrs); print('chased lr>0.5',(lrs>0.5).sum(),'ignored lr<0.1',(lrs<0.1).sum())
# off-track placements
off=(np.abs(T.err_mean)>90)
print('off-track all',off.sum(),'excl t0',(off&(T.trial>0)).sum(), T[off&(T.trial>0)].groupby('sub').size().sort_values().tail(5).to_dict())
lap=T[T.trial>0].groupby('sub').apply(lambda g:(np.abs(g.err_mean)>90).mean()).sort_values(); print('most lapses',lap.tail(2).to_dict())
