import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
from scipy import stats
S=pd.read_pickle('S.pkl'); T,B=load()
Phi=stats.norm.cdf
def ep(sd):
    ps=2*Phi(30/sd)-1; pl=2*Phi(60/sd)-1
    es=10*ps-10*(1-ps); el=5*pl-10*(1-pl); return np.maximum(es,el), es>=el, ps, pl
print('steady',ep(20.0),ep(38.42))
res=[]
for s,g in S.groupby('seq'):
    o=g.obs.values; r=g.hsd.values.astype(float)**2
    E=0; R=0; m=None; P=None
    for t in range(100):
        if t==0:
            e_=max(10/6-10*5/6, 5/3-10*2/3); E+=e_
            # realised trial 0: guess at 0 deg? use large paddle, centre arbitrary 0
            pe=cdiff(o[0],0); R+= (5 if abs(pe)<=60 else -10)
            m=o[0]; P=r[0]   # posterior after first obs (flat prior)
            continue
        Pm=P+225; sd=np.sqrt(Pm+r[t]); e_,small,_,_=ep(sd); E+=e_
        pe=cdiff(o[t],m); 
        if small: R+= 10 if abs(pe)<=30 else -10
        else: R+= 5 if abs(pe)<=60 else -10
        K=Pm/(Pm+r[t]); m=(m+K*pe)%360; P=Pm*(1-K)
    pl=np.sum(np.abs(g.d_hmean.values[1:]))
    nsw=g.hsd_switch.values[1:].sum()
    res.append((s,g.hi.mean(),110+E,110+R,pl,nsw))
Rz=pd.DataFrame(res,columns=['seq','fh','exp','real','path','nsw']).set_index('seq')
print(Rz.exp.agg(['min','max']), Rz.loc[Rz.fh.idxmin()].to_dict(), Rz.loc[Rz.fh.idxmax()].to_dict())
print('real range',Rz.real.min(),Rz.real.max(),'r(real,path)',np.corrcoef(Rz.real,Rz.path)[0,1], 'r(real-exp,path)',np.corrcoef(Rz.real-Rz.exp,Rz.path)[0,1])
print('r(exp,nsw)',np.corrcoef(Rz.exp,Rz.nsw)[0,1])
# linear steady
print('steady linear endpoints', 110+100*(7.33*(1-.17)+3.22*.17), 110+100*(7.33*(1-.74)+3.22*.74))
Bm=B.merge(Rz,left_on='seq',right_index=True)
ps=Bm.groupby('sub').exp.mean(); print('per sub exp',ps.min(),ps.max())
print('r raw',np.corrcoef(Bm.score,Bm.exp)[0,1])
d=Bm.assign(sc=Bm.score-Bm.groupby('sub').score.transform('mean'),ex=Bm.exp-Bm.groupby('sub').exp.transform('mean'))
print('r within',np.corrcoef(d.sc,d.ex)[0,1])
ms=B.groupby('seq').score.mean(); print('r(fh, seq mean score)',np.corrcoef(Rz.fh.reindex(ms.index),ms)[0,1])
