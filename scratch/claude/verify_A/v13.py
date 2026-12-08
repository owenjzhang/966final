import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
T,B=load()
for s in [30,7]:
    b=B[B.seq==s]; print('seq',s,len(b),b.score.min(),b.score.max(), sorted(b.score.tolist()))
    te=T[T.seq==s].groupby(['sub','block']).err_mean.apply(lambda x: np.median(np.abs(x))); print('  med track err',te.min(),te.max())
    te2=T[(T.seq==s)&(T.trial>0)].groupby(['sub','block']).err_mean.apply(lambda x: np.median(np.abs(x))); print('  excl t0',te2.min(),te2.max())
bw=T.groupby(['sub','block']).large.agg(['min','max']); print('one width blocks',(bw['min']==bw['max']).mean())
ms=B.groupby('sub').score.mean().sort_values(); print('lowest', ms.head(5).round(1).to_dict())
sm=1-T.groupby('sub').large.mean(); print('small share low4', sm[ms.index[:4]].round(3).to_dict())
for p in [13,15]:
    print(p, (T[T['sub']==p].groupby('block').large.mean()*100).round(0).tolist(), B[B['sub']==p].sort_values('block').score.tolist())
# wrong direction
T['nx']=T.upd_c
m=(np.abs(T.pe)>20)&T.upd_c.notna()
# moves: exclude zero update?
for nz in [False,True]:
    mm=m&((np.abs(T.upd_c)>0) if nz else True)
    wd=(np.sign(T.upd_c)==-np.sign(T.pe))&(np.abs(T.upd_c)>0)
    pb=T[mm].assign(w=wd[mm]).groupby(['sub','block']).w.mean()
    print('nonzero only' if nz else 'all', 'P21 b0-2',pb.loc[21].loc[0:2].round(3).tolist())
    psub=T[mm].assign(w=wd[mm]).groupby('sub').w.mean(); print('  median across subs',psub.median(), 'median excl21',psub.drop(21).median())
print('trial0 zero',(np.abs(T[T.trial==0].betloc_raw)<1e-9).sum())
still=T[T.upd_c.notna()].assign(z=np.abs(T.upd_c)<1e-9).groupby('sub').z.mean().sort_values(); print('still',still.tail(5).round(3).to_dict(),'P3',still[3].round(3), still.head(3).round(3).to_dict())
# P17 block2
g=T[(T['sub']==17)&(T.block==2)].reset_index(drop=True)
print('P17b2 seq',g.seq[0],B[(B['sub']==17)&(B.block==2)].score.tolist())
print(g.loc[[49,50],['pe','upd_c','betloc']].round(1).to_dict('records'))
print('pe~-90:',g[(g.pe<-80)&(g.pe>-100)][['trial','pe','upd_c']].round(1).to_dict('records'))
sw=g[g.hsd_switch==1][['trial','hi']].to_dict('records'); print('switches',sw)
for r in sw:
    if r['hi']==1:
        nxt=g[(g.trial>=r['trial'])&(g.large==1)].trial.min(); print(' lo->hi at',r['trial'],'first large',nxt)
print(g.loc[60:66,['trial','hi','large','pe','upd_c']].round(1).to_string())
# width switching freq
wsw=T[T.next_large.notna()].assign(c=T.next_large!=T.large).groupby('sub').c.mean().sort_values(); print('switchers',wsw.tail(3).round(3).to_dict())
ad=T.groupby(['sub','hi']).large.mean().unstack(); ad['d']=ad[1]-ad[0]; print('adapt',ad.d.sort_values().tail(3).round(3).to_dict(),'P13',ad.loc[13].round(3).to_dict(), 'P13 large',T[T['sub']==13].large.mean())
# block14-block0
dd=(B[B.block==14].set_index('sub').score-B[B.block==0].set_index('sub').score); print('b14-b0 median',dd.median(), dd.sort_values().to_dict())
# best/worst block
print(B.sort_values('score').iloc[[0,-1]][['sub','block','seq','score']])
