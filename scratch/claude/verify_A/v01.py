import sys, json, glob, os
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
T, B = load()
print(T.shape, B.shape, T.isna().sum()[T.isna().sum()>0].to_dict())
# raw
D='/Users/owenjz/Workspace/Docs/966/final/data/random-walk-env/'
subs=pd.read_csv(D+'subjects.csv'); print(subs.columns.tolist())
bl=[];sizes=0;nfiles=[]
for i,r in subs.iterrows():
    folder=D+'sub-'+r['sub_id'] if not str(r['sub_id']).startswith('sub-') else D+r['sub_id']
    fs=os.listdir(folder); nfiles.append(len(fs)); sizes+=sum(os.path.getsize(os.path.join(folder,f)) for f in fs)
print('nfiles',set(nfiles),'size MB',sizes/1e6)
# betloc_raw
b=T.betloc_raw.values
print('betloc range',b.min(),b.max(),'neg frac',(b<0).mean())
negp=T.groupby('sub').betloc_raw.apply(lambda x:(x<0).mean()); print('neg per sub',negp.min(),negp.max())
# raw diff vs circ
T['rawd']=T.groupby(['sub','block']).betloc_raw.shift(-1)-T.betloc_raw
m=T.rawd.notna()
bad=(np.abs(T.rawd-T.upd_c)>1e-6)&m
print('steps',m.sum(),'bad',bad.sum(), bad.sum()/m.sum())
kb=T.groupby('sub').on_grid.mean()>0.5
T['kbd']=T['sub'].map(kb)
print('bad kbd/mouse',bad[T.kbd].sum(),bad[~T.kbd].sum())
print('bad diff values', np.unique(np.round((T.rawd-T.upd_c)[bad])))
bk=bad&T.kbd
print('kbd median raw step |.|',np.median(np.abs(T.rawd[bk])), np.median(np.abs(T.rawd[bk]))/1.5,'circ',np.median(np.abs(T.upd_c[bk])))
# trial 0
t0=T[T.trial==0]
print('t0 exact zero',(t0.betloc_raw==0).sum(),'|.|<1e-9',(np.abs(t0.betloc_raw)<1e-9).sum())
w=cdiff(t0.betloc,0); print('within30',(np.abs(w)<=30).mean())
z=t0.assign(z=np.abs(t0.betloc_raw)<1e-9).groupby('sub').z.mean(); print('zero per sub',z.min(),z.max(),z.sort_values().tail(3).to_dict())
# width match prev block final
last=T[T.trial==99][['sub','block','large','betloc']].copy(); last['block']+=1
mm=t0.merge(last,on=['sub','block'],suffixes=('','_prev'))
print('n',len(mm),'width match',(mm.large==mm.large_prev).mean(),'median dist prev last paddle',np.median(np.abs(cdiff(mm.betloc,mm.betloc_prev))))
# counts
print('hsd',(T.hsd==10).sum(),(T.hsd==30).sum(),(T.hsd==30).mean(),'small/large',(T.large==0).sum(),(T.large==1).sum())
print('obs range',T.obs.min(),T.obs.max(),'hmean',T.hmean.min(),T.hmean.max())
print('score range',B.score.min(),B.score.max())
# scoring
pe=cdiff(T.obs,T.betloc); hit=np.abs(pe)<=T.betwid/2
pts=np.where(hit,np.where(T.large==1,5,10),-10)
T['pts2']=pts
sc=T.groupby(['sub','block']).pts2.sum()+110
bb=B.set_index(['sub','block']).score
print('score match', (sc.reindex(bb.index)==bb).all())
edge=np.abs(pe)-T.betwid/2; print('min |edge|',np.abs(edge).min())
# lag residuals
for k in [-1,0,1]:
    h=T.groupby(['sub','block']).hmean.shift(-k)
    r=cdiff(T.obs,h)
    for s in [10,30]:
        mk=(T.hsd==s)&h.notna()
        print('lag',k,s,np.sqrt(np.mean(r[mk]**2)))
z=T.noise/T.hsd; print('z within1,2',(np.abs(z)<1).mean(),(np.abs(z)<2).mean())
sw=T.hsd_switch==1; print('switch trials',sw.sum(), 'rms new', [np.sqrt(np.mean(T.noise[sw&(T.hsd==s)]**2)) for s in [10,30]])
# paddle distances
prevobs=T.groupby(['sub','block']).obs.shift(1)
mk=(T.trial>=3)&(T.trial<=96)
dp=T[mk].assign(dprev=np.abs(cdiff(T.betloc,prevobs))[mk],dcur=np.abs(cdiff(T.betloc,T.obs))[mk]).groupby('sub')[['dprev','dcur']].median()
print('dprev',dp.dprev.mean(),sem(dp.dprev.values),'dcur',dp.dcur.mean(),sem(dp.dcur.values))
cc=T[T.upd_c.notna()].groupby('sub').apply(lambda g: np.corrcoef(g.upd_c,g.pe)[0,1]); print('corr upd pe',cc.mean(),cc.min())
# sequences
print('nseq',T.seq.nunique())
ps=B.groupby('seq')['sub'].nunique(); print('seen by',ps.min(),ps.max(),ps.mean(),ps.std(ddof=1))
print('dup within sub', (B.groupby('sub').seq.nunique()!=15).sum())
S=pd.crosstab(B['sub'],B.seq).values; sh=S@S.T; iu=np.triu_indices(30,1); print('pairs share mean',sh[iu].mean(),sh[iu].min(),sh[iu].max(),'zero',(sh[iu]==0).sum())
# same position
pos=B.pivot(index='sub',columns='seq',values='block')
same=tot=0
for s in pos.columns:
    v=pos[s].dropna().values
    for i in range(len(v)):
        for j in range(i+1,len(v)): tot+=1; same+=v[i]==v[j]
print('same pos',same/tot,tot)
fh=T.groupby('seq').hi.mean(); print('frac hi per seq',fh.min(),fh.max())
ph=T.groupby('sub').hi.mean(); print('per sub hi',ph.min(),ph.max(),ph.std(ddof=1))
print('seq seen>=3',(ps>=3).sum(), B[B.seq.isin(ps[ps>=3].index)].shape[0]*100)
# rewards
bs=B.groupby('sub').score.mean(); print('score',bs.mean(),sem(bs.values),bs.min(),bs.max())
hr=T.groupby('sub').hit.mean(); print('hit',hr.mean()*100,sem(hr.values)*100)
lg=T.groupby('sub').large.mean(); print('large',lg.mean()*100,sem(lg.values)*100)
print('blocks<110',(B.score<110).sum(),'best/1110',B.score.max()/1110)
print('within SD',B.groupby('sub').score.std(ddof=1).mean(), np.sqrt(B.groupby('sub').score.var(ddof=1).mean()),'between',bs.std(ddof=1))
sh_=T.assign(sm=(T.hit==1)&(T.large==0),lh=(T.hit==1)&(T.large==1),ms=T.hit==0)
print('pooled',sh_.sm.mean(),sh_.lh.mean(),sh_.ms.mean())
lhs=sh_.groupby('sub').lh.mean(); print('lh share',lhs.min(),lhs.idxmin(),lhs.max(),lhs.idxmax()); msr=sh_.groupby('sub').ms.mean(); print('miss',msr.min(),msr.max())
tp=B.groupby('sub').totalPounds.first(); print('bonus',tp.min(),tp.max(),tp.mean())
# running score <=0
T['run']=110+T.groupby(['sub','block']).pts2.cumsum()
print('blocks running<=0',(T.groupby(['sub','block']).run.min()<=0).sum())
print(B.loc[B.score.idxmin(),['sub','block','score']].to_dict())
print('trial0 hit',T[T.trial==0].hit.mean(),'trial>=10',T[T.trial>=10].hit.mean())
