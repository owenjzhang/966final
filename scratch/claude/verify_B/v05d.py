import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
T,B=load()
p=T.groupby('sub').large.mean(); print('large<.05',(p<.05).sum(),'<.1',(p<.1).sum(),'>.9',(p>.9).sum(),sorted(p.round(3)))
ape=np.abs(T.pe)
def score(large):
  w=np.where(large,60,30); h=ape<=w; return np.where(h,np.where(large,5,10),-10)
def blockscore(pts): return pd.Series(pts,index=T.index).groupby([T['sub'],T.block]).sum().groupby('sub').mean()+110
act=blockscore(T.points.values)
rules={'small':np.zeros(len(T),bool),'large':np.ones(len(T),bool),'regime':T.hi.values==1}
rng=np.random.default_rng(0)
sh=T.groupby(['sub','block']).large.transform(lambda x: rng.permutation(x.values)).values==1
rules['shuffle']=sh
best=np.where(ape<=30,10,np.where(ape<=60,5,-10)); 
for k,v in list(rules.items())+[('best',None)]:
  s=blockscore(best) if k=='best' else blockscore(score(v))
  d=s-act
  print(k,'%.1f±%.1f d=%.1f±%.1f gain %d p=%.3f'%(s.mean(),sem(s),d.mean(),sem(d),(d>0).sum(),stats.wilcoxon(d).pvalue))
# misses distance
m=T[T.hit==0]; dist=ape[m.index]-m.betwid/2; print('nmiss',len(m),'within5/10/20',(dist<=5).mean(),(dist<=10).mean(),(dist<=20).mean())
ms=T[(T.hit==0)&(T.large==0)]; print('large catches small misses',(np.abs(ms.pe)<=60).mean())
lo=T[T.hi==0]; print('centred on mean: low misses would be hits',(np.abs(lo[lo.hit==0].noise)<=lo[lo.hit==0].betwid/2).mean())
x=lo[(np.abs(lo.noise)<5)&(lo.large==0)]; print('small miss when beam within5 of mean', 1-x.hit.mean())
st=np.abs(lo.d_hmean); print('hit after step<5',lo[st<5].hit.mean(),'30-45',lo[(st>=30)&(st<45)].hit.mean())
# streaks
for c in [0,1]:
  x=T[T.prev_hit==c].groupby('sub').hit.mean(); print('P(hit|prev=%d) %.3f±%.3f'%(c,x.mean(),sem(x)))
a=T[T.prev_hit==0].groupby('sub').hit.mean(); b=T[T.prev_hit==1].groupby('sub').hit.mean(); print(stats.ttest_rel(a,b).pvalue)
x=lo[lo.large==0]; print('lo small',x[x.prev_hit==0].hit.mean(),x[x.prev_hit==1].hit.mean())
# lag1 autocorr |trk|
ac=[]; 
for (s,bk),g in T.groupby(['sub','block']):
  v=np.abs(g.err_mean.values); ac.append(np.corrcoef(v[:-1],v[1:])[0,1])
print('lag1 ac |trk| mean over blocks',np.mean(ac))
v=np.abs(T.err_mean.values); same=(T.block.values[1:]==T.block.values[:-1]); print('pooled',np.corrcoef(v[:-1][same],v[1:][same])[0,1])
v2=np.abs(T[T.trial>=1].err_mean.values); g=T[T.trial>=1]; same=(g.block.values[1:]==g.block.values[:-1])&(g.trial.values[1:]==g.trial.values[:-1]+1); print('pooled excl t0',np.corrcoef(v2[:-1][same],v2[1:][same])[0,1])
# runs
def runs(h):
  r=[];c=0;rh=[];ch=0
  for x in h:
    if x==0: c+=1; 
    elif c: r.append(c); c=0
  if c: r.append(c)
  return r
R=[];H=[]
for (s,bk),g in T.groupby(['sub','block']):
  R+=runs(g.hit.values); H+=runs(1-g.hit.values)
R=np.array(R); print('miss runs>=3',(R>=3).mean(),'max miss',R.max(),'max hit',max(H))
# end of block
lo['sb']=lo.trial
a=lo[(lo.trial>=20)&(lo.trial<90)].groupby('sub').large.mean(); b=lo[lo.trial>=90].groupby('sub').large.mean(); print('late large lo',a.mean(),b.mean(),stats.ttest_rel(a,b).pvalue,stats.wilcoxon(a,b).pvalue)
print('share hi 90-99',T[T.trial>=90].hi.mean(),'20-89',T[(T.trial>=20)&(T.trial<90)].hi.mean(),'45-49',T[(T.trial>=45)&(T.trial<50)].hi.mean())
e=T[T.trial<3]; print('t0-2 large in low',e[e.hi==0].large.mean(), 't4', T[(T.trial==4)&(T.hi==0)].large.mean())
# first trial within 30
f=T[np.abs(T.err_mean)<=30].groupby(['sub','block']).trial.min(); print('first within30 median',f.median(),'p99',np.percentile(f,99))
# transient cost: pts trials 0-? vs steady by regime
st=T[T.trial>=20].groupby('hi').points.mean()
for K in [2,3,5,10]:
  e=T[T.trial<K]; print('cost K',K,((e.hi.map(st)-e.points).sum())/450)
# pts per trial end dip controlling regime
T['endz']=T.trial>=90
r=[]
for s,g in T[T.trial>=20].groupby('sub'):
  d=[]
  for h in [0,1]:
    gg=g[g.hi==h]; d.append(gg[gg.endz].points.mean()-gg[~gg.endz].points.mean())
  r.append(np.mean(d))
r=np.array(r); print('end dip regime-ctrl',r.mean(),sem(r),stats.ttest_1samp(r,0).pvalue)
