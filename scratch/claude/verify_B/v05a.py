import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
T,B=load()
T['pts']=T.points
ps=T.groupby('sub').agg(hit=('hit','mean'),large=('large','mean'))
print('hit',ps.hit.mean()*100,sem(ps.hit)*100,'large',ps.large.mean()*100,sem(ps.large)*100)
bs=B.groupby('sub').score.mean(); print('score',bs.mean(),sem(bs), 'earned',bs.mean()-110)
print('range',B.score.min(),B.score.max(),(B.score<110).sum())
# per trial per regime
pr=T.groupby(['sub','hi']).points.mean().unstack(); print('pts/trial lo hi',pr.mean().values,sem(pr.values))
# 2x2
for h in [0,1]:
  for l in [0,1]:
    d=T[(T.hi==h)&(T.large==l)]
    g=T.assign(c=(T.hi==h)&(T.large==l)).groupby('sub')
    share=g.c.mean()
    hr=d.groupby('sub').hit.mean()
    ppb=T.assign(p=np.where((T.hi==h)&(T.large==l),T.points,0)).groupby(['sub','block']).p.sum().groupby('sub').mean()
    lost=(10*((d.hit==0)).sum())/450
    print(h,l,'share %.1f±%.1f hit %.3f±%.3f n%d ppt %.2f ppb %.1f±%.1f lost %.1f'%(share.mean()*100,sem(share)*100,hr.mean(),sem(hr),len(hr),d.points.mean(),ppb.mean(),sem(ppb),lost))
print('pooled P(large|lo/hi)',T.groupby('hi').large.mean().values)
# errors
for h in [0,1]:
  d=T[T.hi==h]
  a=d.groupby('sub').pe.apply(lambda x: np.abs(x).mean()); print('mean|pe|',h,a.mean(),sem(a),'p99',np.percentile(np.abs(d.pe),99))
  print(' noise rms pooled',np.sqrt((d.noise**2).mean()))
  for lo in [0,1,2,3,10]:
    e=d[d.trial>=lo]
    r=e.groupby('sub').err_mean.apply(lambda x: np.sqrt((x**2).mean()))
    print(' trials>=%d RMS track per-sub %.2f±%.2f pooled %.2f'%(lo,r.mean(),sem(r),np.sqrt((e.err_mean**2).mean())))
    print('   var pe %.0f var track %.0f frac %.3f ; meansq: pe %.0f trk %.0f frac %.3f'%(e.pe.var(),e.err_mean.var(),e.err_mean.var()/e.pe.var(),(e.pe**2).mean(),(e.err_mean**2).mean(),(e.err_mean**2).mean()/(e.pe**2).mean()))
  print(' frac>60 all', (np.abs(d.err_mean)>60).mean(), 'excl t0', (np.abs(d[d.trial>0].err_mean)>60).mean())
  print(' kurt', stats.kurtosis(d.err_mean), stats.kurtosis(d[d.trial>0].err_mean),stats.kurtosis(d[d.trial>=10].err_mean))
b=T.groupby('sub').err_mean.mean(); print('bias',b.mean(),sem(b),stats.ttest_1samp(b,0).pvalue)
t0=T[T.trial==0]; print('t0 hit',t0.hit.mean(),'mean|trk|',np.abs(t0.err_mean).mean(),'unmoved',(t0.betloc_raw==0).mean(), 'trial1 median',np.median(np.abs(T[T.trial==1].err_mean)))
for t in range(2,6): print(t,np.median(np.abs(T[T.trial==t].err_mean)))
