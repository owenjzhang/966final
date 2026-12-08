import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
from sklearn.metrics import roc_auc_score
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
g=T.groupby(['sub','block'])
T['nl']=g.large.shift(-1); T['sw']=(T.nl!=T.large).astype(float); T.loc[T.nl.isna(),'sw']=np.nan
spb=T.groupby('sub').sw.sum()/15; rate=T.groupby('sub').sw.mean()
print('switches/block sorted',np.sort(spb.values).round(2))
print('rate sorted',np.sort(rate.values).round(3))
rare=spb<4; print('n rare',rare.sum(),'rare max %.2f regular min %.2f max %.2f'%(spb[rare].max(),spb[~rare].min(),spb[~rare].max()))
print('regime switches per block %.2f'%(T.groupby(['sub','block']).hsd_switch.sum().mean()))
pl=T.groupby(['sub','hi']).large.mean().unstack(); sens=pl[1]-pl[0]
for nm,m in [('rare',rare),('reg',~rare),('all',rare|~rare)]:
    q=T[T['sub'].map(m)]
    ap=q.groupby('sub').apply(lambda d:((d.large==d.hi)).mean())
    hr=q.groupby('sub').hit.mean(); pt=q.groupby('sub').points.mean()
    print(nm,'spb %.2f±%.2f PL %.3f±%.3f sens %.3f±%.3f approp %.3f±%.3f hit %.3f±%.3f pts %.2f±%.2f'%(spb[m].mean(),sem(spb[m].values),T[T['sub'].map(m)].groupby('sub').large.mean().mean(),sem(T[T['sub'].map(m)].groupby('sub').large.mean().values),sens[m].mean(),sem(sens[m].values),ap.mean(),sem(ap.values),hr.mean(),sem(hr.values),pt.mean(),sem(pt.values)))
print('PL lo %.3f±%.3f hi %.3f±%.3f diff t %.2f p %.1e npos %d'%(pl[0].mean(),sem(pl[0].values),pl[1].mean(),sem(pl[1].values),*stats.ttest_rel(pl[1],pl[0]),(sens>0).sum()))
print('ci',boot_ci(sens.values))
print('pooled PL lo %.3f hi %.3f'%(T[T.hi==0].large.mean(),T[T.hi==1].large.mean()))
print('rho switchrate-sens %.2f'%stats.spearmanr(spb,sens)[0])
kb=T.groupby('sub').on_grid.mean()>0.5; print('kbd among rare',(kb&rare).sum())
auc=T.groupby('sub').apply(lambda d:roc_auc_score(d.hi,d.large) if d.large.nunique()>1 else 0.5); print('AUC %.3f±%.3f max %.2f'%(auc.mean(),sem(auc.values),auc.max()))
from scipy.stats import norm
def dp(d):
    h=np.clip(d.large[d.hi==1].mean(),1/(2*(d.hi==1).sum()),1-1/(2*(d.hi==1).sum())); f=np.clip(d.large[d.hi==0].mean(),1/(2*(d.hi==0).sum()),1-1/(2*(d.hi==0).sum()))
    return norm.ppf(h)-norm.ppf(f)
dd=T.groupby('sub').apply(dp); print("d' %.2f±%.2f"%(dd.mean(),sem(dd.values)))
# categories
cats={}
from collections import Counter
for s,d in T.groupby('sub'):
    p=d.large.mean()
    if p<0.1: cats[s]='small';continue
    if p>0.9: cats[s]='large';continue
    bd=d.groupby('block').apply(lambda b:b.large[b.hi==1].mean()-b.large[b.hi==0].mean()).dropna()
    t=stats.ttest_1samp(bd,0)
    cats[s]='sens' if (t.statistic>0 and t.pvalue/2<0.05) else ('inv' if (t.statistic<0 and t.pvalue/2<.05) else 'insens')
print(Counter(cats.values()))
cats2={}
for s,d in T.groupby('sub'):
    p=d.large.mean()
    if p<0.1: cats2[s]='small';continue
    if p>0.9: cats2[s]='large';continue
    bd=d.groupby('block').apply(lambda b:b.large[b.hi==1].mean()-b.large[b.hi==0].mean()).dropna()
    t=stats.ttest_1samp(bd,0); cats2[s]='sens' if (t.statistic>0 and t.pvalue<0.05) else 'other'
print('two-sided',Counter(cats2.values()))
# switch table regular
R=T[T['sub'].map(~rare)&T.sw.notna()].copy(); R['ap']=R.pe.abs()
def c(d):
    o={}
    s=d[d.large==0]; l=d[d.large==1]
    o['s_hit']=s.sw[s.ap<=30].mean(); o['s_near']=s.sw[(s.ap>30)&(s.ap<=60)].mean(); o['s_far']=s.sw[s.ap>60].mean()
    o['l_waste']=l.sw[l.ap<=30].mean(); o['l_need']=l.sw[(l.ap>30)&(l.ap<=60)].mean(); o['l_miss']=l.sw[l.ap>60].mean()
    return pd.Series(o)
W=R.groupby('sub').apply(c); print(pd.DataFrame({'m':W.mean(),'s':W.apply(lambda v:sem(v.dropna().values)),'n':W.count()}).round(3))
print('wilcoxon waste vs need p %.1e'%stats.wilcoxon(W.l_waste,W.l_need).pvalue)
# P(large next) vs |pe| bins, small paddle
for w in [0,1]:
    q=R[R.large==w]; b=q.groupby(['sub',pd.cut(q.ap,[0,10,20,30,45,60,90,180])]).nl.mean().unstack()
    print('width',w,b.mean().round(2).values)
