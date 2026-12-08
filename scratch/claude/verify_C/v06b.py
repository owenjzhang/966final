import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
T,B=load(); D=T[T.upd_c.notna()].copy(); D['apos']=D.pe.abs()
for spec in ['hi','hi+apos','hi+apos+large','hi+large']:
    co=[]
    for s,g in D.groupby('sub'):
        cols=[g.pe]+[g.pe*(g[c]/100 if c=='apos' else g[c]) for c in spec.split('+')]
        co.append(np.linalg.lstsq(np.c_[tuple(cols)],g.upd_c.values,rcond=None)[0][1])
    co=np.array(co); print(spec,'pe x hi %.3f±%.3f p %.3f'%(co.mean(),sem(co),stats.ttest_1samp(co,0).pvalue))
# within-band regime diff with width fixed (small only / large only)
def ols(d): return (d.upd_c*d.pe).sum()/(d.pe**2).sum() if len(d)>=10 else np.nan
for w in [0,1]:
  for lo_,hi_ in [(0,15),(15,30),(30,60)]:
    x=D[(D.apos>lo_)&(D.apos<=hi_)&(D.large==w)]
    r=x.groupby('sub').apply(lambda d:ols(d[d.hi==0])-ols(d[d.hi==1])).dropna()
    print('width',w,'band',lo_,hi_,'lo-hi %.3f±%.3f n %d'%(r.mean(),sem(r.values),len(r)))
# P(large) by regime x |pe| band (mechanism check)
print(D.groupby([pd.cut(D.apos,[0,15,30,60,180]),'hi']).large.mean().unstack())
