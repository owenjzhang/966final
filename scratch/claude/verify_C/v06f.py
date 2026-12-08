import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
T,B=load(); D=T[T.upd_c.notna()].copy(); D['ap']=D.pe.abs()
g=D.groupby('sub')
ols=g.apply(lambda d:(d.upd_c*d.pe).sum()/(d.pe**2).sum())
ros=g.apply(lambda d:(d.upd_c*np.sign(d.pe)).sum()/d.ap.sum())
med=g.apply(lambda d:np.median((d.upd_c/d.pe)[d.ap>10]))
x=D[D.ap>10]; pm=x.groupby('sub').apply(lambda d:(d.upd_c.abs()>=1.5).mean())
pm_all=g.apply(lambda d:(d.upd_c.abs()>=1.5).mean())
for n,v in [('ols',ols),('ros',ros),('med',med)]: print(n,'rho with P(move|pe>10) %.2f, with P(move all) %.2f'%(stats.spearmanr(v,pm)[0],stats.spearmanr(v,pm_all)[0]))
print('SD P(move|>10) %.3f'%pm.std())
