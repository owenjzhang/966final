import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
g=T.groupby(['sub','block'])
T['dr']=cdiff(T.hmean,g.hmean.shift(3))
q=T[T.dr.abs()>=10]; v=q.groupby('sub').apply(lambda d:(d.err_mean*np.sign(d.dr)).mean()); print('lag %.1f±%.1f'%(v.mean(),sem(v.values)))
k=pd.read_pickle('../sec08_sequential/cache/kalman.pkl').sort_values(['sub','block','trial'])
k['dr']=cdiff(k.hmean,k.groupby(['sub','block']).hmean.shift(3)); q=k[k.dr.abs()>=10]; print('kalman lag %.1f'%q.groupby('sub').apply(lambda d:(d.err_mean*np.sign(d.dr)).mean()).mean())
