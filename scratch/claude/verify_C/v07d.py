import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
import statsmodels.api as sm
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
g=T.groupby(['sub','block']); T['nl']=g.large.shift(-1); T['sw']=(T.nl!=T.large).astype(float); T.loc[T.nl.isna(),'sw']=np.nan
rare=(T.groupby('sub').sw.sum()/15)<4
W=[];W3=[]
for s,q in T[T['sub'].map(~rare)].dropna(subset=['nl']).groupby('sub'):
    X=sm.add_constant(pd.DataFrame({'l':q.large,'n':q.noise.abs()/30,'e':q.err_mean.abs()/30})); W.append(sm.Logit(q.nl,X).fit(disp=0).params.values)
    X=sm.add_constant(pd.DataFrame({'l':q.large,'p':q.pe.abs()/30,'e':q.err_mean.abs()/30})); W3.append(sm.Logit(q.nl,X).fit(disp=0).params.values)
W=np.array(W); print('noise %.2f err %.2f'%(W[:,2].mean(),W[:,3].mean()))
W3=np.array(W3); print('given |pe|: |err| extra %.2f±%.2f'%(W3[:,3].mean(),sem(W3[:,3])))
