import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
g=T.groupby(['sub','block'])
D=T[T.upd_c.notna()].copy(); D['ap']=D.pe.abs(); D['r']=D.upd_c/D.pe
def ols(d): return (d.upd_c*d.pe).sum()/(d.pe**2).sum()
X=D[D.ap<90]
o=X.groupby(['sub','hi','large']).apply(ols).unstack([1,2])
print('OLS |pe|<90 by regime x width', o.mean().round(3).to_dict(), sem(o.values).round(3))
o2=X.groupby(['sub','hi']).apply(ols).unstack(); print('OLS |pe|<90 lo %.3f hi %.3f'%(o2[0].mean(),o2[1].mean()))
for bins in [[5,15,30,45,60,90],[5,10,20,30,45,60,90],[5,15,30,60,90]]:
    Y=D[(D.ap>5)&(D.ap<90)].copy(); Y['b']=pd.cut(Y.ap,bins)
    M=Y.groupby(['sub','hi','b','large']).r.agg(['median','size'])
    M=M[M['size']>=5]['median'].unstack('large')
    wd=(M[1]-M[0]).groupby(level=0).mean()
    M2=Y.groupby(['sub','large','b','hi']).r.agg(['median','size']); M2=M2[M2['size']>=5]['median'].unstack('hi')
    rd=(M2[1]-M2[0]).groupby(level=0).mean()
    print(bins,'width L-S %.3f±%.3f n %d neg %d | regime H-L %.3f±%.3f'%(wd.mean(),sem(wd.dropna().values),wd.notna().sum(),(wd<0).sum(),rd.mean(),sem(rd.values)))
# PE autocorrelation within same block & regime run
T['run']=g.hsd_switch.cumsum()
ac={0:[],1:[]}
for s,q in T.groupby('sub'):
    for h in [0,1]:
        a=[];b=[]
        for (bl,rn),r in q[q.hi==h].groupby(['block','run']):
            p=r.pe.values
            if len(p)>1: a+=list(p[:-1]); b+=list(p[1:])
        ac[h].append(np.corrcoef(a,b)[0,1])
lr_lo=X.groupby('sub').apply(lambda d:ols(d[d.hi==0])); lr_hi=X.groupby('sub').apply(lambda d:ols(d[d.hi==1]))
for h in [0,1]:
    v=np.array(ac[h]); print('ACF1 regime',h,'%.3f±%.3f npos %d nneg %d rho with LR %.2f'%(v.mean(),sem(v),(v>0).sum(),(v<0).sum(),stats.spearmanr(v,[lr_lo,lr_hi][h])[0]))
allv=np.r_[ac[0],ac[1]]; print('pooled rho',stats.spearmanr(allv,np.r_[lr_lo,lr_hi])[0])
# lag1 ACF via mean-centred within run (alternative)
