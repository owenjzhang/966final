import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
import statsmodels.api as sm
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
g=T.groupby(['sub','block']); T['nl']=g.large.shift(-1); T['sw']=(T.nl!=T.large).astype(float); T.loc[T.nl.isna(),'sw']=np.nan
spb=T.groupby('sub').sw.sum()/15; rare=spb<4
T['ap']=T.pe.abs()/30
for k in range(1,8): T[f'ap{k}']=g.ap.shift(k)
T['pl']=g.large.shift(1)
T['an']=T.noise.abs()/30; T['ae']=T.err_mean.abs()/30
R=T[T['sub'].map(~rare)].dropna(subset=['nl','pl']+[f'ap{k}' for k in range(1,8)])
cols=['large','pl','ap']+[f'ap{k}' for k in range(1,8)]
W=[];W2=[];A=[]
for s,q in R.groupby('sub'):
    try: r=sm.Logit(q.nl,sm.add_constant(q[cols])).fit(disp=0,maxiter=200); W.append(r.params.values)
    except Exception as e: print(s,e)
    r2=sm.Logit(q.nl,sm.add_constant(q[['large','pl','an','ae']])).fit(disp=0,maxiter=200); W2.append(r2.params.values)
    a=sm.Logit(q.nl,sm.add_constant(q[['large','pl','ap']])).fit(disp=0).aic; b=sm.Logit(q.nl,sm.add_constant(q[['large','pl','an']])).fit(disp=0).aic; A.append(b-a)
W=np.array(W); print('kernel',W[:,3:].mean(0).round(2),'sem',sem(W[:,3:]).round(2)); print('stick median %.2f IQR %.2f-%.2f'%(np.median(W[:,1]),*np.percentile(W[:,1],[25,75])))
W2=np.array(W2); print('noise %.2f±%.2f err %.2f±%.2f wil p %.4f'%(W2[:,3].mean(),sem(W2[:,3]),W2[:,4].mean(),sem(W2[:,4]),stats.wilcoxon(W2[:,3],W2[:,4]).pvalue))
A=np.array(A); print('dAIC noise-pe %.0f±%.0f n>0 %d'%(A.mean(),sem(A),(A>0).sum()))
# two-trial accumulation
Q=T[T['sub'].map(~rare)&(T.large==0)&(T.pl==0)].dropna(subset=['nl','ap1'])
Q=Q.assign(c=(Q.ap1>1).astype(int).astype(str)+(Q.ap>1).astype(int).astype(str))
print(Q.groupby(['sub','c']).nl.mean().unstack().mean().round(3).to_dict())
# block start
Rr=T[T['sub'].map(~rare)]
print('regular P(L) trial0-2',[round(Rr[Rr.trial==k].groupby('sub').large.mean().mean(),2) for k in range(3)],'10-99 %.2f'%Rr[Rr.trial>=10].groupby('sub').large.mean().mean())
print('all P(L) trial0,1',[round(T[T.trial==k].groupby('sub').large.mean().mean(),3) for k in range(2)],'later %.3f'%T[T.trial>=2].groupby('sub').large.mean().mean())
# points by regime x width
P=T.groupby(['sub','hi','large']).points.agg(['mean','size'])
P=P[P['size']>=20]['mean'].unstack([1,2]); print(P.mean().round(2).to_dict(), P.count().to_dict())
print('lo: L>S n',((P[(0,1)]>P[(0,0)]).sum()), 'of',P[[(0,1),(0,0)]].dropna().shape[0],'hi: S>=L',(P[(1,0)]>=P[(1,1)]).sum(),'of',P[[(1,1),(1,0)]].dropna().shape[0])
# reversal
