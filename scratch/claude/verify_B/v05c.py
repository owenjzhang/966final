import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats, optimize
T,B=load()
y=B.score.values.astype(float); n=len(y)
Zs=np.eye(30)[B['sub'].values]; Zq=np.eye(100)[B['seq'].values]; X=np.ones((n,1))
def nll(th):
  a,b,c=np.exp(th)
  V=a*Zs@Zs.T+b*Zq@Zq.T+c*np.eye(n)
  L=np.linalg.cholesky(V); Vi=np.linalg.inv(V)
  XtViX=X.T@Vi@X; beta=np.linalg.solve(XtViX,X.T@Vi@y); r=y-X@beta
  return 0.5*(2*np.log(np.diag(L)).sum()+np.log(np.linalg.det(XtViX))+r@Vi@r)
o=optimize.minimize(nll,np.log([1000,1000,3000]),method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-6,fatol=1e-8))
v=np.exp(o.x); print('REML var',v, v/v.sum())
# score in earned-points-per-trial would be same shares
# learning slopes
T['k']=1
blk=T.groupby(['sub','block']).agg(hit=('hit','mean'),large=('large','mean')).reset_index()
blk=blk.merge(B[['sub','block','score','seq']])
trk=T[T.trial>=10].groupby(['sub','block']).err_mean.apply(lambda x: np.sqrt((x**2).mean())).rename('trk').reset_index()
blk=blk.merge(trk)
ws=T.groupby(['sub','block','hi']).large.mean().unstack(); ws=(ws[1]-ws[0]).rename('ws').reset_index(); blk=blk.merge(ws)
for m,sc in [('score',1),('hit',100),('large',100),('trk',1),('ws',1)]:
  sl=blk.groupby('sub').apply(lambda g: np.polyfit(g.block,g[m]*sc,1)[0] if g[m].notna().sum()>2 else np.nan,include_groups=False)
  sl=sl.dropna(); t=stats.ttest_1samp(sl,0); print(m,'slope %.3f ± %.3f p=%.3f n=%d'%(sl.mean(),sem(sl),t.pvalue,len(sl)))
b0=blk[blk.block==0].groupby('sub').score.mean(); br=blk[blk.block>0].groupby('sub').score.mean()
print('block0',b0.mean(),br.mean(),stats.ttest_rel(b0,br).pvalue, stats.wilcoxon(b0,br).pvalue)
# FE model for large
import statsmodels.formula.api as smf
m=smf.ols('large ~ block + C(sub) + C(seq)',blk.rename(columns={})).fit(); print('FE large slope',m.params['block'],m.pvalues['block'])
m=smf.ols('score ~ block + C(sub) + C(seq)',blk).fit(); print('FE score slope',m.params['block'],m.pvalues['block'])
# split-half
ps=lambda d,c: d.groupby('sub')[c].mean()
for c in ['hit','large','trk','score','ws']:
  o_=blk[blk.block%2==1]; e=blk[blk.block%2==0]
  r=np.corrcoef(ps(o_,c),ps(e,c))[0,1]; print('split',c,'r=%.2f SB=%.2f'%(r,2*r/(1+r)))
# participants range
s=B.groupby('sub').score.mean(); print('score range',s.min(),s.idxmin(),s.max(),s.idxmax())
p=T.groupby('sub').agg(hit=('hit','mean'),large=('large','mean')); print('hit range',p.hit.min(),p.hit.max(),'large',p.large.min(),p.large.max(), (p.large<0.02).sum(),(p.large>0.95).sum())
w=T.groupby(['sub','hi']).large.mean().unstack(); w=w[1]-w[0]; print('ws',w.min(),w.max(),(w<0.05).sum(), 'mean',w.mean())
rt=T[T.trial>=10].groupby('sub').err_mean.apply(lambda x: np.sqrt((x**2).mean()))
print('r score trk',np.corrcoef(s,rt)[0,1], 'rho hit large',stats.spearmanr(p.hit,p.large)[0],np.corrcoef(p.hit,p.large)[0,1])
print('R2 hit',np.corrcoef(s,p.hit)[0,1]**2,'R2 large',np.corrcoef(s,p.large)[0,1]**2)
X=np.c_[np.ones(30),rt,p.large]; bb=np.linalg.lstsq(X,p.hit,rcond=None)[0]; res=p.hit-X@bb; print('R2 hit~trk+large',1-res.var()/p.hit.var())
