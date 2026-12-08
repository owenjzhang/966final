import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
import itertools
T,B=load()
for h in [0,1]:
  for l in [0,1]:
    d=T[(T.hi==h)&(T.large==l)]; print(h,l,'per-sub ppt',d.groupby('sub').points.mean().mean())
# kurtosis per sub
d=T[T.hi==0]; print('kurt per-sub mean all', d.groupby('sub').err_mean.apply(stats.kurtosis).mean(), 'trials>=10',d[d.trial>=10].groupby('sub').err_mean.apply(stats.kurtosis).mean(), 'trial>=1 per sub', d[d.trial>=1].groupby('sub').err_mean.apply(stats.kurtosis).mean())
print('t1 median per-sub', T[T.trial==1].groupby('sub').err_mean.apply(lambda x: np.median(np.abs(x))).median(), 'mean abs t1', np.abs(T[T.trial==1].err_mean).mean())
# same-seq correlation
B['c']=B.score-B.groupby('sub').score.transform('mean')
def pairs(col):
  xs=[];ys=[]
  for s,g in B.groupby('seq'):
    v=g[col].values
    for i,j in itertools.permutations(range(len(v)),2): xs.append(v[i]); ys.append(v[j])
  return np.corrcoef(xs,ys)[0,1], len(xs)//2
print('raw',pairs('score'),'centred',pairs('c'))
# intraclass: seq means
# crossed RE via statsmodels
import statsmodels.formula.api as smf
import statsmodels.api as sm
B['one']=1
md=sm.MixedLM.from_formula('score ~ 1', groups='one', vc_formula={'sub':'0+C(sub)','seq':'0+C(seq)'}, data=B)
r=md.fit(reml=True)
vs=r.vcomp; ve=r.scale; tot=vs.sum()+ve
print('vc',r.model.exog_vc.names if hasattr(r.model,'exog_vc') else '', vs, ve, vs/tot, ve/tot)
# method-of-moments check: two-way ANOVA additive
import statsmodels.formula.api as smf
m=smf.ols('score ~ C(sub)+C(seq)',B).fit(); 
from statsmodels.stats.anova import anova_lm
print(anova_lm(m,typ=2))
print('total var',B.score.var())
