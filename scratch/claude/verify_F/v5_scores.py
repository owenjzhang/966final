import sys; sys.path.insert(0, '../shared')
from common import *
import re as re_
import statsmodels.formula.api as smf, statsmodels.api as sm
from scipy import stats
from patsy.builtins import C
T,B=load(); B=B.copy(); B['g']=1
m=smf.mixedlm('score~1',B,groups='g',vc_formula={'sub':'0+C(sub)','seq':'0+C(seq)'}).fit(reml=True)
vc=dict(zip(m.model.exog_vc.names,m.vcomp)); res=m.scale; tot=sum(vc.values())+res
print({k:round(v/tot,3) for k,v in vc.items()},'res',round(res/tot,3),'SDs',{k:round(np.sqrt(v),1) for k,v in vc.items()},round(np.sqrt(res),1))
m2=smf.mixedlm('score~block',B,groups='g',vc_formula={'sub':'0+C(sub)','seq':'0+C(seq)'}).fit(reml=True)
vc2=dict(zip(m2.model.exog_vc.names,m2.vcomp)); tot2=sum(vc2.values())+m2.scale
print('with block', {k:round(v/tot2,3) for k,v in vc2.items()}, round(m2.scale/tot2,3), m2.params['block'], m2.bse['block'])
# fixed effects ANOVA adj R2
for f in ['C(sub)','C(seq)','C(sub)+C(seq)','C(sub)+C(seq)+block']:
    o=smf.ols('score~'+f,B).fit(); print(f, round(o.rsquared_adj,3), (round(o.params['block'],2),round(o.bse['block'],2)) if 'block' in f else '')
# same-seq score correlation
import itertools
sm_=B.groupby('sub').score.transform('mean'); B['sc_c']=B.score-sm_
pr=[(a,b) for q,g in B.groupby('seq') for a,b in itertools.combinations(g.index,2)]
for c in ['score','sc_c']:
    x=B.loc[[a for a,b in pr],c].values; y=B.loc[[b for a,b in pr],c].values
    print(c,'pair corr (symmetrised) %.3f  plain %.3f'%(np.corrcoef(np.r_[x,y],np.r_[y,x])[0,1], np.corrcoef(x,y)[0,1]))
# BLUP seq effects
re=m.random_effects[1]; seqeff=pd.Series({int(re_.findall(r'\[(\d+)\]',k)[0]):v for k,v in re.items() if k.startswith('seq')})
B['se']=B.seq.map(seqeff)
luck=B.groupby('sub').se.mean(); print('luck SD %.1f min %.1f max %.1f; pounds %.3f %.3f'%(luck.std(ddof=1),luck.min(),luck.max(),luck.min()*15*0.0005,luck.max()*15*0.0005))
raw=B.groupby('sub').score.mean(); adj=raw-luck
print('rho %.3f'%stats.spearmanr(raw,adj)[0], 'rank change median', np.median(np.abs(raw.rank()-adj.rank())), 'max', np.abs(raw.rank()-adj.rank()).max())
print('luck var share of raw between-sub var %.3f'%(luck.var()/raw.var()))
# sequence properties
T2=T.copy(); T2['absn']=np.abs(T2.noise)
P=T2.groupby('seq').agg(rmsn=('noise',lambda x: np.sqrt(np.mean(x**2))),fhi=('hi','mean'),out60=('absn',lambda x:(x>60).mean()),nsw=('hsd_switch','sum'))
P['nsw']=P.nsw/T2.groupby('seq').size()*100
pl=T2.groupby(['seq','sub','block']).d_hmean.apply(lambda x: np.nansum(np.abs(x))).groupby('seq').first(); P['path']=pl
# fixed seq effects from sub+seq OLS
o=smf.ols('score~C(sub)+C(seq)',B).fit()
fe=pd.Series({q:o.params.get(f'C(seq)[T.{q}]',0.0) for q in range(100)}); fe=fe-fe.mean()
for c in ['rmsn','fhi','out60','path','nsw']:
    print(c,'r with FE %.2f with BLUP %.2f'%(np.corrcoef(P[c],fe)[0,1],np.corrcoef(P[c],seqeff.sort_index())[0,1]))
print('fhi range', P.fhi.min(), P.fhi.max())
X=sm.add_constant(P[['rmsn','fhi','out60','path','nsw']]); print('R2 5 props on FE %.3f'%sm.OLS(fe,X).fit().rsquared)
print('FE luck SD', B.assign(fe=B.seq.map(fe)).groupby('sub').fe.mean().std())
# split-half reliability of seq effect: random halves of viewers? 
# practice per-sub slope of seq-adjusted score
B['adj']=B.score-B.se
sl=[np.polyfit(g.block,g.adj,1)[0] for s,g in B.groupby('sub')]
print('per-sub slope %.2f +- %.2f'%(np.mean(sl),sem(sl)), stats.ttest_1samp(sl,0))
print('corr seq-effect vs block', np.corrcoef(B.se,B.block)[0,1], np.corrcoef(B.seq.map(fe),B.block)[0,1])
