import sys; sys.path.insert(0,'../shared')
from common import *
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
T,B=load()
D=T[T.upd_c.notna()].copy()
print('n upd',len(D))
u=D.upd_c.values
print('exact0 %.4f <0.5 %.4f <1.5 %.4f'%((u==0).mean(),(np.abs(u)<0.5).mean(),(np.abs(u)<1.5).mean()))
g=D.groupby('sub')
f15=g.apply(lambda d:(d.upd_c.abs()<1.5).mean())
print('f<1.5 mean %.3f sem %.3f min %.3f (P%d) max %.3f (P%d)'%(f15.mean(),sem(f15.values),f15.min(),f15.idxmin(),f15.max(),f15.idxmax()))
kb=g.on_grid.mean()>0.5
print('kbd n',kb.sum(),'kbd %.3f mouse %.3f p %.3f'%(f15[kb].mean(),f15[~kb].mean(),stats.ttest_ind(f15[kb],f15[~kb]).pvalue))
m=D[~D['sub'].map(kb)]; a=m.upd_c.abs(); print('mouse 0<|u|<1.5 %.4f'%(((a>0)&(a<1.5)).mean()))
def ols(d): return (d.upd_c*d.pe).sum()/(d.pe**2).sum()
lo=g.apply(lambda d:ols(d[d.hi==0])); hi=g.apply(lambda d:ols(d[d.hi==1]))
print('LR lo %.3f±%.3f hi %.3f±%.3f p %.3f nlower %d ratio med %.3f rho %.2f'%(lo.mean(),sem(lo.values),hi.mean(),sem(hi.values),stats.ttest_rel(lo,hi).pvalue,(hi<lo).sum(),(hi/lo).median(),stats.spearmanr(lo,hi)[0]))
allr=g.apply(ols)
print('OLS all %.3f±%.3f range %.2f-%.2f'%(allr.mean(),sem(allr.values),allr.min(),allr.max()))
def hub(d):
    r=sm.RLM(d.upd_c.values,d.pe.values[:,None],M=sm.robust.norms.HuberT()).fit(); return r.params[0]
hb=g.apply(hub)
ros=g.apply(lambda d:(d.upd_c*np.sign(d.pe)).sum()/d.pe.abs().sum())
med=g.apply(lambda d:np.median((d.upd_c/d.pe)[d.pe.abs()>10]))
mv=g.apply(lambda d:ols(d[d.upd_c.abs()>=1.5]))
mv0=g.apply(lambda d:ols(d[d.upd_c!=0]))
for n,x in [('huber',hb),('ros',ros),('med',med),('moved1.5',mv),('moved!=0',mv0)]:
    print(n,'%.3f±%.3f %.2f-%.2f rho %.2f'%(x.mean(),sem(x.values),x.min(),x.max(),stats.spearmanr(x,allr)[0]))
# pmove vs |pe|
D['mv']=D.upd_c.abs()>=1.5
ape=D.pe.abs()
print('P(move) |pe|<5 %.3f >60 %.3f'%(D.mv[ape<5].mean(),D.mv[ape>60].mean()))
print('per-sub mean |pe|<5 %.3f >60 %.3f'%(D[ape<5].groupby('sub').mv.mean().mean(),D[ape>60].groupby('sub').mv.mean().mean()))
# logistic per participant on |pe|
th=[]
for s,d in D.groupby('sub'):
    X=sm.add_constant(d.pe.abs().values)
    try:
        r=sm.Logit(d.mv.values.astype(float),X).fit(disp=0); th.append(-r.params[0]/r.params[1])
    except Exception as e: th.append(np.nan)
th=np.array(th); print('logit 50%% |pe|: median %.1f IQR %.1f-%.1f range %.1f-%.1f'%(np.nanmedian(th),*np.nanpercentile(th,[25,75]),np.nanmin(th),np.nanmax(th)))
th2=[]
for s,d in D.groupby('sub'):
    X=sm.add_constant(np.log(d.pe.abs().values+0.1))
    r=sm.Logit(d.mv.values.astype(float),X).fit(disp=0); th2.append(np.exp(-r.params[0]/r.params[1]))
print('logit log|pe| 50%%: median %.1f IQR %.1f-%.1f range %.1f-%.1f'%(np.median(th2),*np.percentile(th2,[25,75]),min(th2),max(th2)))
print('P(move|hit) %.3f miss %.3f'%(D.groupby('sub').apply(lambda d:d.mv[d.hit==1].mean()).mean(),D.groupby('sub').apply(lambda d:d.mv[d.hit==0].mean()).mean()))
w=D[ape<=30]; pl=w.groupby(['sub','large']).mv.mean().unstack(); print('P(move) |pe|<=30 small-large %.3f'%(pl[0]-pl[1]).mean())
# prev moved coefficient
D=D.sort_values(['sub','block','trial'])
D['prevmv']=D.groupby(['sub','block']).mv.shift(1)
cs=[]
for s,d in D.dropna(subset=['prevmv']).groupby('sub'):
    X=sm.add_constant(np.c_[np.log(d.pe.abs()+0.1),d.prevmv.astype(float)])
    cs.append(sm.Logit(d.mv.astype(float),X).fit(disp=0).params[2])
cs=np.array(cs); print('prev moved coef %.2f±%.2f npos %d'%(cs.mean(),sem(cs),(cs>0).sum()))
# lr vs P(move) and moved-LR
pm=g.apply(lambda d:(d.upd_c.abs()>=1.5).mean())
print('rho LR~movedLR %.2f LR~Pmove %.2f p %.3f'%(stats.spearmanr(allr,mv)[0],*stats.spearmanr(allr,pm)))
# width effect
ls=g.apply(lambda d:ols(d[d.large==0]) if (d.large==0).sum()>20 else np.nan); ll=g.apply(lambda d:ols(d[d.large==1]) if (d.large==1).sum()>20 else np.nan)
df=(ls-ll).dropna(); print('width small %.3f large %.3f diff %.3f±%.3f n %d npos %d'%(ls.mean(),ll.mean(),df.mean(),sem(df.values),len(df),(df>0).sum()))
for lo_,hi_ in [(0,30),(30,60),(60,181)]:
    w=D[(ape>lo_)&(ape<=hi_)] if lo_>0 else D[ape<=hi_]
    r=w.groupby('sub').apply(lambda d:ols(d[d.large==0])-ols(d[d.large==1]) if min((d.large==0).sum(),(d.large==1).sum())>=10 else np.nan).dropna()
    print('band',lo_,hi_,'%.3f±%.3f n %d'%(r.mean(),sem(r.values),len(r)))
# hit vs miss LR
h=g.apply(lambda d:ols(d[d.hit==1])); mi=g.apply(lambda d:ols(d[d.hit==0])); print('LR hit %.3f miss %.3f'%(h.mean(),mi.mean()))
# regime at matched |pe| bands
for lo_,hi_ in [(0,15),(15,30),(30,60)]:
    w=D[(ape>lo_)&(ape<=hi_)]
    r=w.groupby('sub').apply(lambda d:ols(d[d.hi==0])-ols(d[d.hi==1])); print('regime band',lo_,hi_,'lo-hi %.3f'%r.mean())
# interaction with width control
ib=[];ib0=[]
for s,d in D.groupby('sub'):
    X=np.c_[d.pe,d.pe*d.hi,d.pe*d.large]; ib.append(np.linalg.lstsq(X,d.upd_c,rcond=None)[0][1])
    X=np.c_[d.pe,d.pe*d.hi]; ib0.append(np.linalg.lstsq(X,d.upd_c,rcond=None)[0][1])
ib=np.array(ib); print('pe*hi w/o width %.3f±%.3f; with width %.3f±%.3f p %.2f'%(np.mean(ib0),sem(np.array(ib0)),ib.mean(),sem(ib),stats.ttest_1samp(ib,0).pvalue))
# trials >=5 after switch
T2=T.sort_values(['sub','block','trial']).copy()
T2['run']=T2.groupby(['sub','block']).hsd_switch.cumsum()
T2['pos']=T2.groupby(['sub','block','run']).cumcount()
first=(T2.groupby(['sub','block']).run.transform('min')==T2.run)
E=T2[T2.upd_c.notna()&((T2.pos>=5)|first&False)]
E=T2[T2.upd_c.notna()&(T2.pos>=5)&(T2.run>0)]
a=E.groupby('sub').apply(lambda d:ols(d[d.hi==0])); b=E.groupby('sub').apply(lambda d:ols(d[d.hi==1])); print('>=5 after switch lo %.3f hi %.3f'%(a.mean(),b.mean()))
E=T2[T2.upd_c.notna()&(T2.pos>=5)]
a=E.groupby('sub').apply(lambda d:ols(d[d.hi==0])); b=E.groupby('sub').apply(lambda d:ols(d[d.hi==1])); print('pos>=5 incl first run lo %.3f hi %.3f'%(a.mean(),b.mean()))
# split half
odd=D[D.block%2==1].groupby('sub').apply(ols); ev=D[D.block%2==0].groupby('sub').apply(ols); print('split-half LR r %.2f'%np.corrcoef(odd,ev)[0,1])
do=D[D.block%2==1].groupby('sub').apply(lambda d:ols(d[d.hi==1])-ols(d[d.hi==0])); de=D[D.block%2==0].groupby('sub').apply(lambda d:ols(d[d.hi==1])-ols(d[d.hi==0])); print('split-half diff r %.2f'%np.corrcoef(do,de)[0,1])
kbl=allr[kb].mean(); ml=allr[~kb].mean(); print('LR kbd %.2f mouse %.2f p %.2f'%(kbl,ml,stats.ttest_ind(allr[kb],allr[~kb]).pvalue))
print('raw vs circ differ %.4f'%((D.upd-D.upd_c).abs()>0.01).mean())
D['f']=D.upd_c.abs()
print('median |upd| trials0-2 %.1f later %.1f'%(D.f[D.trial<=2].median(),D.f[D.trial>2].median()))
