import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
T,B=load(); PY=np.load('py_0.5.npy'); R=pd.read_csv('io_0.5.csv'); g=np.arange(720)*0.5
T=T.merge(R[['seq','trial','loc','large']].rename(columns={'loc':'iol','large':'iow'}),on=['seq','trial']).sort_values(['sub','block','trial'])
def P(L,seq,tr,hw):
  d=np.abs(cdiff(g[None,:],np.asarray(L)[:,None])); return (PY[seq,tr]*(d<=hw)).sum(1)
Ps=P(T.betloc.values,T.seq.values,T.trial.values,30); Pl=P(T.betloc.values,T.seq.values,T.trial.values,60)
bw=(15*Pl-10)>(20*Ps-10)
def pts(L,lg):
  e=np.abs(cdiff(T.obs.values,L)); return np.where(lg,np.where(e<=60,5,-10),np.where(e<=30,10,-10))
def bs(p): return pd.Series(p,index=T.index).groupby([T['sub'],T.block]).sum().groupby('sub').mean()+110
hh=bs(T.points.values); hb=bs(pts(T.betloc.values,bw)); ii=bs(pts(T.iol.values,T.iow.values==1))
ih=bs(pts(T.iol.values,T.large.values==1)); hi_=bs(pts(T.betloc.values,T.iow.values==1))
m=lambda x:'%.1f±%.1f'%(x.mean(),sem(x))
print('human',m(hh),'bestw',m(hb),'IO',m(ii),'IOloc+humW',m(ih),'humLoc+IOw',m(hi_))
print('seq: width',m(hb-hh),'loc',m(ii-hb),'all help',((hb-hh)>0).sum(),((ii-hb)>0).sum())
print('locfirst: loc',m(ih-hh),'width',m(ii-ih)); print('widthfirst: width',m(hi_-hh),'loc',m(ii-hi_))
inter=(ii-ih)-(hi_-hh); print('interaction',m(inter),'shapley loc',m(((ih-hh)+(ii-hi_))/2),'width',m(((ii-ih)+(hi_-hh))/2))
print('total',m(ii-hh))
# own-error width
for h in [0,1]:
  d=T[T.hi==h]; e=np.abs(d.pe)
  a=d.assign(s=np.where(e<=30,10,-10),l=np.where(e<=60,5,-10)).groupby('sub')[['s','l']].mean()
  print('regime',h,'large better for',(a.l>a.s).sum(),'mean diff',(a.l-a.s).mean(), 'P60',(e<=60).groupby(d['sub']).mean().mean(),'P30',(e<=30).groupby(d['sub']).mean().mean(),'use large',d.groupby('sub').large.mean().mean(), '<20%',(d.groupby('sub').large.mean()<.2).sum())
lo=T[T.hi==0]; print('rms pe low (pooled, per-sub)',np.sqrt((lo.pe**2).mean()),lo.groupby('sub').pe.apply(lambda x:np.sqrt((x**2).mean())).mean(),'bestw large frac low',bw[T.hi.values==0].mean(),'human trk mean t1-99',np.abs(T[T.trial>0].err_mean).mean())
# hindsight best constant width per regime per sub
gain=[]
for s,d in T.groupby('sub'):
  tot=0
  for h in [0,1]:
    x=d[d.hi==h]; e=np.abs(x.pe); tot+=max(np.where(e<=30,10,-10).sum(),np.where(e<=60,5,-10).sum())
  gain.append(tot/15-(d.points.sum()/15))
gain=np.array(gain); print('hindsight const width gain',gain.mean(),(gain>0).sum())
