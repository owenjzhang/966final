import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
g=T.groupby(['sub','block']); T['nl']=g.large.shift(-1); T['sw']=(T.nl!=T.large).astype(float); T.loc[T.nl.isna(),'sw']=np.nan
spb=T.groupby('sub').sw.sum()/15; rare=spb<4
T['run']=g.hsd_switch.cumsum()
rows=[]
for (s,b),q in T.groupby(['sub','block']):
    h=q.hi.values; L=q.large.values; run=q.run.values
    for t in np.where(q.hsd_switch.values==1)[0]:
        d='up' if h[t]==1 else 'down'
        for k in range(-3,16):
            i=t+k
            if i<0 or i>99: continue
            if run[i] not in (run[t]-1,run[t]): continue
            rows.append((s,d,k,L[i]))
E=pd.DataFrame(rows,columns=['sub','dir','k','L'])
print('events',E[E.k==0].groupby('dir').size().to_dict())
C_=E.groupby(['sub','dir','k']).L.mean().unstack()
def ht(c):
    base=c.loc[-3:0].mean(); pl=c.loc[8:15].mean(); 
    if abs(pl-base)<=0.1: return np.nan
    half=(base+pl)/2; ks=np.arange(0,16); v=c.loc[0:15].values
    sgn=np.sign(pl-base)
    for j in range(len(ks)):
        if sgn*(v[j]-half)>=0:
            if j==0: return 0.0
            return ks[j-1]+(half-v[j-1])/(v[j]-v[j-1])
    return np.nan
H={}
for (s,d),c in C_.iterrows(): H[(s,d)]=ht(c)
H=pd.Series(H).unstack(); Hb=H.dropna()
print('n both',len(Hb),'regular among',rare[Hb.index].sum(),'rare')
print('up %.2f±%.2f down %.2f±%.2f nfaster %d wilcoxon %.1e'%(Hb.up.mean(),sem(Hb.up.values),Hb.down.mean(),sem(Hb.down.values),(Hb.up<Hb.down).sum(),stats.wilcoxon(Hb.up,Hb.down).pvalue))
# one beam effect: k=1 minus k=0, per participant (all 30? regular?)
for nm,m in [('all',slice(None)),]:
    for d in ['up','down']:
        x=(C_.xs(d,level=1)[1]-C_.xs(d,level=1)[0]); print(d,'k1-k0 all %.3f±%.3f p %.3f'%(x.mean(),sem(x.values),stats.ttest_1samp(x,0).pvalue))
        xr=x[~rare]; print(d,'k1-k0 regular %.3f±%.3f p %.3f'%(xr.mean(),sem(xr.values),stats.ttest_1samp(xr,0).pvalue))
# group mean curve crossing
m=C_.groupby(level=1).mean(); print(m.round(3))
# regular, beams since regime started
T['pos']=T.groupby(['sub','block','run']).cumcount()
R=T[T['sub'].map(~rare)&(T.run>0)]
for a,b_ in [(5,9),(10,19),(20,39)]:
    q=R[(R.hi==0)&(R.pos>=a)&(R.pos<=b_)]; print('low run pos',a,b_,'%.2f'%q.groupby('sub').large.mean().mean())
q=R[(R.hi==1)&(R.pos>=5)]; print('high plateau %.2f'%q.groupby('sub').large.mean().mean())
