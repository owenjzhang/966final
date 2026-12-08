import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
from scipy.optimize import minimize_scalar
import statsmodels.api as sm
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
T['mv']=(T.upd_c.abs()>=1.5).astype(float); T.loc[T.upd_c.isna(),'mv']=np.nan
g=T.groupby(['sub','block'])
T['pmv']=g.mv.shift(); T['x']=cdiff(g.obs.shift(),T.betloc)
d=T.dropna(subset=['upd_c','pmv','x'])
def fit(dd):
    r=[]
    for s,q in dd.groupby('sub'): r.append(np.linalg.lstsq(np.c_[q.pe,q.x],q.upd_c,rcond=None)[0][1])
    return np.array(r)
for pm in [1,0]:
    r=fit(d[d.pmv==pm]); print('data prevmove',pm,'b %.3f±%.3f'%(r.mean(),sem(r)))
dd=d[d.pmv==0]; print('sd of x after nomove %.1f, after move %.1f'%(dd.x.std(),d[d.pmv==1].x.std()))
# P(move) logistic in log(|pe|+1)
P={}
for s,q in T.dropna(subset=['mv']).groupby('sub'):
    r=sm.Logit(q.mv,sm.add_constant(np.log(q.pe.abs()+1))).fit(disp=0); P[s]=r.params.values
rng=np.random.default_rng(1)
def sim(hidden,a=0.55,mode='intended'):
    out=[]
    for (s,b),q in T.groupby(['sub','block']):
        b0,b1=P[s]; o=q.obs.values; p=np.zeros(100); p[0]=q.betloc.values[0]; bel=p[0]; m=np.full(100,np.nan)
        for t in range(99):
            pe=cdiff(o[t],p[t])
            if hidden: bel=(bel+a*cdiff(o[t],bel))%360; inten=cdiff(bel,p[t])
            else: inten=a*pe
            z=abs(pe) if mode=='pe' else abs(inten)/a
            m[t]=rng.random()<1/(1+np.exp(-(b0+b1*np.log(z+1))))
            p[t+1]=(p[t]+inten)%360 if m[t] else p[t]
        up=np.r_[cdiff(p[1:],p[:-1]),np.nan]
        out.append(pd.DataFrame(dict(sub=s,block=b,pe=cdiff(o,p),upd_c=up,mv=m,obs=o,betloc=p)))
    S=pd.concat(out); gg=S.groupby(['sub','block']); S['pmv']=gg.mv.shift(); S['x']=cdiff(gg.obs.shift(),S.betloc)
    return S.dropna(subset=['upd_c','pmv','x'])
for hid in [True,False]:
  for mode in ['intended','pe']:
    S=sim(hid,mode=mode)
    print('hidden' if hid else 'paddle=belief',mode,'nomove %.3f'%(1-S.mv.mean()),' '.join('pm%d b %.3f'%(pm,fit(S[S.pmv==pm]).mean()) for pm in [1,0]))
