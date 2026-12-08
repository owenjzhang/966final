import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
from scipy.optimize import minimize_scalar
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
K=8; res={'all':[],'lo':[],'hi':[]}
for (s,b),q in T.groupby(['sub','block']):
    o=q.obs.values; p=q.betloc.values; h=q.hi.values
    for t in range(K-1,99):
        ref=p[t-K+1]; y=cdiff(p[t+1],ref); x=cdiff(o[t-K+1:t+1][::-1],ref)
        if abs(y)>=150 or np.abs(x).max()>=150: continue
        hh=h[t-K+1:t+1]
        res['all'].append((s,y,*x))
        if hh.max()==0: res['lo'].append((s,y,*x))
        if hh.min()==1: res['hi'].append((s,y,*x))
for k,v in res.items():
    D=pd.DataFrame(v); W=[];A=[];R=[]
    for s,q in D.groupby(0):
        X=q.iloc[:,2:].values; y=q[1].values; w=np.linalg.lstsq(X,y,rcond=None)[0]; W.append(w)
        f=lambda a:((y-X@(a*(1-a)**np.arange(K)))**2).sum(); a=minimize_scalar(f,bounds=(0.01,1),method='bounded').x; A.append(a)
        ss=((y-y.mean())**2).sum(); R.append((1-((y-X@w)**2).sum()/ss,1-f(a)/ss))
    W=np.array(W); print(k,np.round(W.mean(0),3),'alpha %.3f R2 free %.3f exp %.3f'%(np.mean(A),*np.mean(R,0)))
# prev pe/upd regressions
g=T.groupby(['sub','block']); T['pu']=g.upd_c.shift()
d=T.dropna(subset=['upd_c','prev_pe','pu'])
for spec in [['pe','prev_pe'],['pe','pu'],['pe','prev_pe','pu']]:
    W=np.array([np.linalg.lstsq(q[spec].values,q.upd_c.values,rcond=None)[0] for s,q in d.groupby('sub')])
    print(spec,np.round(W.mean(0),3),np.round(sem(W),3))
d2=d[d.pe.abs()<90].copy(); d2['pl']=d2.pe*(1-d2.hi); d2['ph']=d2.pe*d2.hi; d2['c']=1.0
cols=['pl','ph','hi','pu','prev_pe']
W=np.array([np.linalg.lstsq(q[cols].values.astype(float),q.upd_c.values,rcond=None)[0] for s,q in d2.groupby('sub')])
print('s08 spec',dict(zip(cols,np.round(W.mean(0),3))),'prevpe sem %.3f npos %d'%(sem(W[:,4]),(W[:,4]>0).sum()))
W=np.array([np.linalg.lstsq(q[['pe','prev_pe']].values,q.upd_c.values,rcond=None)[0] for s,q in d2.groupby('sub')]); print('|pe|<90 pe+prevpe',W.mean(0).round(3))
W=np.array([np.linalg.lstsq(q[['pe','prev_pe','pu']].values,q.upd_c.values,rcond=None)[0] for s,q in d2.groupby('sub')]); print('|pe|<90 pe+prevpe+pu',W.mean(0).round(3),sem(W).round(3))
