import sys; sys.path.insert(0,'shared')
from common import *
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
T,B=load(); T['large']=(T.betwid.round()==120).astype(int)
M=pd.read_csv('verify_E/mine.csv').set_index('sub')
ex={}
for s,g in T.groupby('sub'):
    d=g.dropna(subset=['prev_hit'])
    lam=d[d.prev_hit==0].large.mean()-d[d.prev_hit==1].large.mean()
    u=g.dropna(subset=['upd_c']); big=u[u.pe.abs()>10]; ratio=big.upd_c/big.pe
    mv=u[u.upd_c.abs()>=0.01]
    ex[s]=dict(lam=lam,full=((ratio>=0.9)&(ratio<=1.1)).mean(),wrong=(ratio<-0.1).mean(),medmv=mv.upd_c.abs().median())
M=M.join(pd.DataFrame(ex).T)
V=['pl','wsens','sw','lam','track','noise','lr','lrdiff','nomove','full','over','wrong','medmv','spt']
Z=(M[V]-M[V].mean())/M[V].std(ddof=0)
U,S,Vt=np.linalg.svd(Z.values,full_matrices=False); ve=S**2/(S**2).sum()
print('VE',ve[:5].round(3))
rng=np.random.default_rng(1); nl=[]
for _ in range(1000):
    Zp=np.column_stack([rng.permutation(Z[c].values) for c in V]); s=np.linalg.svd(Zp,compute_uv=False); nl.append(s**2/(s**2).sum())
print('null95',np.percentile(nl,95,axis=0)[:4].round(3))
sc=U*S
for k in range(3):
    load=pd.Series(Vt[k],index=V); sgn={0:np.sign(load.track),1:np.sign(load.lr),2:np.sign(load.nomove)}[k]
    load*=sgn; pc=sc[:,k]*sgn
    o=np.argsort(pc)
    print(f'PC{k+1}',load.round(2).sort_values().to_dict()); print(' top',M.index[o[::-1][:3]].tolist(),'bottom',M.index[o[:3]].tolist(),'rho score',round(spearmanr(pc,M.score)[0],2))
X3=sc[:,:3]; cov=np.cov(X3.T)
for k in range(2,6):
    sil=silhouette_score(X3,KMeans(k,n_init=20,random_state=0).fit_predict(X3))
    ns=[]
    for i in range(200):
        Xn=rng.multivariate_normal(np.zeros(3),cov,30); ns.append(silhouette_score(Xn,KMeans(k,n_init=10,random_state=0).fit_predict(Xn)))
    print(k,round(sil,3),'null mean',round(np.mean(ns),3),'p',np.mean(np.array(ns)>=sil))
# P4 profile
g=T[T['sub']==4].dropna(subset=['upd_c']); mv=g[g.upd_c.abs()>=0.01]
print('P4 nomove',M.loc[4,'nomove'],'hit',M.loc[4,'stay_hit'],'med jump',mv.upd_c.abs().median())
print('P11 nomove',M.loc[11,'nomove'])
print('nomove range',M.nomove.min(),M.nomove.max(),'pl range',M.pl.min(),M.pl.max())
M.to_csv('verify_E/mine.csv')
