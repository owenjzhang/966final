import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
S=pd.read_pickle('S.pkl'); T,B=load()
seqs={s:g for s,g in S.groupby('seq')}
def cov(k,s): C=np.diag(np.full(k,225+2*s*s)); i=np.arange(k-1); C[i,i+1]=C[i+1,i]=-s*s; return C
def llrf(k):
    Cl,Ch=cov(k,10),cov(k,30); il,ih=np.linalg.inv(Cl),np.linalg.inv(Ch)
    c=0.5*(np.linalg.slogdet(Cl)[1]-np.linalg.slogdet(Ch)[1])
    return lambda X: c-0.5*np.einsum('ni,ij,nj->n',X,ih,X)+0.5*np.einsum('ni,ij,nj->n',X,il,X)
rng=np.random.default_rng(0)
for k in [1,3,5,10,20]:
    f=llrf(k); out=[]
    for s in [10,30]:
        X=rng.multivariate_normal(np.zeros(k),cov(k,s),20000); out.append(f(X))
    y=np.r_[np.zeros(20000),np.ones(20000)]; sc=np.r_[out[0],out[1]]
    ba=0.5*((out[0]<0).mean()+(out[1]>0).mean())
    # realised windows within one regime (all sliding windows)
    Xs=[];ys=[]
    for g in seqs.values():
        o=g.obs.values; hh=g.hi.values; d=cdiff(o[1:],o[:-1])
        for t in range(k,100):  # changes d[t-k..t-1] use obs t-k..t
            if np.all(hh[t-k:t+1]==hh[t]): Xs.append(d[t-k:t]); ys.append(hh[t])
    Xs=np.array(Xs); ys=np.array(ys); sr=f(Xs)
    bar=0.5*((sr[ys==0]<0).mean()+(sr[ys==1]>0).mean())
    print(k,'theory AUC',round(roc_auc_score(y,sc),4),'BA',round(ba,3),'| real n',len(ys),'AUC',round(roc_auc_score(ys,sr),4),'BA',round(bar,3))
# trailing classifier across switches
for k in [5,10]:
    f=llrf(k)
    for incl in [True,False]:
        rows=[]
        for g in seqs.values():
            o=g.obs.values; hh=g.hi.values; d=cdiff(o[1:],o[:-1])
            last=0
            for t in range(1,100):
                if hh[t]!=hh[t-1]: last=t
                # incl: changes ending at obs t ; else ending at obs t-1
                e=t if incl else t-1
                if e-k<0: continue
                x=d[e-k:e]; rows.append((t,t-last,hh[t],(f(x[None])[0]>0)==hh[t], last>0))
        R=pd.DataFrame(rows,columns=['t','since','hi','ok','hasprev'])
        sw=R[R.hasprev]
        print('k',k,'incl obs[t]' if incl else 'predictive','acc since 0..6',np.round(sw.groupby('since').ok.mean().loc[0:6].values,2),'trial>=20 acc',round(R[R.t>=20].ok.mean(),3),'overall',round(R.ok.mean(),3))
