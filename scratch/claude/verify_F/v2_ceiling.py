import sys; sys.path.insert(0, '../shared')
from common import *
d=np.load('arr.npz'); L,E,U,W,bs,bsub=d['L'],d['E'],d['U'],d['W'],d['bs'],d['bsub']
T,B=load(); T=T.sort_values(['sub','block','trial']); HM=T.hmean.values.reshape(450,100)
nv=np.bincount(bs,minlength=100); big=np.where(nv>=7)[0]
print('seqs>=7:',len(big),'blocks',nv[big].sum(),'subs',len(set(bsub[np.isin(bs,big)])))
def cmean(a): # a: (k,T) degrees
    r=np.deg2rad(a); return np.rad2deg(np.arctan2(np.sin(r).mean(0),np.cos(r).mean(0)))%360
rng=np.random.default_rng(0)
def run(seqset, kmax=6, nsub=30):
    rows=[]
    for q in seqset:
        ii=np.where(bs==q)[0]
        for i in ii:
            oth=[j for j in ii if j!=i]
            for k in range(1,kmax+1):
                if k>len(oth): break
                for rep in range(nsub):
                    S=rng.choice(oth,k,replace=False)
                    cl=cmean(L[S][:,1:]); ce=cdiff(cl,HM[i,1:]); cu=np.nanmean(U[S][:,1:99],0); cw=(W[S][:,1:].mean(0)>0.5).astype(float); tie=W[S][:,1:].mean(0)==0.5
                    se=np.mean(cdiff(L[i,1:],cl)**2)
                    u=U[i,1:99]; r=np.corrcoef(u,cu)[0,1]
                    r2u=1-np.mean((u-cu)**2)/np.var(u)
                    e=E[i,1:]; re=np.corrcoef(e,ce)[0,1]; r2e=1-np.mean((e-ce)**2)/np.var(e)
                    acc=np.mean(np.where(tie,0.5,(cw==W[i,1:])))
                    rows.append((bsub[i],i,q,k,se,r**2,r2u,re**2,r2e,acc))
    return pd.DataFrame(rows,columns=['sub','blk','seq','k','se','c2u','r2u','c2e','r2e','acc'])
R=run(big)
# average per block then per sub
pb=R.groupby(['sub','blk','k']).mean(numeric_only=True).reset_index()
ps=pb.groupby(['sub','k']).mean(numeric_only=True).reset_index()
print('n subs per k',ps.groupby('k').size().values)
g=ps.groupby('k').mean(numeric_only=True)
g['rmse_sub']=ps.assign(r=np.sqrt(ps.se)).groupby('k').r.mean()
g['rmse_pool']=np.sqrt(pb.groupby('k').se.mean())
print(g[['rmse_sub','rmse_pool','c2u','r2u','c2e','r2e','acc']].round(3))
r1=0.509
for k in [1,6]: print('SB',k, r1*k*r1/(1+(k-1)*r1))
# a+b/k fit on rmse^2
ks=g.index.values; y=(g.rmse_sub**2).values
A=np.vstack([np.ones_like(ks),1/ks]).T; a,b=np.linalg.lstsq(A,y,rcond=None)[0]; print('a+b/k loc', np.sqrt(a))
y=g.se.values; a,b=np.linalg.lstsq(A,y,rcond=None)[0]; print('a+b/k loc mse-mean', np.sqrt(a))
for c in ['r2u','r2e']:
    # MSE normalized: 1-R2 = a' + b'/k
    y=1-g[c].values; a,b=np.linalg.lstsq(A,y,rcond=None)[0]; print('limit',c,1-a)
R.to_pickle('ceil.pkl')
