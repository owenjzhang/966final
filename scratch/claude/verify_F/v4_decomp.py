import sys; sys.path.insert(0, '../shared')
from common import *
d=np.load('arr.npz'); L,E,U,W,bs,bsub,pairs=d['L'],d['E'],d['U'],d['W'].astype(float),d['bs'],d['bsub'],d['pairs']
def decomp(X,name):
    X=X.copy()
    tot=np.nanvar(X)
    gm=np.nanmean(X)
    pm=np.array([np.nanmean(X[bsub==s]) for s in range(30)])
    bm=np.nanmean(X,1)
    n=(~np.isnan(X)).sum(1)
    sp=np.sum(n*(pm[bsub]-gm)**2)/n.sum()
    sb=np.sum(n*(bm-pm[bsub])**2)/n.sum()
    R=X-bm[:,None]; sw=np.nanmean(R**2)
    # stimulus-locked: mean cross-product over same-seq pairs of within-block residuals
    cp=[];vv=[]
    for a,b in pairs:
        m=~np.isnan(R[a])&~np.isnan(R[b]); cp.append(np.mean(R[a][m]*R[b][m]))
    icc=np.mean(cp)/sw
    # alt: average of per-pair correlation
    print(name,'tot %.3f part %.3f block %.3f within %.3f  icc %.3f stim %.3f idio %.3f'%(tot,sp/tot,sb/tot,sw/tot,icc,icc*sw/tot,(1-icc)*sw/tot))
    # ICC of block means across viewers (centred on participant mean)
    c=bm-pm[bsub]; x=c[pairs[:,0]]; y=c[pairs[:,1]]
    print('   block-mean ICC (pair cov/var) %.3f  corr %.3f'%(np.mean(x*y)/np.mean(c**2), np.corrcoef(np.r_[x,y],np.r_[y,x])[0,1]))
decomp(W[:,1:],'width'); decomp(U[:,1:],'upd'); decomp(E[:,1:],'err')
