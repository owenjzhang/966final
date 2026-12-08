import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import itertools
T, B = load()
print('seq viewers', B.groupby('seq').size().describe())
nv = B.groupby('seq').size()
print('min/max/median/mean', nv.min(), nv.max(), nv.median(), nv.mean())
print('top', nv.sort_values().tail(3))
# stimulus identity
g = T.groupby(['seq','trial'])
print('obs nunique max', g.obs.nunique().max(), g.hmean.nunique().max(), g.hsd.nunique().max())
print('trial0 paddle at 0:', ((T.trial==0)&(T.betloc==0)).sum())
# arrays per block
T = T.sort_values(['sub','block','trial'])
blocks = B[['sub','block','seq']].values
idx = {(s,b):i for i,(s,b,q) in enumerate(blocks)}
L = T.betloc.values.reshape(450,100); E = T.err_mean.values.reshape(450,100)
U = T.upd_c.values.reshape(450,100); P = T.pe.values.reshape(450,100); W = T.large.values.reshape(450,100)
HI = T.hi.values.reshape(450,100)
bs = T.groupby(['sub','block']).seq.first().values; bsub = T.groupby(['sub','block'])['sub'].first().values
assert (bs==B.sort_values(['sub','block']).seq.values).all()
pairs=[]
for q in range(100):
    ii=np.where(bs==q)[0]
    for a,b in itertools.combinations(ii,2): pairs.append((a,b))
pairs=np.array(pairs); print('npairs', len(pairs), 'same-sub pairs', (bsub[pairs[:,0]]==bsub[pairs[:,1]]).sum())
rng=np.random.default_rng(1); dp=[]
while len(dp)<4000:
    a,b=rng.integers(0,450,2)
    if bsub[a]!=bsub[b] and bs[a]!=bs[b]: dp.append((a,b))
dp=np.array(dp)
sl=slice(1,99)  # trials 1..98 for update (upd at 99 NaN); for loc use 1..99
def stats(pp):
    out=[]
    for a,b in pp:
        d=np.abs(cdiff(L[a,1:],L[b,1:]))
        r_e=np.corrcoef(E[a,1:],E[b,1:])[0,1]
        m=~np.isnan(U[a,1:])&~np.isnan(U[b,1:])
        r_u=np.corrcoef(U[a,1:][m],U[b,1:][m])[0,1]
        r_p=np.corrcoef(P[a,1:],P[b,1:])[0,1]
        agree=(W[a,1:]==W[b,1:]).mean()
        out.append((a,b,np.median(d),(d<=30).mean(),r_e,r_u,r_p,agree))
    return pd.DataFrame(out,columns=['a','b','md','w30','re','ru','rp','agree'])
S=stats(pairs); D=stats(dp)
dsame=np.concatenate([np.abs(cdiff(L[a,1:],L[b,1:])) for a,b in pairs]); ddiff=np.concatenate([np.abs(cdiff(L[a,1:],L[b,1:])) for a,b in dp])
print('pooled median dist same %.1f diff %.1f; within30 same %.3f'%(np.median(dsame),np.median(ddiff),(dsame<=30).mean()))
def persub(S,col):
    rows=[]
    for s in range(30):
        m=(bsub[S.a]==s)|(bsub[S.b]==s)
        rows.append(S.loc[m,col].mean())
    rows=np.array(rows); return rows.mean(), sem(rows), S[col].mean()
for col in ['re','ru','rp','agree']:
    print(col,'same persub mean %.3f sem %.3f pooled-pair %.3f'%persub(S,col),' diff %.3f'%D[col].mean())
# Fisher-z alt
print('fisher-z mean ru', np.tanh(np.arctanh(S.ru).mean()), 're', np.tanh(np.arctanh(S.re).mean()))
# cluster-robust-ish: bootstrap over sequences
bo=[]
seqs=bs[pairs[:,0]]
for i in range(1000):
    qs=rng.choice(100,100)
    sel=np.concatenate([np.where(seqs==q)[0] for q in qs])
    bo.append(S.ru.values[sel].mean())
print('seq-bootstrap SE ru', np.std(bo))
bo=[]
for i in range(1000):
    ss=rng.choice(30,30)
    # participant bootstrap of persub means
    pass
# kappa
def kappa(a,b):
    po=(a==b).mean(); pa=a.mean(); pb=b.mean(); pe=pa*pb+(1-pa)*(1-pb)
    return (po-pe)/(1-pe) if pe<1 else 0.0
S['k']=[kappa(W[a,1:],W[b,1:]) for a,b in zip(S.a,S.b)]
print('kappa persub mean %.3f sem %.3f pooled %.3f'%persub(S,'k'))
# base-rate null: per participant base rates (participant level, all blocks?) 
pr=np.array([W[bsub==s][:,1:].mean() for s in range(30)])
nullag=[pr[bsub[a]]*pr[bsub[b]]+(1-pr[bsub[a]])*(1-pr[bsub[b]]) for a,b in pairs]
S['null']=nullag; print('base-rate null persub %.3f'%persub(S,'null')[0])
# block base rates null
pb=W[:,1:].mean(1); S['nullb']=[pb[a]*pb[b]+(1-pb[a])*(1-pb[b]) for a,b in pairs]; print('block-base-rate null %.3f'%persub(S,'nullb')[0])
# agreement with regime
ag=[];kk=[]
for s in range(30):
    m=bsub==s; ag.append((W[m][:,1:]==HI[m][:,1:]).mean()); kk.append(kappa(W[m][:,1:].ravel(),HI[m][:,1:].ravel()))
print('regime agreement %.3f kappa %.3f'%(np.mean(ag),np.mean(kk)))
# include trial 0
r0=[];r1=[]
for a,b in pairs:
    r0.append(np.corrcoef(E[a],E[b])[0,1]); m=~np.isnan(U[a])
    r1.append(np.corrcoef(U[a][m],U[b][m])[0,1])
print('incl trial0 re %.3f ru %.3f'%(np.mean(r0),np.mean(r1)))
# excluding first 5 trials
r0=[];r1=[]
for a,b in pairs:
    r0.append(np.corrcoef(E[a,5:],E[b,5:])[0,1]); 
    r1.append(np.corrcoef(U[a,5:99],U[b,5:99])[0,1])
print('trials5+ re %.3f ru %.3f'%(np.mean(r0),np.mean(r1)))
# fraction blocks single width
print('blocks one width (trials1-99)', np.mean(W[:,1:].std(1)==0))
np.savez('/Users/owenjz/Workspace/Docs/966/final/scratch/claude/verify_F/arr.npz',L=L,E=E,U=U,P=P,W=W,HI=HI,bs=bs,bsub=bsub,pairs=pairs)
