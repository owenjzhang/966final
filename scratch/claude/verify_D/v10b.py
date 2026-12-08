import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
T,B=load(); G=pd.read_csv('G.csv',index_col=0)
kb=G.index[G.kbd==1]; 
T['k']=T['sub'].isin(kb)
z=T.dropna(subset=['upd'])
q=z[z.k & (z.upd!=0)]; i=q.upd.abs().idxmax(); print('kbd max |upd| raw', q.upd.abs().max(), q.loc[i,'sub'], q.upd.abs().max()/1.5)
q2=z[z.k & (z.upd.abs()>360)]; print(q2[['sub','block','trial','upd','upd_c']])
print('mouse on_grid mean', T[~T.k].on_grid.mean(), T[~T.k].groupby('sub').on_grid.mean().round(3).tolist())
t0=T[T.trial==0]; print('t0 |raw|<1e-6', (t0.betloc_raw.abs()<1e-6).sum(), '==0', (t0.betloc_raw==0).sum(), 'betloc==0 or 360', ((t0.betloc%360)<1e-6).sum(), 'betloc col==0',(t0.betloc==0).sum(), (t0.betloc.abs()<1e-6).sum(), (cdiff(t0.betloc,0)==0).sum())
print(t0[(t0.betloc_raw.abs()<1e-6)&(t0.betloc_raw!=0)][['sub','block','betloc_raw']])
print(t0[(t0.betloc_raw.abs()<1)&(t0.betloc_raw!=0)][['sub','block','betloc_raw','betloc']])
# sign changes variants
n=0; med=[]; n2=0; m2=[]
for (s,b),g in T.groupby(['sub','block']):
    x=g.betloc_raw.values; sg=np.sign(x)
    # ignoring zeros: carry last nonzero sign
    for t in range(99):
        if sg[t]*sg[t+1]<0: n+=1; med.append(abs(x[t+1]))
    nz=x[x!=0]; s2=np.sign(nz); idx=np.where(s2[1:]*s2[:-1]<0)[0]; n2+=len(idx); m2+=list(np.abs(nz[idx+1]))+[]
print('sign changes strict', n, np.median(med), 'skipping zeros', n2, np.median(m2))
E=load_events(); subs=pd.read_csv('/Users/owenjz/Workspace/Docs/966/final/data/random-walk-env/subjects.csv').sub_id
s1={}
for i,s in enumerate(subs):
    st=sorted(E[s]['startBlock']); fi=sorted(E[s]['finishBlock'])
    s1[i]=(fi[-1][0]-st[0][0])/1000/1500
s1=pd.Series(s1); from scipy import stats
print('blocks0-14 span/1500 k', s1[kb].mean(), 'm', s1[~s1.index.isin(kb)].mean(), stats.ttest_ind(s1[kb],s1[~s1.index.isin(kb)],equal_var=False).pvalue, stats.mannwhitneyu(s1[kb],s1[~s1.index.isin(kb)]).pvalue)
