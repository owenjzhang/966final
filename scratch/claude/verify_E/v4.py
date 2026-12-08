import sys; sys.path.insert(0,'shared')
from common import *
from scipy.stats import spearmanr,pearsonr,wilcoxon
import statsmodels.api as sm
T,B=load(); T['large']=(T.betwid.round()==120).astype(int)
M=pd.read_csv('verify_E/mine.csv').set_index('sub')
sp=lambda a,b: round(spearmanr(M[a],M[b])[0],3)
print('track-score',sp('track','score'),'pearson r2',pearsonr(M.track,M.score)[0]**2)
print('lr-track',sp('lr','track'),'nomove-track',sp('nomove','track'),'noise-track',sp('noise','track'))
print('lr-score',sp('lr','score'),'nomove-score',sp('nomove','score'),'stayhit-score',sp('stay_hit','score'),'lr0-score',sp('lr0','score'))
print('spt-track',sp('spt','track'))
for d in 'KM': m=M[M.dev==d]; print(d,spearmanr(m.spt,m.track)[0])
# MAD noise
mads={}
for s,g in T.groupby('sub'):
    u=g.dropna(subset=['upd_c']); X=np.c_[np.ones(len(u)),u.pe]; b=np.linalg.lstsq(X,u.upd_c.values,rcond=None)[0]; r=u.upd_c.values-X@b
    mads[s]=1.4826*np.median(np.abs(r-np.median(r)))
M['mad']=pd.Series(mads); print('mad-track',sp('mad','track'))
print('lr vs lr0 rho',sp('lr','lr0'))
# through-origin per regime
lo=[];hi=[]
for s,g in T.groupby('sub'):
    u=g.dropna(subset=['upd_c'])
    for h,L in [(0,lo),(1,hi)]:
        v=u[u.hi==h]; L.append((v.pe*v.upd_c).sum()/(v.pe**2).sum())
lo,hi=np.array(lo),np.array(hi); print('TO lo',lo.mean(),sem(lo),'hi',hi.mean(),sem(hi),'n lo>hi',(lo>hi).sum())
print('OLS lo',M.lr_lo.mean(),sem(M.lr_lo),'hi',M.lr_hi.mean(),sem(M.lr_hi),'n lo>hi',(M.lr_lo>M.lr_hi).sum())
# regression
M['kbd']=(M.dev=='K').astype(int)
P=['track','pl','wsens','kbd','spt']
Z=(M[P]-M[P].mean())/M[P].std()
X=sm.add_constant(Z); f=sm.OLS(M.score,X).fit(); print('R2',f.rsquared,'adj',f.rsquared_adj); print(f.params.round(2)); print(f.pvalues.round(3))
# LOO
pr=np.array([sm.OLS(M.score[M.index!=i],X[M.index!=i]).fit().predict(X[M.index==i]).values[0] for i in M.index])
print('LOO R2',1-((M.score-pr)**2).sum()/((M.score-M.score.mean())**2).sum())
# raw-unit coefficient of kbd
Xr=sm.add_constant(M[P]); fr=sm.OLS(M.score,Xr).fit(); print('kbd raw coef',fr.params.kbd,fr.pvalues.kbd)
print('VIF', [round(1/(1-sm.OLS(Z[c],sm.add_constant(Z.drop(columns=c))).fit().rsquared),2) for c in P])
# dominance
import itertools
def r2(S): 
    if not S: return 0
    return sm.OLS(M.score,sm.add_constant(Z[list(S)])).fit().rsquared
dom={}
for p in P:
    others=[q for q in P if q!=p]; vals=[]
    for k in range(len(others)+1):
        vals.append(np.mean([r2(set(S)|{p})-r2(set(S)) for S in itertools.combinations(others,k)]))
    dom[p]=np.mean(vals)
print('dominance',{k:round(v,3) for k,v in dom.items()}, 'sum',sum(dom.values()))
# kbd vs track/spt
print('device: track K/M',M.groupby('dev').track.mean().round(2).to_dict(),'spt',M.groupby('dev').spt.mean().round(2).to_dict())
M.to_csv('verify_E/mine.csv')
