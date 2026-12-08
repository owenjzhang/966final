import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
g=T.groupby(['sub','block']); T['nl']=g.large.shift(-1)
D=T[T.upd_c.notna()].copy(); D['ap']=D.pe.abs(); D['r']=D.upd_c/D.pe; D['mv']=(D.upd_c.abs()>=0.01).astype(float)
# RD small paddle edge
S=D[(D.large==0)&((D.ap-30).abs()<=10)].copy(); S['x']=S.ap-30; S['miss']=(S.ap>30).astype(float)
J={'r':[],'mv':[],'nl':[]}; n=[]
for s,q in S.groupby('sub'):
    n.append(len(q))
    for y in J:
        qq=q.dropna(subset=[y]); X=np.c_[np.ones(len(qq)),qq.x,qq.miss]
        J[y].append(np.linalg.lstsq(X,qq[y].values,rcond=None)[0][2])
print('RD median n %d'%np.median(n))
for y,v in J.items(): v=np.array(v); print(y,'jump %.3f±%.3f'%(v.mean(),sem(v)))
# P(switch) smooth with |pe| on small paddle all participants
print('P(L next|small) by |pe| 2.5 bins 20-40:',S.groupby(['sub',pd.cut(S.ap,np.arange(20,40.1,2.5))]).nl.mean().unstack().mean().round(3).values)
print('P(move|small) by bins:',S.groupby(['sub',pd.cut(S.ap,np.arange(20,40.1,2.5))]).mv.mean().unstack().mean().round(3).values)
# overshoot / wrong-way
D['over']=(np.sign(D.upd_c)==np.sign(D.pe))&(D.upd_c.abs()>D.ap+0.5)
D['wrong']=(np.sign(D.upd_c)==-np.sign(D.pe))&(D.upd_c.abs()>=1)
kb=T.groupby('sub').on_grid.mean()>0.5
pp=D.groupby('sub')[['over','wrong']].mean(); print('overshoot %.3f range %.3f-%.3f wrong %.3f'%(pp.over.mean(),pp.over.min(),pp.over.max(),pp.wrong.mean()), 'pooled',D.over.mean().round(3))
print('mouse over %.3f kbd %.3f'%(pp.over[~kb].mean(),pp.over[kb].mean()))
for lo,hi in [(0,5),(60,180)]:
    q=D[(D.ap>lo)&(D.ap<=hi)]; a=q.groupby('sub')[['over','wrong','mv']].mean().mean(); print('band',lo,hi,a.round(3).to_dict(), 'wrong/moves %.2f'%(a.wrong/a.mv))
# within 10% of beam after miss
q=D[(D.hit==0)&(D.ap>15)&(D.ap<90)]; print('after miss median ratio %.2f, within10%% %.3f'%(q.r.median(),((q.r-1).abs()<0.1).mean()))
# first update
F=D[D.trial==0]; f=F.groupby('sub').r.median(); print('first update median ratio %.2f±%.2f'%(f.mean(),sem(f.values)))
fo=F.groupby('sub').apply(lambda d:(d.upd_c*d.pe).sum()/(d.pe**2).sum()); print('first update OLS %.2f'%fo.mean())
print('first upd lands on beam(|r-1|<0.1) %.3f, within 3deg %.3f'%(((F.r-1).abs()<0.1).mean(),((F.pe-F.upd_c).abs()<3).mean()))
print('trial0 paddle at 0: %.3f'%((T[T.trial==0].betloc_raw==0).mean()), (T[T.trial==0].betloc.abs()<0.01).mean())
mvd=D[D.mv==1]; print('P(upd>0|moved) %.3f±%.3f'%(mvd.groupby('sub').apply(lambda d:(d.upd_c>0).mean()).mean(),sem(mvd.groupby('sub').apply(lambda d:(d.upd_c>0).mean()).values)))
print('no-move rate (eps .01) %.3f'%(1-D.groupby('sub').mv.mean().mean()))
# no-move clustering: residual after logistic on regime,|pe|; lag-1 autocorr minus perm
import statsmodels.api as sm
ex=[]
rng=np.random.default_rng(0)
for s,q in D.groupby('sub'):
    q=q.copy(); X=sm.add_constant(np.c_[q.hi,np.log(q.ap+1),np.log(q.ap+1)**2])
    p=sm.Logit(1-q.mv,X).fit(disp=0).predict(X); q['res']=(1-q.mv)-p
    def l1(qq):
        a=[];b=[]
        for bl,r in qq.groupby('block'): v=r.res.values; a+=list(v[:-1]); b+=list(v[1:])
        return np.corrcoef(a,b)[0,1]
    obs=l1(q); perm=[]
    for k in range(20):
        qq=q.copy(); qq['res']=qq.groupby('block').res.transform(lambda v:rng.permutation(v.values)); perm.append(l1(qq))
    ex.append(obs-np.mean(perm))
ex=np.array(ex); print('no-move clustering excess %.3f±%.3f npos %d'%(ex.mean(),sem(ex),(ex>0).sum()))
