import sys; sys.path.insert(0,'shared')
from common import *
from scipy.stats import spearmanr,wilcoxon
T,B=load(); T['large']=(T.betwid.round()==120).astype(int)
M=pd.read_csv('verify_E/mine.csv').set_index('sub')
pb=T.groupby(['sub','block']).large.mean().unstack()
for s in [13,10,15]: print(s,pb.loc[s].round(2).tolist())
# switches per block
swb=T.sort_values(['sub','block','trial']).groupby(['sub','block']).large.apply(lambda x:(np.diff(x.values)!=0).sum()).groupby('sub').mean()
print('rare <=2.3/block',(swb<=2.3).sum(),'per100 <=2.3',(M.sw<=2.3).sum(), 'per100 <= 2.3*100/99',(M.sw<=2.3*100/99).sum())
print(swb.sort_values().round(2).head(14).to_dict())
# single width blocks
n_small=(T.groupby(['sub','block']).large.sum()<=2).mean(); n_large=((100-T.groupby(['sub','block']).large.sum())<=2).mean()
print('single width blocks small',n_small,'large',n_large)
# early/late
E=load_events(); sid=T.groupby('sub').sub_id.first()
def part(bl):
    g=T[T.block.isin(bl)]; out=pd.DataFrame(index=range(30))
    out['score']=B[B.block.isin(bl)].groupby('sub').score.mean()
    out['track']=g.groupby('sub').err_mean.std()
    out['sw']=g.sort_values(['sub','block','trial']).groupby(['sub','block']).large.apply(lambda x:(np.diff(x.values)!=0).sum()).groupby('sub').sum()/(99*len(bl))*100
    u=g.dropna(subset=['upd_c']); out['nm']=(u.upd_c.abs()<0.01).groupby(u['sub']).mean()
    out['spt']=[np.median((np.array([x[0] for x in E[sid[s]]['finishBlock']])-np.array([x[0] for x in E[sid[s]]['startBlock']]))[bl])/1e5 for s in range(30)]
    return out
e=part(list(range(5))); l=part(list(range(10,15)))
for c in e.columns: print(c,'rho',round(spearmanr(e[c],l[c])[0],2),'early',round(e[c].mean(),2),'late',round(l[c].mean(),2),'p',wilcoxon(e[c],l[c]).pvalue)
print('block0',B[B.block==0].score.mean(),'1-14',B[B.block>0].score.mean())
# P23 / P8 no-move by block
u=T.dropna(subset=['upd_c']); nmb=(u.upd_c.abs()<0.01).groupby([u['sub'],u.block]).mean().unstack()
for s in [23,8]: print(s,nmb.loc[s].round(2).tolist())
print('P21 block scores',B[B['sub']==21].score.tolist())
hb=T.groupby(['sub','block']).hit.mean().unstack()
for s,k in [(13,6),(10,3),(15,13)]: print(s,'hit before',hb.loc[s,:k-1].mean().round(3),'after',hb.loc[s,k:].mean().round(3))
