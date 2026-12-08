import sys,re; sys.path.insert(0,'shared')
from common import *
T,B=load(); T['large']=(T.betwid.round()==120).astype(int)
M=pd.read_csv('verify_E/mine.csv').set_index('sub')
# fixed width counterfactual
pe=T.pe.abs()
def pts(hitw,w): return np.where(hitw, np.where(w==60,10,5), -10)
T['ps']=pts(pe<=30,60); T['pL']=pts(pe<=60,120)
g=T.groupby(['sub','block'])[['ps','pL','points']].sum()+110
gm=g.groupby('sub').mean()
M['fix_s']=gm.ps; M['fix_L']=gm.pL; M['dfix']=M.score-np.maximum(gm.ps,gm.pL)
print('large beats small:',(gm.pL>gm.ps).sum(), 'n beat own best', (M.dfix>0).sum())
print('chk points recon', np.allclose(gm.points, M.score))
# parse tex table
tex=open('sec09_individuals/section.tex').read()
cols=['dev','score','fio','hit','pl','sw','track','lr','noise','stay','spt','dfix']
bad=0
for line in tex.splitlines():
    m=re.match(r'\\sub\{(\d+)\} & (.*)\\\\',line.strip())
    if not m: continue
    s=int(m.group(1)); f=[x.strip() for x in m.group(2).split('&')]
    if len(f)!=12: continue
    r=M.loc[s]
    mine=[r.dev, f'{r.score:.0f}', f'{r.fio:.2f}', f'{r.hit:.2f}', f'{r.pl_lo:.2f}/{r.pl_hi:.2f}', f'{r.sw:.1f}', f'{r.track:.1f}', f'{r.lr:.2f}', f'{r.noise:.1f}', f'{r.stay_hit:.2f}', f'{r.spt:.2f}', f'{r.dfix:+.0f}']
    for c,a,b in zip(cols,f,mine):
        a2=a.replace('$-$','-')
        if a2!=b: print('MISMATCH',s,c,a,b); bad+=1
print('mismatches',bad)
k=M[M.dev=='K'].score; mo=M[M.dev=='M'].score
print('K',k.mean(),sem(k),len(k),'M',mo.mean(),sem(mo))
print('always-small',M[M.pl<0.1].index.tolist(),'always large',M[M.pl>0.9].index.tolist())
print('gain small->large for always small', (M.fix_L-M.fix_s)[M.pl<0.1].round(0).tolist())
top=M.sort_values('dfix',ascending=False).dfix.head(13); print(top.round(0).tolist(), top.index.tolist())
from scipy.stats import spearmanr,mannwhitneyu
print('dfix vs wsens',spearmanr(M.dfix,M.wsens))
rk=M.score.rank(ascending=False); print('ranks always small',rk[M.pl<0.1].tolist())
print('small mean',M[M.pl<0.1].score.mean(),'mix',M[(M.pl>=0.1)&(M.pl<=0.9)].score.mean(),mannwhitneyu(M[M.pl<0.1].score,M[(M.pl>=0.1)&(M.pl<=0.9)].score))
print('fio vs score',spearmanr(M.fio,M.score))
M.to_csv('verify_E/mine.csv')
