import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
T, B = load()
io = pd.read_csv(f'{WORK}/sec04_benchmarks/tables/ideal_observer_by_seq.csv')
H = T[['sub','block','seq','trial','obs','hi','betloc','large']].copy(); H['ag']='human'
I = T[['sub','block','seq','trial','obs','hi']].merge(io[['seq','trial','io_loc','io_large']],on=['seq','trial']).rename(columns={'io_loc':'betloc','io_large':'large'}); I['ag']='ideal'
D = pd.concat([H,I]).sort_values(['ag','sub','block','trial'])
D['pe']=cdiff(D.obs,D.betloc); D['upd']=cdiff(D.groupby(['ag','sub','block']).betloc.shift(-1),D.betloc)
D=D[(D.trial>=3)].dropna(subset=['upd'])
D['b']=pd.cut(D.pe.abs(),[0,10,20,30,45,60,180])
sl=lambda x:(x.upd*x.pe).sum()/(x.pe**2).sum() if len(x)>=10 else np.nan
g=D.groupby(['ag','sub','hi','b','large'],observed=True).apply(sl).unstack('large')
g['d']=g[1]-g[0]
per=g.d.groupby(['ag','sub']).mean()
print(per.groupby('ag').agg(['mean',sem,'count']))
print(g.d.groupby(['ag','hi']).mean())
