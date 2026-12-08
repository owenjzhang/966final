import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
T,B=load()
S=pd.crosstab(B['sub'],B.seq).values; sh=S@S.T
print('consecutive', np.mean([sh[i,i+1] for i in range(29)]))
a=np.abs(T.pe); s=T.large==0
print('small last 0.5 inside', ((a>29.5)&(a<=30)&s).sum(), 'neighbors 0.5 bins', [((a>29.5-0.5*j)&(a<=30-0.5*j)&s).sum() for j in range(1,5)], [((a>30+0.5*j)&(a<=30.5+0.5*j)&s).sum() for j in range(0,4)])
# sequence identity bit-identical
g=T.groupby('seq')
print('identical', all((g.obs.nunique()==1) for _ in [0]) if False else T.groupby(['seq','trial'])[['obs','hmean','hsd']].nunique().max().to_dict())
# null SD of seen-by
rng=np.random.default_rng(0); sds=[]
for _ in range(2000):
    c=np.zeros(100)
    for i in range(30): c[rng.choice(100,15,replace=False)]+=1
    sds.append(c.std(ddof=1))
print('null SD',np.mean(sds),np.percentile(sds,[2.5,97.5]))
ph=T.groupby('sub').hi.mean(); print('per sub hi range',ph.min(),ph.max(),ph.std(ddof=1))
