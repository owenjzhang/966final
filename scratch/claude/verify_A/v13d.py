import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
T,B=load()
for s,b in [(6,11),(21,0),(21,14),(13,0),(13,14),(9,14),(10,11),(28,11),(10,7),(15,7),(6,10),(25,1),(14,1),(29,12),(17,7),(3,7),(0,3),(4,0),(14,9),(2,7),(14,3),(26,2),(18,10),(13,5),(13,6),(17,2)]:
    g=T[(T['sub']==s)&(T.block==b)]
    print(s,b,g.seq.iloc[0],B[(B['sub']==s)&(B.block==b)].score.iloc[0],round(g.hit.mean()*100),round(g.large.mean()*100))
g=T[(T['sub']==21)&(T.block==0)]
w=(np.abs(g.pe)>20)&(np.sign(g.upd_c)==-np.sign(g.pe))&(np.abs(g.upd_c)>0)
print('P21b0 wrong-dir trials',g.trial[w].tolist())
print('seq62 n',B[B.seq==62].shape[0],B[B.seq==62].score.mean(),'seq78',B[B.seq==78].shape[0],B[B.seq==78].score.mean())
ps=B.groupby('seq')['sub'].nunique(); fh=T.groupby('seq').hi.mean(); print(fh[ps>=3].agg(['idxmin','min','idxmax','max']))
