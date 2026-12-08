import sys; sys.path.insert(0, '../shared')
from common import *
from scipy import stats
d=np.load('arr.npz'); L,W,HI,bs,bsub,pairs=d['L'],d['W'],d['HI'],d['bs'],d['bsub'],d['pairs']
T,B=load(); T=T.sort_values(['sub','block','trial']); OBS=T.obs.values.reshape(450,100)
def cm(a):
    r=np.deg2rad(a); return np.rad2deg(np.arctan2(np.sin(r).mean(0),np.cos(r).mean(0)))
CL=np.zeros((450,100))
for q in range(100):
    ii=np.where(bs==q)[0]; CL[ii]=cm(L[ii])
D=np.array([np.abs(cdiff(L[a],L[b])) for a,b in pairs]); WD=np.array([W[a]!=W[b] for a,b in pairs]).astype(float)
H=HI[pairs[:,0]]
sur=np.full(D.shape,np.nan); sur[:,1:]=np.abs(cdiff(OBS[pairs[:,0],:-1],CL[pairs[:,0],:-1]))
def persub(vals):  # vals (npairs,) -> mean per participant
    return np.array([np.nanmean(vals[(bsub[pairs[:,0]]==s)|(bsub[pairs[:,1]]==s)]) for s in range(30)])
tr=np.array([persub(D[:,t]) for t in range(100)]).mean(1); print('trial0..6',tr[:7].round(1),'plateau 20-99',tr[20:].mean().round(1))
hi=persub(np.array([np.nanmean(np.where(H[i,1:]==1,D[i,1:],np.nan)) for i in range(len(D))]))
lo=persub(np.array([np.nanmean(np.where(H[i,1:]==0,D[i,1:],np.nan)) for i in range(len(D))]))
print('hi %.1f lo %.1f'%(hi.mean(),lo.mean()),stats.ttest_rel(hi,lo))
for lo_,hi_ in [(0,10),(10,30),(30,60),(60,90),(90,181)]:
    v=persub(np.array([np.nanmean(np.where((sur[i]>=lo_)&(sur[i]<hi_),D[i],np.nan)) for i in range(len(D))]))
    print('surprise',lo_,hi_,'%.1f'%np.nanmean(v), 'n subs',np.sum(~np.isnan(v)))
# width disagreement overall
print('width diff prob', persub(WD[:,1:].mean(1)).mean())
