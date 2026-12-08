import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../shared')
from common import *
from scipy import stats
from scipy.stats import gaussian_kde
T,B=load(); T=T.sort_values(['sub','block','trial']).reset_index(drop=True)
D=T[T.upd_c.notna()].copy(); D['ap']=D.pe.abs(); D['r']=D.upd_c/D.pe
x=D[D.ap>10].copy(); mv=x.upd_c.abs()>=1.5
def cat(r,m):
    if not m: return 'none'
    if r<0: return 'away'
    if r<0.25: return 'tiny'
    if r<0.75: return 'partial'
    if r<1.25: return 'full'
    return 'over'
x['cat']=[cat(r,m) for r,m in zip(x.r,mv)]
print(x.groupby('sub').cat.value_counts(normalize=True).unstack().fillna(0).mean().round(3))
m=x[mv]; print('moved ratio median %.2f IQR %.2f-%.2f'%(m.r.median(),*m.r.quantile([.25,.75])))
grid=np.linspace(-0.5,1.8,461); modes=[]
for s,q in D[(D.ap>20)&(D.upd_c.abs()>=1.5)].groupby('sub'):
    modes.append(grid[np.argmax(gaussian_kde(q.r.clip(-1,2.5),bw_method=0.15)(grid))])
modes=np.array(modes); print('mode median %.2f IQR %.2f-%.2f n>=0.8 %d'%(np.median(modes),*np.percentile(modes,[25,75]),(modes>=0.8).sum()), np.sort(modes).round(2))
modes2=[]
for s,q in D[(D.ap>10)&(D.upd_c.abs()>=1.5)].groupby('sub'):
    modes2.append(grid[np.argmax(gaussian_kde(q.r.clip(-1,2.5),bw_method=0.15)(grid))])
print('mode |pe|>10 median %.2f n>=0.8 %d'%(np.median(modes2),(np.array(modes2)>=0.8).sum()))
print('within 3deg of beam (|pe|>10) %.3f'%((x.pe-x.upd_c).abs()<3).mean())
# LR by |pe| bin, ratio of sums
for lo,hi in [(0,5),(60,180),(30,45),(45,60),(60,90)]:
    q=D[(D.ap>lo)&(D.ap<=hi)]
    a=q.groupby('sub').apply(lambda d:(d.upd_c*np.sign(d.pe)).sum()/d.ap.sum()).mean()
    b=q[q.upd_c.abs()>=1.5].groupby('sub').apply(lambda d:(d.upd_c*np.sign(d.pe)).sum()/d.ap.sum()).mean()
    print('bin',lo,hi,'all %.2f moved %.2f'%(a,b))
ic=[abs(np.linalg.lstsq(np.c_[np.ones(len(q)),q.pe],q.upd_c,rcond=None)[0][0]) for s,q in D.groupby('sub')]; print('median |intercept| %.2f'%np.median(ic))
# P(move) regime matched |pe|
D['mv']=D.upd_c.abs()>=1.5
pm=D.groupby(['sub',pd.cut(D.ap,[0,5,10,20,30,45,60,90,180]),'hi']).mv.mean().unstack()
print('P(move) lo-hi by band',(pm[0]-pm[1]).groupby(level=1).mean().round(3).to_dict())
# tracking
E=T[T.trial>=5]
rms=E.groupby(['sub','hi']).err_mean.apply(lambda v:np.sqrt((v**2).mean())).unstack()
print('RMS lo %.1f±%.1f hi %.1f±%.1f'%(rms[0].mean(),sem(rms[0].values),rms[1].mean(),sem(rms[1].values)))
print('mean signed err %.2f'%E.groupby('sub').err_mean.mean().mean())
def simd(al,ah):
    out=[]
    for (s,b),q in T.groupby(['sub','block']):
        o=q.obs.values;h=q.hi.values;p=np.zeros(100);p[0]=q.betloc.values[0]
        for t in range(99): p[t+1]=(p[t]+(ah if h[t] else al)*cdiff(o[t],p[t]))%360
        out.append(pd.DataFrame(dict(sub=s,trial=q.trial.values,hi=h,e=cdiff(p,q.hmean.values))))
    S=pd.concat(out); S=S[S.trial>=5]
    r=S.groupby(['sub','hi']).e.apply(lambda v:np.sqrt((v**2).mean())).unstack(); return r[0].mean(),r[1].mean()
print('delta .55',np.round(simd(.55,.55),1))
for a in [0.35,0.4,0.45,0.6,0.65,0.7,0.75]: print(a,np.round(simd(a,a),2))
# LR slope across blocks
sl=[]
for s,q in D.groupby('sub'):
    lr=q.groupby('block').apply(lambda d:(d.upd_c*d.pe).sum()/(d.pe**2).sum()); sl.append(np.polyfit(lr.index,lr.values,1)[0])
print('LR slope per block %.4f±%.4f'%(np.mean(sl),sem(np.array(sl))))
