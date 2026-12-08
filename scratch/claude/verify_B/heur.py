import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy.stats import norm
T,B=load()
S=T.drop_duplicates(['seq','trial']).sort_values(['seq','trial'])
O=S.obs.values.reshape(100,100); HM=S.hmean.values.reshape(100,100); HI=S.hi.values.reshape(100,100)
def run(gain):  # gain: function (t, hi) -> alpha
  L=np.zeros((100,100))
  for q in range(100):
    l=0.0
    for t in range(100):
      L[q,t]=l
      if t==0: l=O[q,0]
      else: l=(l+gain(HI[q,t])*cdiff(O[q,t],l))%360
  return L
def score(L,wrule):
  e=np.abs(cdiff(O,L))
  lg={'small':np.zeros_like(e,bool),'large':np.ones_like(e,bool),'oracle':HI==1}[wrule]
  p=np.where(lg,np.where(e<=60,5,-10),np.where(e<=30,10,-10))
  s=p.sum(1)+110; return s.mean(),s.std(ddof=1),(p>0).mean(),np.abs(cdiff(L,HM))[:,1:].mean()
for name,gf in [('last',lambda h:1.0),('d0.6',lambda h:0.6),('kal',lambda h:0.75 if h==0 else 0.39)]:
  L=run(gf)
  for w in ['small','large','oracle']: print(name,w,'%.1f±%.1f hit %.2f trk %.1f'%score(L,w))
print('never move large',score(np.zeros((100,100)),'large'))
for a in np.arange(0.1,1.01,0.05):
  L=run(lambda h,a=a:a); print('alpha %.2f'%a, ' '.join('%s %.0f'%(w,score(L,w)[0]) for w in ['small','large','oracle']))
# closed form
q=225
for r in [100,900]:
  P=(q+np.sqrt(q*q+4*q*r))/2; k=P/(P+r); post=P*(1-k)  # P is prior var of mean before obs
  print('r',r,'prior var',P,'gain',k,'trackSD',np.sqrt(P),'predSD',np.sqrt(P+r))
  for name,tv in [('oracle',0),('kal',P),('last',r+q)]:
    sd=np.sqrt(tv+r); ps=2*norm.cdf(30/sd)-1; pl=2*norm.cdf(60/sd)-1
    print('  ',name,'trackSD %.1f predSD %.1f P %.3f/%.3f EV %.2f/%.2f'%(np.sqrt(tv),sd,ps,pl,20*ps-10,15*pl-10))
from scipy.optimize import brentq
f=lambda s: 20*(2*norm.cdf(30/s)-1)-15*(2*norm.cdf(60/s)-1)
s0=brentq(f,15,50); print('breakeven',s0, 20*(2*norm.cdf(30/s0)-1)-10)
L=np.repeat(O[:,[0]],100,1); L[:,0]=0; print('never move after first beam',score(L,'large'))
