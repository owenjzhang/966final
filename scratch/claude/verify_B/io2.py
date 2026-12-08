import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
T,B=load()
S=T.drop_duplicates(['seq','trial']).sort_values(['seq','trial'])
G=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
n=int(round(360/G)); g=np.arange(n)*G
def wn(x,sd):  # wrapped normal density at x (deg), on circle
  k=np.arange(-3,4)[:,None]*360
  return np.exp(-0.5*((np.asarray(x)[None,:]+k)/sd)**2).sum(0)/(sd*np.sqrt(2*np.pi))
dd=cdiff(g,0)
K15=wn(dd,15); K15/=K15.sum()
Ks={10:wn(dd,10)*G,30:wn(dd,30)*G}
F15=np.fft.fft(K15); Fs={s:np.fft.fft(Ks[s]) for s in Ks}
hw_s=int(round(30/G)); hw_l=int(round(60/G))
box=lambda h: np.fft.fft(np.isin(np.arange(n),list(range(0,h+1))+list(range(n-h,n))).astype(float))
Bs,Bl=box(hw_s),box(hw_l)
cconv=lambda a,Fb: np.real(np.fft.ifft(np.fft.fft(a)*Fb))
H=1/16
rows=[]; PY=np.zeros((100,100,n),np.float32)
for seq,d in S.groupby('seq'):
  obs=d.obs.values; hm=d.hmean.values; hi=d.hi.values
  post=np.ones((2,n))/(2*n)   # [low,high] x mu
  for t in range(100):
    # predictive over y
    py=cconv(post[0],Fs[10])+cconv(post[1],Fs[30])
    ph=post[1].sum(); PY[seq,t]=py/py.sum()
    Ps=cconv(py,Bs); Pl=cconv(py,Bl)  # prob within half-width of loc
    evs=20*Ps-10; evl=15*Pl-10
    if evl.max()>evs.max(): L=g[np.argmax(evl)]; lg=1; ev=evl.max()
    else: L=g[np.argmax(evs)]; lg=0; ev=evs.max()
    # predictive SD (circular, about chosen loc)
    sdp=np.sqrt((py*cdiff(g,L)**2).sum()/py.sum())
    e=abs(cdiff(obs[t],L)); pts=(5 if lg else 10) if e<=(60 if lg else 30) else -10
    # true-mean predicted expected points
    rows.append((seq,t,L,lg,ph,sdp,pts,ev,hi[t],abs(cdiff(L,hm[t]))))
    # update
    lik=np.vstack([wn(cdiff(obs[t],g),10),wn(cdiff(obs[t],g),30)])
    post=post*lik; post/=post.sum()
    # transition
    p0=cconv(post[0],F15); p1=cconv(post[1],F15)
    post=np.vstack([(1-H)*p0+H*p1,(1-H)*p1+H*p0]); post=np.clip(post,0,None); post/=post.sum()
R=pd.DataFrame(rows,columns=['seq','trial','loc','large','ph','sd','pts','ev','hi','trk'])
R.to_csv(f'io_{G}.csv',index=False); np.save(f'py_{G}.npy',PY)
bs=R.groupby('seq').pts.sum()+110
print('grid',G,'score %.1f ± %.1f (SD) ; ev-based %.1f'%(bs.mean(),bs.std(),R.groupby('seq').ev.sum().mean()+110))
print('hit',(R.pts>0).mean(),'large lo/hi',R[R.hi==0].large.mean(),R[R.hi==1].large.mean(),'trk t1-99',R[R.trial>0].trk.mean())
print('median pred sd lo/hi',R[R.trial>0].groupby('hi').sd.median().values)
