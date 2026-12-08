import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import numpy as np, pandas as pd
from scipy import stats
T,B=load()
first=B.sort_values(['sub','block']).drop_duplicates('seq')
S=T.merge(first[['sub','block']],on=['sub','block']).sort_values(['seq','trial'])
seqs={s:g for s,g in S.groupby('seq')}
print('n trials',len(S))
# mean walk
st=[];hiflag=[]
for s,g in seqs.items():
    d=cdiff(g.hmean.values[1:],g.hmean.values[:-1]); st.append(d); hiflag.append(g.hi.values[1:])
st_all=np.concatenate(st); print('steps',len(st_all),st_all.std(ddof=1),st_all.mean(),stats.skew(st_all),stats.kurtosis(st_all),np.abs(st_all).max(),(np.abs(st_all)>45).sum())
print('exp >45', 9900*2*stats.norm.sf(45.5/15))
h=np.concatenate(hiflag)
# step SD by regime of which trial? use regime of trial t
print('step sd lo/hi',st_all[h==0].std(ddof=1),st_all[h==1].std(ddof=1), stats.levene(st_all[h==0],st_all[h==1]).pvalue)
ac=[np.mean([np.corrcoef(x[:-L],x[L:])[0,1] for x in st]) for L in range(1,11)]
# pooled acf
def pacf(xs,L):
    a=np.concatenate([x[:-L] for x in xs]); b=np.concatenate([x[L:] for x in xs]); return np.corrcoef(a,b)[0,1]
print('acf steps',np.round([pacf(st,L) for L in range(1,11)],3))
print('acf |steps|',np.round([pacf([np.abs(x) for x in st],L) for L in range(1,11)],3))
seqsd=[x.std(ddof=1) for x in st]; print('per seq sd',min(seqsd),max(seqsd))
# range covered
uw={s:g.hmean.values[0]+np.concatenate([[0],np.cumsum(cdiff(g.hmean.values[1:],g.hmean.values[:-1]))]) for s,g in seqs.items()}
rg=np.array([u.max()-u.min() for u in uw.values()]); print('range median',np.median(rg),np.percentile(rg,[25,75]),'>=360',(rg>=360).sum())
cross=[np.sum(np.abs(np.diff(g.hmean.values))>180) for g in seqs.values()]; print('seq crossing',np.sum(np.array(cross)>0),sum(cross))
oj=sum(np.sum(np.abs(np.diff(g.obs.values))>180) for g in seqs.values()); print('obs jumps',oj)
print('init mean rayleigh', end=' ')
th=np.deg2rad([g.hmean.values[0] for g in seqs.values()]); R=np.abs(np.mean(np.exp(1j*th))); n=100; Z=n*R**2; print(np.exp(-Z)*(1+(2*Z-Z**2)/(4*n)))
# displacement episodes
c45=c90=tot=0; ep=0
for u in uw.values():
    for t in range(100):
        js=range(1,min(5,99-t)+1)
        if t+1>99: continue
        m=max(abs(u[t+j]-u[t]) for j in js); tot+=1; c45+=m>45; c90+=m>90
    # non-overlapping
    t=0; e=0
    while t<99:
        js=range(1,min(5,99-t)+1); m=[abs(u[t+j]-u[t]) for j in js]
        if max(m)>90: e+=1; t=t+1+int(np.argmax(np.array(m)>90))+0; t+=0
        else: t+=1
    ep+=e
print('frac >45',c45/tot,'>90',c90/tot,'episodes/block (my greedy)',ep/100)
# variance regime
runs=[]  # (length, complete, isfirst, regime)
nsw=[];init=[]
for s,g in seqs.items():
    hh=g.hi.values; init.append(hh[0]); ch=np.where(np.diff(hh)!=0)[0]+1; nsw.append(len(ch))
    b=np.concatenate([[0],ch,[100]])
    for i in range(len(b)-1):
        runs.append((b[i+1]-b[i], i<len(b)-2, i==0, hh[b[i]]))
R_=pd.DataFrame(runs,columns=['L','comp','first','hi'])
print('switches',np.mean(nsw),np.std(nsw,ddof=1),min(nsw),max(nsw),'init hi',sum(init),'frac hi',S.hi.mean())
c=R_[R_.comp]; print('complete',len(c),c.L.min(),c.L.max(),'n40',(c.L==40).sum(),(c.L==40).mean(), 'median',c.L.median())
print('first runs mean (complete?)',R_[R_['first']].L.mean(), R_[R_['first']&R_.comp].L.mean(),'interior complete mean',R_[R_.comp&~R_['first']].L.mean())
last=R_[~R_.comp]; print('last runs',last.L.min(),last.L.max(),'<5',(last.L<5).sum())
haz=[]
for a in range(1,41):
    risk=(R_.L>=a).sum(); ev=((R_.L==a)&R_.comp).sum(); haz.append((a,risk,ev))
H=pd.DataFrame(haz,columns=['a','risk','ev']); H['h']=H.ev/H.risk
print(H[H.a<=5].to_string()); print(H[H.a>=38].to_string()); print(H[H.a==30].to_string())
m=(H.a>=5)&(H.a<=39); print('pooled hazard 5-39',H.ev[m].sum()/H.risk[m].sum(),H.ev[m].sum(),H.risk[m].sum())
print('reaching 40 & ended at 40',H[H.a==40].to_dict('records'), 'censored runs reaching 40?',((R_.L>=40)&~R_.comp).sum())
print('run length by regime (complete)',c.groupby('hi').L.mean().to_dict(),'all runs',R_.groupby('hi').L.mean().to_dict())
# simulate rule with extraction
rng=np.random.default_rng(1)
def sim(rule,nb=20000):
    out=[];sw=[];firsts=[]
    for _ in range(nb):
        st_=rng.random()<.5; age=0; hh=[]
        for t in range(100):
            if t>0:
                if rule=='cap':
                    sw_= age>=40 or (age>=5 and rng.random()<1/16)
                else: sw_=rng.random()<1/16
                if sw_: st_=not st_; age=0
            hh.append(st_); age+=1
        hh=np.array(hh); ch=np.where(np.diff(hh)!=0)[0]+1; sw.append(len(ch))
        b=np.concatenate([[0],ch,[100]])
        for i in range(len(b)-2): out.append(b[i+1]-b[i])
        if len(b)>2: firsts.append(b[1])
    out=np.array(out); return np.mean(sw),np.std(sw),np.mean(out==40),np.mean(out),np.mean(firsts)
print('sim cap',sim('cap')); print('sim geo',sim('geo'))
# P(high) by trial index
ph=S.groupby('trial').hi.mean(); print('P(hi) by trial', ph.min(),ph.idxmin(),ph.max(),ph.idxmax())
ph2=T.groupby('trial').hi.mean(); print('450 blocks',ph2.min(),ph2.max())
# noise
for v in [0,1]:
    x=S.noise[S.hi==v]; print('noise',v,len(x),x.std(ddof=1),x.mean(),x.std()/np.sqrt(len(x)))
# beam changes within regime
for v in [0,1]:
    dd=[];a1=[];a2=[]
    xs=[]
    for g in seqs.values():
        o=g.obs.values; hh=g.hi.values
        d=cdiff(o[1:],o[:-1]); ok=(hh[1:]==v)&(hh[:-1]==v); dd.append(d[ok])
        # pure stretches
        ch=np.where(np.diff(hh)!=0)[0]+1; b=np.concatenate([[0],ch,[100]])
        for i in range(len(b)-1):
            if hh[b[i]]==v and b[i+1]-b[i]>=4: xs.append(cdiff(o[b[i]+1:b[i+1]],o[b[i]:b[i+1]-1]))
    dd=np.concatenate(dd); print('change sd',v,dd.std(ddof=1),'acf1',pacf(xs,1),'acf2',pacf([x for x in xs if len(x)>2],2))
print('theory',np.sqrt(225+200),np.sqrt(225+1800),-100/425,-900/2025)
S.to_pickle('S.pkl')
