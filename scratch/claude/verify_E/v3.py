import sys; sys.path.insert(0,'shared')
from common import *
from scipy.stats import spearmanr,pearsonr
T,B=load(); T['large']=(T.betwid.round()==120).astype(int)
E=load_events(); sid=T.groupby('sub').sub_id.first()
dur={}
for s in range(30):
    ev=E[sid[s]]; dur[s]=(np.array([x[0] for x in ev['finishBlock']][:15])-np.array([x[0] for x in ev['startBlock']][:15]))/1000/100
def metrics(g,bs,s,blocks):
    r={}
    r['score']=bs.score.mean(); r['hit']=g.hit.mean(); r['pl']=g.large.mean()
    r['wsens']=g[g.hi==1].large.mean()-g[g.hi==0].large.mean()
    sw=n=0
    for b,gb in g.groupby('block'):
        L=gb.sort_values('trial').large.values; sw+=(np.diff(L)!=0).sum(); n+=len(L)-1
    r['sw']=100*sw/n; r['track']=g.err_mean.std()
    u=g.dropna(subset=['upd_c'])
    def fit(v):
        X=np.c_[np.ones(len(v)),v.pe]; b=np.linalg.lstsq(X,v.upd_c.values,rcond=None)[0]; return b, v.upd_c.values-X@b
    b,res=fit(u); r['lr']=b[1]; r['noise']=res.std(ddof=2)
    r['lrdiff']=fit(u[u.hi==0])[0][1]-fit(u[u.hi==1])[0][1]
    nm=u.upd_c.abs()<0.01; r['nomove']=nm.mean(); r['winstay']=nm[u.hit==1].mean()
    big=u[u.pe.abs()>10]; r['over']=((big.upd_c/big.pe)>1.1).mean()
    r['spt']=np.median(dur[s][blocks])
    r['slope']=np.polyfit(bs.block,bs.score,1)[0]; r['scoresd']=bs.score.std()
    return r
res={}
for half,par in [('odd',1),('even',0)]:
    rows=[]
    for s in range(30):
        blocks=np.arange(par,15,2)
        g=T[(T['sub']==s)&(T.block%2==par)]; bs=B[(B['sub']==s)&(B.block%2==par)]
        rows.append(metrics(g,bs,s,blocks))
    res[half]=pd.DataFrame(rows)
rng=np.random.default_rng(0)
for c in res['odd'].columns:
    a,b=res['odd'][c].values,res['even'][c].values
    r=pearsonr(a,b)[0]; sb=2*r/(1+r)
    bt=[]
    for _ in range(2000):
        i=rng.integers(0,30,30); rr=np.corrcoef(a[i],b[i])[0,1]; bt.append(2*rr/(1+rr))
    print(f'{c:8s} r={r:.3f} SB={sb:.2f}  CI {np.percentile(bt,2.5):.2f} {np.percentile(bt,97.5):.2f}  spearman SB={2*spearmanr(a,b)[0]/(1+spearmanr(a,b)[0]):.2f}')
