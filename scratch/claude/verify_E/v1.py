import sys; sys.path.insert(0,'shared')
from common import *
from scipy import stats
T,B=load()
T['large']=(T.betwid.round()==120).astype(int)
rows=[]
for s,g in T.groupby('sub'):
    r={'sub':s}
    bs=B[B['sub']==s]
    r['score']=bs.score.mean()
    r['hit']=g.hit.mean()
    r['pl']=g.large.mean(); r['pl_lo']=g[g.hi==0].large.mean(); r['pl_hi']=g[g.hi==1].large.mean()
    r['wsens']=r['pl_hi']-r['pl_lo']
    gg=g.sort_values(['block','trial'])
    sw=0;n=0
    for b,gb in gg.groupby('block'):
        L=gb.large.values; sw+=(np.diff(L)!=0).sum(); n+=len(L)-1
    r['sw']=100*sw/n
    r['track']=np.std(g.err_mean,ddof=1)
    u=g.dropna(subset=['upd_c'])
    X=np.c_[np.ones(len(u)),u.pe]; beta,res,_,_=np.linalg.lstsq(X,u.upd_c,rcond=None)
    r['lr']=beta[1]; r['noise']=np.std(u.upd_c-X@beta,ddof=2)
    r['noise0']=np.std(u.upd_c-X@beta)
    r['lr0']=(u.pe*u.upd_c).sum()/(u.pe**2).sum()
    for k,h in [('lo',0),('hi',1)]:
        v=u[u.hi==h]; X2=np.c_[np.ones(len(v)),v.pe]; r['lr_'+k]=np.linalg.lstsq(X2,v.upd_c,rcond=None)[0][1]
    r['lrdiff']=r['lr_lo']-r['lr_hi']
    nm=(u.upd_c.abs()<0.01)
    r['nomove']=nm.mean(); r['stay_hit']=nm[u.hit==1].mean(); r['stay_miss']=nm[u.hit==0].mean()
    big=u[u.pe.abs()>10]; r['over']=((big.upd_c/big.pe)>1.1).mean()
    r['nrows']=len(u)
    r['dev']='K' if g.on_grid.mean()>0.5 else 'M'; r['ongrid']=g.on_grid.mean()
    r['slope']=np.polyfit(bs.block,bs.score,1)[0]
    rows.append(r)
M=pd.DataFrame(rows).set_index('sub')
# pace from events
E=load_events(); sid=T.groupby('sub').sub_id.first()
pace={}
for s in M.index:
    ev=E[sid[s]]; st=[x[0] for x in ev['startBlock']]; fi=[x[0] for x in ev['finishBlock']]
    d=np.array(fi[:15])-np.array(st[:15]); pace[s]=np.median(d)/1000/100
    if len(st)!=15 or len(fi)!=15: print('events',s,len(st),len(fi))
M['spt']=pd.Series(pace)
io=pd.read_csv('sec04_benchmarks/tables/human_vs_yardsticks_by_sub.csv').set_index('sub')
M['fio']=io.frac_of_io_earned; M['fio_score']=io.frac_of_io_score
M.to_csv('verify_E/mine.csv')
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(M.sort_values('score',ascending=False)[['dev','score','fio','fio_score','hit','pl_lo','pl_hi','sw','track','lr','noise','stay_hit','spt']].round(3))
print(M[['score','hit','pl','wsens','sw','track','lr','lrdiff','noise','nomove','stay_hit','over','spt','slope']].agg(['min','max']).round(3))
print('nrows',M.nrows.unique())
print('score mean sem',M.score.mean(),sem(M.score))
print('stay_miss mean',M.stay_miss.mean(), 'pooled nomove', (T.dropna(subset=['upd_c']).upd_c.abs()<0.01).mean())
