import sys; sys.path.insert(0, '../shared')
from common import *
d=np.load('arr.npz'); L,E,U,W,bs,bsub=d['L'],d['E'],d['U'],d['W'],d['bs'],d['bsub']
T,B=load(); T=T.sort_values(['sub','block','trial']); HM=T.hmean.values.reshape(450,100)
IO=pd.read_csv('../sec04_benchmarks/tables/ideal_observer_by_seq.csv').sort_values(['seq','trial'])
IL=IO.io_loc.values.reshape(100,100); IW=IO.io_large.values.reshape(100,100); IP=IO.io_points.values.reshape(100,100); PH=IO.io_p_high.values.reshape(100,100)
print('IO score mean/sd over seqs', (110+IP.sum(1)).mean(), (110+IP.sum(1)).std(ddof=1))
IE=cdiff(IL,HM[[np.where(bs==q)[0][0] for q in range(100)]])
IU=cdiff(np.roll(IL,-1,1),IL); IU[:,-1]=np.nan
def cm(a):
    r=np.deg2rad(a); return np.rad2deg(np.arctan2(np.sin(r).mean(0),np.cos(r).mean(0)))
rows=[]
for i in range(450):
    q=bs[i]; oth=[j for j in np.where(bs==q)[0] if j!=i]
    io_mse=np.mean(cdiff(L[i,1:],IL[q,1:])**2)
    re=np.corrcoef(E[i,1:],IE[q,1:])[0,1]; ru=np.corrcoef(U[i,1:99],IU[q,1:99])[0,1]
    r2u=1-np.mean((U[i,1:99]-IU[q,1:99])**2)/np.var(U[i,1:99]); r2e=1-np.mean((E[i,1:]-IE[q,1:])**2)/np.var(E[i,1:])
    c_mse=np.mean(cdiff(L[i,1:],cm(L[oth][:,1:]))**2) if oth else np.nan
    rows.append((bsub[i],q,len(oth),io_mse,c_mse,re,ru,r2u,r2e))
D=pd.DataFrame(rows,columns=['sub','seq','no','io','cons','re','ru','r2u','r2e'])
ps=D.groupby('sub').mean()
print('IO RMSE per sub (sqrt mean mse) %.2f ; mean of per-sub rmse %.2f'%(np.sqrt(ps.io.mean()), np.sqrt(ps.io).mean()))
m=D.no>=1; ps2=D[m].groupby('sub').mean()
print('on blocks with >=1 other: IO %.2f cons %.2f'%(np.sqrt(ps2.io.mean()),np.sqrt(ps2.cons.mean())))
print('IO re %.3f ru %.3f  corr2 u %.3f e %.3f r2u %.3f r2e %.3f'%(ps.re.mean(),ps.ru.mean(),(ps.ru**2).mean(),(ps.re**2).mean(),ps.r2u.mean(),ps.r2e.mean()))
# on >=7 seqs
nv=np.bincount(bs,minlength=100); m7=nv[D.seq]>=7; p7=D[m7].groupby('sub').mean(); print('IO RMSE on >=7 seqs %.2f'%np.sqrt(p7.io.mean()))
# crowd paddle (all viewers) vs IO, seqs>=3
cr=[];ind=[];crE=[];indE=[]
sc_c=[];sc_i=[];sc_io=[];beats=[];cl_ownw=[];ownl_cw=[]
T2=T.obs.values.reshape(450,100)
def score(loc,large,obs):
    pe=np.abs(cdiff(obs,loc)); hit=pe<=np.where(large,60,30)
    return 110+np.sum(np.where(hit,np.where(large,5,10),-10))
for q in range(100):
    ii=np.where(bs==q)[0]
    if len(ii)<3: continue
    cl=cm(L[ii]); cw=W[ii].mean(0)
    cr.append(np.mean(cdiff(cl[1:],IL[q,1:])**2)); ind.append(np.mean([np.mean(cdiff(L[i,1:],IL[q,1:])**2) for i in ii]))
    crE.append(np.mean(cdiff(cl[1:],HM[ii[0],1:])**2)); indE.append(np.mean([np.mean(E[i,1:]**2) for i in ii]))
    obs=T2[ii[0]]
    # majority width: tie -> ?
    for tie in [0]:
        cwb=np.where(cw>0.5,1,np.where(cw<0.5,0,1))
    s=score(cl,cwb==1,obs); sc_c.append(s)
    si=[B.set_index(['sub','block']).loc[(bsub[i],T.block.values.reshape(450,100)[i,0])].score for i in ii]
    sc_i.append(np.mean(si)); beats+= [s>x for x in si]
    sc_io.append(110+IP[q].sum())
    cl_ownw.append(np.mean([score(cl,W[i]==1,obs) for i in ii])); ownl_cw.append(np.mean([score(L[i],cwb==1,obs) for i in ii]))
print('nseq>=3',len(sc_c))
print('crowd vs IO RMS %.2f, individuals vs IO %.2f (sqrt of mean mse over seqs)'%(np.sqrt(np.mean(cr)),np.sqrt(np.mean(ind))))
print('crowd vs hmean %.2f ind %.2f'%(np.sqrt(np.mean(crE)),np.sqrt(np.mean(indE))))
from scipy import stats
print('crowd score %.1f indiv %.1f IO %.1f, t'%(np.mean(sc_c),np.mean(sc_i),np.mean(sc_io)), stats.ttest_rel(sc_c,sc_i))
print('beats frac blocks %.3f; crowd beats IO frac seqs %.3f'%(np.mean(beats),np.mean(np.array(sc_c)>np.array(sc_io))))
print('crowd loc+own w %.1f ; own loc + crowd w %.1f'%(np.mean(cl_ownw),np.mean(ownl_cw)))
# check score from trials matches B
bb=B.sort_values(['sub','block']).score.values
print('score recon ok', np.all([score(L[i],W[i]==1,T2[i])==bb[i] for i in range(450)]))
print('human mean score per sub', B.groupby('sub').score.mean().mean(), sem(B.groupby('sub').score.mean()))
print('--- like-for-like on >=7 seqs')
p7=D[m7].groupby('sub').mean()
print('IO on >=7: sqrt-mean-mse %.2f mean-rmse %.2f  r2u %.3f r2e %.3f  corr2u(mean r)^2 %.3f re2 %.3f n=%d'%(np.sqrt(p7.io.mean()),np.sqrt(D[m7].groupby('sub').io.mean()).mean(),p7.r2u.mean(),p7.r2e.mean(),p7.ru.mean()**2,p7.re.mean()**2,len(p7)))
# all-seq set: per-sub mean rmse of IO vs LOO cons (blocks with >=1 other)
g=D[D.no>=1].groupby('sub').mean(); print('all, mean-of-sqrt: IO %.2f cons %.2f'%(np.sqrt(g.io).mean(),np.sqrt(g.cons).mean()))
# crowd-vs-IO aggregation alternatives
print('mean per-seq rms crowd-IO %.2f indiv-IO %.2f'%(np.mean(np.sqrt(cr)), np.nan))
