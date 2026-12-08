import sys; sys.path.insert(0,'/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared'); from common import *
import statsmodels.api as sm
T,B=load()
kb=T.groupby('sub').on_grid.mean()>0.5
T['kbd']=T['sub'].map(kb)
d=T.dropna(subset=['upd_c']).copy()
d['apos']=d.pe.abs()
d['fu']=d.upd_c*np.sign(d.pe)  # folded update toward beam
# estimators per participant
rows=[]
for s,g in d.groupby('sub'):
    p,u=g.pe.values,g.upd_c.values
    ols0=(u*p).sum()/(p*p).sum()
    X=sm.add_constant(p); olsi=sm.OLS(u,X).fit().params
    hub=sm.RLM(u,p,M=sm.robust.norms.HuberT()).fit().params[0]
    m=np.abs(p)>10
    med=np.median(u[m]/p[m])
    mean_r=np.mean(np.clip(u[m]/p[m],-2,3))
    m2=np.abs(p)<90
    ols0_90=(u[m2]*p[m2]).sum()/(p[m2]**2).sum()
    rom=g.fu.sum()/g.apos.sum()
    rows.append(dict(sub=s,kbd=kb[s],ols0=ols0,olsi_slope=olsi[1],olsi_int=olsi[0],huber=hub,med_ratio=med,mean_ratio=mean_r,ols0_90=ols0_90,ratio_of_sums=rom,
       zero=(np.abs(u)<1e-6).mean(),lt05=(np.abs(u)<0.5).mean(),lt15=(np.abs(u)<1.5).mean()))
R=pd.DataFrame(rows); pd.set_option('display.width',200)
print(R.round(3)); print(R.describe().round(3))
print(R.drop(columns=['sub','kbd']).corr(method='spearman').round(2))
# conditional mean folded update by |pe| bin pooled
bins=[0,5,10,15,20,30,40,60,90,120,180]
d['b']=pd.cut(d.apos,bins)
print(d.groupby(['hi','b'],observed=True).apply(lambda g:pd.Series(dict(n=len(g),lr=g.fu.mean()/g.apos.mean(),pm=(g.upd_c.abs()>=1.5).mean(),med=np.median(g.upd_c/g.pe))),include_groups=False).round(3))
