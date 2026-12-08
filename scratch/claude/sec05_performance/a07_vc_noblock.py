"""Variance split of block score without the block fixed effect (matches s11's specification)."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
import statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
OUT = f'{WORK}/sec05_performance'
BM = pd.read_csv(f'{OUT}/tables/block_metrics.csv')
BM['one'] = 1; BM['subf'] = 's' + BM['sub'].astype(str); BM['seqf'] = 'q' + BM['seq'].astype(str)
rows = []
for m in ['score', 'hit', 'large', 'err_rms', 'approp']:
    d = BM.dropna(subset=[m]).assign(y=lambda x: x[m])
    for form in ('y ~ 1', 'y ~ block'):
        md = sm.MixedLM.from_formula(form, groups='one', vc_formula={'sub': '0 + subf', 'seq': '0 + seqf'}, data=d, re_formula='0')
        r = md.fit(reml=True, method='lbfgs'); v = dict(zip(md.exog_vc.names, r.vcomp)); tot = v['sub'] + v['seq'] + r.scale
        rows.append(dict(metric=m, fixed=form, frac_sub=v['sub'] / tot, frac_seq=v['seq'] / tot, frac_resid=r.scale / tot))
R = pd.DataFrame(rows); print(R.round(3)); R.to_csv(f'{OUT}/tables/variance_decomposition_both.csv', index=False)
