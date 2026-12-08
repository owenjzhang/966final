"""Round-3 checks requested by the coordinator: width x regime at matched |pe|; width >60 inclusion rule; estimator vs P(move)."""
from loc_common import *
import warnings; warnings.filterwarnings('ignore')
T, B, kb = prep(); L = Log('check_round3')
d = T.dropna(subset=['upd_c'])
def lrmin(g, nmin): return lr0(g.upd_c, g.pe) if len(g) >= nmin else np.nan
for a_, b_ in [(0, 15), (15, 30), (30, 60)]:
    for w in [0, 1]:
        s = d[(d.apos > a_) & (d.apos <= b_) & (d.large == w)]
        lo = s[s.hi == 0].groupby('sub').apply(lambda g: lrmin(g, 10)); hi = s[s.hi == 1].groupby('sub').apply(lambda g: lrmin(g, 10))
        x = (lo - hi).dropna()
        L(f'|pe| ({a_},{b_}] large={w}: LR lo-hi {x.mean():.3f}+-{sem(x):.3f} n={len(x)} p_w={stats.wilcoxon(x).pvalue:.3g}')
# per-subject regression variants
for cols in [['pe', 'pe_hi'], ['pe', 'pe_hi', 'pe_apos'], ['pe', 'pe_hi', 'pe_large'], ['pe', 'pe_hi', 'pe_apos', 'pe_large']]:
    co = []
    for s, g in d.groupby('sub'):
        X = np.c_[[{'pe': g.pe, 'pe_hi': g.pe*g.hi, 'pe_apos': g.pe*g.apos/100, 'pe_large': g.pe*g.large}[c] for c in cols]].T
        co.append(np.linalg.lstsq(X, g.upd_c.values, rcond=None)[0][1])
    co = np.array(co); L(f'{cols}: pe x hi {co.mean():.3f}+-{sem(co):.3f}')
for nmin in [5, 10]:
    s = d[d.apos > 60]
    sm_ = s[s.large == 0].groupby('sub').apply(lambda g: lrmin(g, nmin)); lg = s[s.large == 1].groupby('sub').apply(lambda g: lrmin(g, nmin))
    x = (sm_ - lg).dropna(); L(f'>60 width effect, cells >= {nmin} trials: {x.mean():.3f}+-{sem(x):.3f} n={len(x)}')
E = pd.read_csv(f'{SEC}/tables/lr_estimators_per_subject.csv', index_col=0)
pm = d.groupby('sub').move.mean()
for c in ['ols0', 'ratio_sums', 'med_ratio10', 'huber']:
    L(f'spearman({c}, P(move)) = {stats.spearmanr(E[c], pm).statistic:.3f}')
L('device t-test p', stats.ttest_ind(E.ols0[E.kbd], E.ols0[~E.kbd]).pvalue)
for a_, b_ in [(0, 30), (30, 60), (60, 180)]:
    s = d[(d.apos > a_) & (d.apos <= b_)]
    sm_ = s[s.large == 0].groupby('sub').apply(lambda g: lrmin(g, 10)); lg = s[s.large == 1].groupby('sub').apply(lambda g: lrmin(g, 10))
    x = (sm_ - lg).dropna(); L(f'width effect band ({a_},{b_}], cells>=10: {x.mean():.3f}+-{sem(x):.3f} n={len(x)} n>0 {(x>0).sum()}')
