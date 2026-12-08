"""Error distributions: |pe|, tracking error err_mean, noise, near misses, hit vs |noise| and |step|."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
OUT = f'{WORK}/sec05_performance'
T, B = load()
T['ape'] = abs(T.pe); T['aerr'] = abs(T.err_mean); T['anoise'] = abs(T.noise)
def ms(x): x = np.asarray(x, float); return f'{np.nanmean(x):.2f} ± {sem(x):.2f}'
def csd(x):  # circular-ish SD for small deviations: plain RMS of signed differences
    return np.sqrt(np.mean(np.asarray(x) ** 2))

# Kalman steady-state references (verify brief): q=225, r in {100, 900}
for r in (100, 900):
    q = 225.0
    # P- = P+ + q, P+ = P- r/(P- + r)  -> P-^2 - q P- - q r = 0
    Pm = (q + np.sqrt(q * q + 4 * q * r)) / 2
    K = Pm / (Pm + r)
    print(f'r={r}: prior SD of mean {np.sqrt(Pm):.2f}, predictive SD beam {np.sqrt(Pm + r):.2f}, gain {K:.3f}')
    s = np.sqrt(Pm + r)
    print('   Gaussian ideal hit P(|x|<30)=%.3f, P(|x|<60)=%.3f' % (2 * stats.norm.cdf(30 / s) - 1, 2 * stats.norm.cdf(60 / s) - 1))

print('\n=== generative noise check ===')
print(T.groupby('hsd').noise.agg(['mean', 'std', lambda x: csd(x)]).round(2))

print('\n=== |pe| and err_mean by regime: per participant then averaged ===')
rows = []
for hi in (0, 1):
    g = T[T.hi == hi].groupby('sub')
    r = dict(regime='high' if hi else 'low',
             ape_mean=ms(g.ape.mean()), ape_median=ms(g.ape.median()),
             pe_rms=ms(g.pe.apply(csd)), err_rms=ms(g.err_mean.apply(csd)), err_bias=ms(g.err_mean.mean()),
             err_mad_median=ms(g.aerr.median()), noise_rms=ms(g.noise.apply(csd)),
             err_gt30=ms(g.aerr.apply(lambda x: (x > 30).mean())), err_gt60=ms(g.aerr.apply(lambda x: (x > 60).mean())),
             err_gt90=ms(g.aerr.apply(lambda x: (x > 90).mean())),
             err_kurt=ms(g.err_mean.apply(lambda x: stats.kurtosis(x))))
    rows.append(r)
E = pd.DataFrame(rows).set_index('regime').T; print(E)
E.to_csv(f'{OUT}/tables/error_summary.csv')
print('overall per-sub err rms', ms(T.groupby('sub').err_mean.apply(csd)), ' pe rms', ms(T.groupby('sub').pe.apply(csd)))
print('overall per-sub mean signed err (bias)', ms(T.groupby('sub').err_mean.mean()),
      stats.ttest_1samp(T.groupby('sub').err_mean.mean(), 0))
print('pooled err quantiles', T.aerr.quantile([.5, .9, .95, .99, .999]).round(1).values, 'max', T.aerr.max())
print('pooled |pe| quantiles low', T.ape[T.hi == 0].quantile([.5, .9, .99]).values, 'high', T.ape[T.hi == 1].quantile([.5, .9, .99]).values)
# decomposition pe = noise - err  (circular)
d = cdiff(T.noise - T.err_mean, T.pe); print('max |pe - (noise - err)| circ', np.abs(d).max())
for hi in (0, 1):
    m = T.hi == hi
    print(f'hi={hi}: var pe {T.pe[m].var():.0f}  var noise {T.noise[m].var():.0f}  var err {T.err_mean[m].var():.0f}  '
          f'cov(noise,err) {np.cov(T.noise[m], T.err_mean[m])[0, 1]:.1f}')
# Is err_mean SD bigger than ideal (17.3 / 24.0)?

print('\n=== misses: near vs gross ===')
T['half'] = T.betwid / 2
T['excess'] = T.ape - T.half   # >0 for misses: how far outside the edge
M = T[T.hit == 0]
for thr in (5, 10, 20):
    f = M.groupby('sub').excess.apply(lambda x: (x <= thr).mean())
    print(f'fraction of misses within {thr} deg of edge: per-sub {ms(f)} pooled {(M.excess <= thr).mean():.3f}')
for (hi, lg), g in M.groupby(['hi', 'large']):
    print(f'hi={hi} large={lg}: n misses {len(g)}, median excess {g.excess.median():.1f}, within 10 deg {(g.excess <= 10).mean():.3f}, excess>60 {(g.excess > 60).mean():.3f}')
# how many misses would have been caught by the other paddle size
print('small-paddle misses that the large paddle would have caught:', ((M.large == 0) & (M.ape <= 60)).sum() / (M.large == 0).sum())
# misses caused mostly by tracking error vs noise: miss with |noise| small (beam near mean) means paddle was off
for hi in (0, 1):
    mm = M[M.hi == hi]
    print(f'hi={hi}: misses where |noise|<half-width (i.e. paddle centred on mean would have caught): {(mm.anoise <= mm.half).mean():.3f};'
          f'  misses with |err_mean|>half-width: {(mm.aerr > mm.half).mean():.3f}')
# gross misses: |pe|>90
print('gross misses |pe|>90 as frac of all trials pooled', (T.ape > 90).mean(), ' per-sub', ms(T.groupby('sub').ape.apply(lambda x: (x > 90).mean())))

print('\n=== hit rate vs |noise| and vs |d_hmean| (per width) ===')
nb = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 180]
T['nbin'] = pd.cut(T.anoise, nb, include_lowest=True)
hn = T.groupby(['large', 'nbin'], observed=True).hit.agg(['mean', 'size']).round(3); print(hn)
hn.to_csv(f'{OUT}/tables/hit_vs_noise.csv')
sb = [0, 5, 10, 15, 20, 30, 45, 90]
T['sbin'] = pd.cut(abs(T.d_hmean), sb, include_lowest=True)
hs = T.groupby(['hi', 'sbin'], observed=True).agg(hit=('hit', 'mean'), aerr=('aerr', 'mean'), n=('hit', 'size')).round(3); print(hs)
hs.to_csv(f'{OUT}/tables/hit_vs_step.csv')
print('random-walk step SD (d_hmean)', T.d_hmean.std(), ' mean |step|', abs(T.d_hmean).mean())
# logistic regression of hit on |noise|, |step|, |err| controls per width (pooled, descriptive)
import statsmodels.formula.api as smf
T['astep'] = abs(T.d_hmean)
for lg in (0, 1):
    d = T[(T.large == lg)].dropna(subset=['astep'])
    mod = smf.logit('hit ~ anoise + astep', d).fit(disp=0)
    print('large' if lg else 'small', mod.params.round(4).to_dict(), 'p', mod.pvalues.round(4).to_dict())
# per-subject correlation of aerr with astep
r = T.dropna(subset=['astep']).groupby('sub').apply(lambda g: stats.spearmanr(g.astep, g.aerr)[0])
print('per-sub spearman(|step|, |err_mean|)', ms(r))
T[['sub', 'hi', 'large', 'ape', 'err_mean', 'noise', 'excess', 'hit']].to_pickle(f'{OUT}/tables/_err_cache.pkl')
