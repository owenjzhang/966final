"""Wisdom of the crowd, sequence difficulty (score variance decomposition), sequence luck, block-position effects."""
from core import *
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy import stats

# ---------- 1. wisdom-of-the-crowd paddle ----------
rows = []
for s in SEQS:
    bl = BY_SEQ[s]
    if len(bl) < 3: continue
    obs, hm = OBS[bl[0]], HM[bl[0]]
    cl = circmean(L[bl], 0); cwf = W[bl].mean(0)
    cw_maj = np.where(cwf > 0.5, 1.0, np.where(cwf < 0.5, 0.0, 1.0))   # ties -> large
    cw_maj_tie_small = np.where(cwf > 0.5, 1.0, 0.0)
    sc_crowd, hit_crowd = score_paddle(cl, cw_maj, obs)
    sc_crowd_ts, _ = score_paddle(cl, cw_maj_tie_small, obs)
    sc_cloc_allsmall, _ = score_paddle(cl, np.zeros(100), obs)
    sc_cloc_alllarge, _ = score_paddle(cl, np.ones(100), obs)
    ind = SCORE[bl]
    # crowd location + each individual's own width; individual location + crowd width
    cl_own_w = np.array([score_paddle(cl, W[b], obs)[0] for b in bl])
    own_l_cw = np.array([score_paddle(L[b], cw_maj, obs)[0] for b in bl])
    # leave-one-out crowd of the others vs the held-out individual
    loo = []
    for b in bl:
        o = [x for x in bl if x != b]
        f = W[o].mean(0)
        loo.append(score_paddle(circmean(L[o], 0), np.where(f >= 0.5, 1.0, 0.0), obs)[0])
    rows.append(dict(seq=s, n=len(bl), crowd=sc_crowd, crowd_tie_small=sc_crowd_ts, indiv_mean=ind.mean(), indiv_max=ind.max(), indiv_min=ind.min(),
                     frac_beaten=np.mean(ind < sc_crowd), crowd_hit=hit_crowd, indiv_hit=np.mean([(np.abs(P[b]) <= np.where(W[b] > .5, 60, 30)).mean() for b in bl]),
                     crowd_rms_err=np.sqrt(np.mean(cdiff(cl, hm) ** 2)), indiv_rms_err=np.mean([np.sqrt(np.mean(E[b] ** 2)) for b in bl]),
                     crowd_loc_allsmall=sc_cloc_allsmall, crowd_loc_alllarge=sc_cloc_alllarge,
                     crowdloc_ownwidth=cl_own_w.mean(), ownloc_crowdwidth=own_l_cw.mean(), loo_crowd=np.mean(loo),
                     crowd_frac_large=cw_maj.mean(), indiv_frac_large=W[bl].mean()))
WC = pd.DataFrame(rows); WC.to_csv(f'{HERE}/tables/wisdom_of_crowd_by_seq.csv', index=False)
print('n seqs (>=3 viewers):', len(WC))
print(WC.drop(columns='seq').mean().round(2).to_string())
print('crowd > indiv mean: paired t over seqs', stats.ttest_rel(WC.crowd, WC.indiv_mean))
# by crowd size
print(WC.groupby('n')[['crowd', 'indiv_mean', 'frac_beaten', 'crowd_rms_err', 'indiv_rms_err']].mean().round(2))
# per participant: how often is the participant beaten by the LOO crowd of others (seqs with >=3 others)
pr = []
for s in SEQS:
    bl = BY_SEQ[s]
    if len(bl) < 4: continue
    obs = OBS[bl[0]]
    for b in bl:
        o = [x for x in bl if x != b]; f = W[o].mean(0)
        pr.append(dict(sub=SUB[b], seq=s, own=SCORE[b], loo=score_paddle(circmean(L[o], 0), np.where(f >= 0.5, 1.0, 0.0), obs)[0],
                       loo_loc_ownw=score_paddle(circmean(L[o], 0), W[b], obs)[0],
                       own_rms=np.sqrt(np.mean(E[b] ** 2)), loo_rms=np.sqrt(np.mean(cdiff(circmean(L[o], 0), HM[b]) ** 2))))
PR = pd.DataFrame(pr); PRs = PR.groupby('sub').mean(numeric_only=True)
PRs.to_csv(f'{HERE}/tables/loo_crowd_vs_individual_per_sub.csv')
print('per-sub: own score %.1f ± %.1f, LOO crowd-of-others %.1f ± %.1f, crowd loc + own width %.1f; frac subs beaten by LOO crowd on average: %.2f'
      % (PRs.own.mean(), sem(PRs.own), PRs.loo.mean(), sem(PRs.loo), PRs.loo_loc_ownw.mean(), np.mean(PRs.loo > PRs.own)))
print('per-sub rms tracking err own %.1f vs LOO crowd %.1f' % (PRs.own_rms.mean(), PRs.loo_rms.mean()))
print(stats.wilcoxon(PRs.own, PRs.loo_loc_ownw))

# ---------- 2. sequence properties ----------
props = []
for s in SEQS:
    b = BY_SEQ[s][0]
    hi, hm, nz = HI[b], HM[b], NOISE[b]
    dh = cdiff(hm[1:], hm[:-1])
    props.append(dict(seq=s, n_viewers=len(BY_SEQ[s]), frac_hi=hi.mean(), n_switch=int(np.sum(hi[1:] != hi[:-1])),
                      path_len=np.abs(dh).sum(), rms_step=np.sqrt(np.mean(dh ** 2)), net_disp=abs(cdiff(hm[-1], hm[0])),
                      rms_noise=np.sqrt(np.mean(nz ** 2)), rms_noise_lo=np.sqrt(np.mean(nz[hi == 0] ** 2)) if (hi == 0).any() else np.nan,
                      rms_noise_hi=np.sqrt(np.mean(nz[hi == 1] ** 2)) if (hi == 1).any() else np.nan,
                      max_abs_noise=np.abs(nz).max(), n_outlier60=int(np.sum(np.abs(nz) > 60)), start_hi=hi[0]))
SP_ = pd.DataFrame(props)

# ---------- 3. score variance decomposition ----------
d = B[['sub', 'seq', 'block', 'score']].copy()
d['res_dummy'] = 1
d['sub_f'] = 's' + d['sub'].astype(str); d['seq_f'] = 'q' + d['seq'].astype(str)
# (a) crossed random effects via MixedLM variance components (single group)
vc = {'sub': '0 + sub_f', 'seq': '0 + seq_f'}
mm = sm.MixedLM.from_formula('score ~ 1', groups='res_dummy', vc_formula=vc, re_formula='0', data=d).fit(reml=True)
vcomp = dict(zip(mm.model.exog_vc.names, mm.vcomp)); vres = mm.scale
tot = sum(vcomp.values()) + vres
print('crossed RE variance components:', {k: round(v, 1) for k, v in vcomp.items()}, 'resid', round(vres, 1))
shares = dict(participant=vcomp['sub'] / tot, sequence=vcomp['seq'] / tot, residual=vres / tot)
print('shares', {k: round(v, 3) for k, v in shares.items()})
# (b) with block position as fixed effect
mm2 = sm.MixedLM.from_formula('score ~ block', groups='res_dummy', vc_formula=vc, re_formula='0', data=d).fit(reml=True)
vc2 = dict(zip(mm2.model.exog_vc.names, mm2.vcomp)); tot2 = sum(vc2.values()) + mm2.scale
print('with block FE: block slope %.2f pts/block (se %.2f); shares sub %.3f seq %.3f res %.3f' %
      (mm2.fe_params['block'], mm2.bse_fe['block'], vc2['sub'] / tot2, vc2['seq'] / tot2, mm2.scale / tot2))
# (c) two-way fixed-effects ANOVA, type II and sequential SS
ols = smf.ols('score ~ sub_f + seq_f', d).fit()
a2 = sm.stats.anova_lm(ols, typ=2); print(a2)
ols_b = smf.ols('score ~ sub_f + seq_f + block', d).fit()
print('OLS block slope with sub+seq FE: %.2f (se %.2f, p=%.3g)' % (ols_b.params['block'], ols_b.bse['block'], ols_b.pvalues['block']))
# adjusted R2s
for f in ['sub_f', 'seq_f', 'sub_f+seq_f', 'sub_f+seq_f+block']:
    print(f, 'adj R2 = %.3f' % smf.ols('score ~ ' + f, d).fit().rsquared_adj)
pd.DataFrame([dict(model='crossed RE', **shares), dict(model='crossed RE + block FE', participant=vc2['sub'] / tot2, sequence=vc2['seq'] / tot2, residual=mm2.scale / tot2)]).to_csv(f'{HERE}/tables/score_variance_shares.csv', index=False)
pd.DataFrame([dict(sd_participant=np.sqrt(vcomp['sub']), sd_sequence=np.sqrt(vcomp['seq']), sd_residual=np.sqrt(vres))]).to_csv(f'{HERE}/tables/score_variance_sd.csv', index=False)

# sequence effects (fixed-effect estimates from the two-way model, centred), participant effects
seq_eff = pd.Series({s: ols.params.get(f'seq_f[T.q{s}]', 0.0) for s in SEQS}); seq_eff -= seq_eff.mean()
sub_eff = pd.Series({u: ols.params.get(f'sub_f[T.s{u}]', 0.0) for u in range(30)}); sub_eff -= sub_eff.mean()
# BLUPs
re = mm.random_effects[1]
blup_seq = pd.Series({s: re.get(f'seq[seq_f[q{s}]]', np.nan) for s in SEQS})
SP_['seq_eff_fe'] = seq_eff.values; SP_['seq_blup'] = blup_seq.values
SP_['mean_score'] = [SCORE[BY_SEQ[s]].mean() for s in SEQS]
SP_.to_csv(f'{HERE}/tables/sequence_properties.csv', index=False)
print(SP_.describe().round(2).T.to_string())
# which properties predict the sequence effect (FE estimate)?
cors = []
for c in ['frac_hi', 'n_switch', 'path_len', 'rms_step', 'rms_noise', 'rms_noise_lo', 'rms_noise_hi', 'max_abs_noise', 'n_outlier60', 'net_disp']:
    r, p = stats.spearmanr(SP_[c], SP_.seq_eff_fe, nan_policy='omit'); rp, pp = stats.pearsonr(SP_[c].fillna(SP_[c].mean()), SP_.seq_eff_fe)
    cors.append(dict(prop=c, spearman=r, p_spearman=p, pearson=rp))
CO = pd.DataFrame(cors); CO.to_csv(f'{HERE}/tables/seq_effect_correlates.csv', index=False); print(CO.round(3))
X = SP_[['frac_hi', 'n_switch', 'rms_step', 'rms_noise_lo', 'rms_noise_hi']].copy()
X = X.fillna(X.mean())
mreg = sm.OLS(SP_.seq_eff_fe, sm.add_constant((X - X.mean()) / X.std())).fit(); print(mreg.summary().tables[1], 'R2', mreg.rsquared)
mreg2 = sm.OLS(SP_.seq_eff_fe, sm.add_constant(SP_[['frac_hi']])).fit(); print('frac_hi only R2 %.3f slope %.1f pts per unit' % (mreg2.rsquared, mreg2.params['frac_hi']))
open(f'{HERE}/tables/seq_effect_regression.txt', 'w').write(str(mreg.summary()) + f'\n\nfrac_hi only: R2={mreg2.rsquared:.3f}, slope={mreg2.params["frac_hi"]:.1f}\n')
# reliability of the sequence effect: split-half across viewers
rng = np.random.default_rng(0); sh = []
for rep in range(200):
    a, b2 = [], []
    for s in SEQS:
        bl = BY_SEQ[s]
        if len(bl) < 4: continue
        res_ = SCORE[bl] - sub_eff.values[SUB[bl]]
        p = rng.permutation(len(bl)); h = len(bl) // 2
        a.append(res_[p[:h]].mean()); b2.append(res_[p[h:2 * h]].mean())
    sh.append(np.corrcoef(a, b2)[0, 1])
print('split-half reliability of participant-adjusted sequence means (seqs n>=4): r = %.3f [%.3f, %.3f]' % (np.mean(sh), *np.percentile(sh, [2.5, 97.5])))

# ---------- 4. luck of the draw ----------
luck = []
for u in range(30):
    bl = np.where(SUB == u)[0]
    luck.append(dict(sub=u, raw_mean=SCORE[bl].mean(), seq_luck=seq_eff.values[SEQ_ID[bl]].mean(), sub_eff=sub_eff[u],
                     total=SCORE[bl].sum(), pounds=B.loc[bl, 'pounds'].sum(), frac_hi_drawn=np.mean([HI[b].mean() for b in bl])))
LU = pd.DataFrame(luck)
LU['adj_mean'] = LU.raw_mean - LU.seq_luck
LU['rank_raw'] = LU.raw_mean.rank(ascending=False); LU['rank_adj'] = LU.adj_mean.rank(ascending=False)
LU.to_csv(f'{HERE}/tables/sequence_luck_per_sub.csv', index=False)
print('seq luck per participant (mean points/block): sd %.2f, range %.1f..%.1f; total over 15 blocks range %.0f..%.0f points = £%.3f..£%.3f'
      % (LU.seq_luck.std(), LU.seq_luck.min(), LU.seq_luck.max(), 15 * LU.seq_luck.min(), 15 * LU.seq_luck.max(), 15 * LU.seq_luck.min() * 0.0005, 15 * LU.seq_luck.max() * 0.0005))
print('sd of raw participant mean score %.2f; share of between-participant variance due to luck: %.3f' % (LU.raw_mean.std(), LU.seq_luck.var() / LU.raw_mean.var()))
print('spearman raw vs adjusted rank %.3f; max |rank change| %d; median |rank change| %.1f' %
      (stats.spearmanr(LU.raw_mean, LU.adj_mean)[0], np.abs(LU.rank_raw - LU.rank_adj).max(), np.median(np.abs(LU.rank_raw - LU.rank_adj))))
print('expected luck sd if sequences drawn at random: sd(seq_eff)/sqrt(15) = %.2f' % (seq_eff.std() / np.sqrt(15)))
print('total pounds check:', B.groupby('sub').pounds.sum().describe().round(3).to_dict())

# ---------- 5. block-position at fixed stimulus ----------
# within-sequence: residual score (minus participant effect) vs block position, with sequence FE
d['score_minus_sub'] = d.score - sub_eff.values[d['sub']]
m5 = smf.ols('score ~ seq_f + block', d).fit()
print('seq FE only, block slope %.2f (se %.2f)' % (m5.params['block'], m5.bse['block']))
# per participant slope of sequence-adjusted score on block (participant = unit)
d['score_adj_seq'] = d.score - seq_eff.values[d['seq']]
sl = d.groupby('sub').apply(lambda q: np.polyfit(q.block, q.score_adj_seq, 1)[0])
sl_raw = d.groupby('sub').apply(lambda q: np.polyfit(q.block, q.score, 1)[0])
print('per-sub slope of seq-adjusted score on block: %.2f ± %.2f pts/block (t=%.2f p=%.3g); raw slope %.2f ± %.2f'
      % (sl.mean(), sem(sl), *stats.ttest_1samp(sl, 0), sl_raw.mean(), sem(sl_raw)))
# pairs on same sequence: later viewer minus earlier viewer, adjusted for participant effects
pp = []
for s in SEQS:
    bl = BY_SEQ[s]
    for i in bl:
        for j in bl:
            if BLK[i] < BLK[j]:
                pp.append(dict(gap=BLK[j] - BLK[i], dscore=(SCORE[j] - sub_eff[SUB[j]]) - (SCORE[i] - sub_eff[SUB[i]]),
                               dscore_raw=SCORE[j] - SCORE[i]))
PP = pd.DataFrame(pp)
print(PP.groupby(pd.cut(PP.gap, [0, 3, 7, 11, 14])).agg(n=('dscore', 'size'), mean=('dscore', 'mean'), raw=('dscore_raw', 'mean')).round(2))
pd.DataFrame(dict(slope_adj=sl, slope_raw=sl_raw)).to_csv(f'{HERE}/tables/block_slope_per_sub.csv')
# how were sequences assigned to block positions? (is position confounded with seq difficulty?)
print('corr(block position, seq effect) over blocks: r=%.3f' % np.corrcoef(BLK, seq_eff.values[SEQ_ID])[0, 1])
print('seq id vs block: ', np.corrcoef(BLK, SEQ_ID)[0, 1])

# ---------- 4b. luck with shrunken (BLUP) and leave-one-out sequence effects ----------
blup = blup_seq.fillna(0).values
LU['seq_luck_blup'] = [blup[SEQ_ID[SUB == u]].mean() for u in range(30)]
loo_eff = np.zeros(NB)
for b in range(NB):
    o = [x for x in BY_SEQ[SEQ_ID[b]] if x != b]
    if o:
        loo_eff[b] = np.mean([SCORE[x] - sub_eff[SUB[x]] for x in o]) - (SCORE.mean())
LU['seq_luck_loo'] = [loo_eff[SUB == u].mean() for u in range(30)]
LU['adj_mean_blup'] = LU.raw_mean - LU.seq_luck_blup
LU['rank_adj_blup'] = LU.adj_mean_blup.rank(ascending=False)
LU.to_csv(f'{HERE}/tables/sequence_luck_per_sub.csv', index=False)
for c in ['seq_luck', 'seq_luck_blup', 'seq_luck_loo']:
    print('%s: sd %.2f, range %.1f..%.1f pts/block; share of var(raw mean) %.3f; corr with raw mean %.2f' %
          (c, LU[c].std(), LU[c].min(), LU[c].max(), LU[c].var() / LU.raw_mean.var(), np.corrcoef(LU[c], LU.raw_mean)[0, 1]))
print('BLUP-adjusted: spearman %.3f, max |rank change| %d, median %.1f' % (stats.spearmanr(LU.raw_mean, LU.adj_mean_blup)[0],
      np.abs(LU.rank_raw - LU.rank_adj_blup).max(), np.median(np.abs(LU.rank_raw - LU.rank_adj_blup))))
print('BLUP luck in pounds over the session: %.3f .. %.3f' % (15 * LU.seq_luck_blup.min() * 0.0005, 15 * LU.seq_luck_blup.max() * 0.0005))
print('corr frac_hi drawn vs blup luck: %.2f' % np.corrcoef(LU.frac_hi_drawn, LU.seq_luck_blup)[0, 1])
