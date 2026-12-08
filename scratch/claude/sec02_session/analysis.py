"""Section 02: session timeline from event logs. Writes tables/*.csv and prints all reported numbers."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
import statsmodels.formula.api as smf
OUT = f'{WORK}/sec02_session'
E = load_events(); T, B = load()
sid2sub = T.drop_duplicates('sub').set_index('sub_id')['sub'].to_dict()
KEY = ['D', 'D', 'A', 'C']
def pr(*a): print(*a)

# ---------------- event schema ----------------
rows = []
for s, e in E.items():
    for k, vv in e.items():
        for t, v in vv: rows.append((sid2sub[s], k, t, v))
EV = pd.DataFrame(rows, columns=['sub', 'event', 't_ms', 'value'])
cnt = EV.groupby(['event', 'sub']).size().unstack(0).fillna(0)
schema = cnt.agg(['min', 'median', 'max', 'sum']).T
pr('=== event counts per participant\n', schema)
schema.to_csv(f'{OUT}/tables/event_counts.csv')

# ordering / integrity
issues = []
for s, e in E.items():
    seq = sorted([(t, k) for k, vv in e.items() for t, v in vv])
    order = [k for t, k in seq]
    sb = e['startBlock']; fb = e['finishBlock']
    ok = [v for _, v in sb] == list(range(15)) and [v for _, v in fb] == list(range(15))
    for i in range(15):
        if fb[i][0] <= sb[i][0]: issues.append((s, 'neg dur', i))
        if i and sb[i][0] <= fb[i - 1][0]: issues.append((s, 'overlap', i))
    if not ok: issues.append((s, 'block index', None))
    for k, vv in e.items():
        ts = [t for t, _ in vv]
        if ts != sorted(ts): issues.append((s, 'unsorted', k))
        if len(set(ts)) != len(ts): issues.append((s, 'dup time', k))
    # expected order: consent < accept < startInstr < all view/quiz < startBlock0
    if not (e['startConsent'][0][0] < e['didAcceptConsent'][0][0] < e['startInstructions'][0][0] <=
            min(t for t, _ in e['viewInstruction']) and max(t for t, _ in e['viewInstruction']) < sb[0][0]
            and max(t for t, _ in e['submitQuizAnswers']) < sb[0][0]): issues.append((s, 'phase order', None))
pr('integrity issues:', issues)
# exact-duplicate events (same type, value, time) and timer resolution
ts = EV.t_ms.values
pr('n events', len(EV), 'min t', ts.min())
frac = np.round(ts % 1, 4)
per = EV.assign(isint=np.isclose(EV.t_ms % 1, 0) | np.isclose(EV.t_ms % 1, 1)).groupby('sub').isint.mean()
pr('fraction of integer-ms timestamps per participant:', per.round(2).to_dict())
dec = np.round((ts * 10) % 1, 3); dec = np.minimum(dec, 1 - dec)
pr('max deviation from 0.1-ms grid among non-integer-only subs:', dec[~EV['sub'].isin(per[per > .99].index)].max())

# ---------------- per-participant timeline ----------------
P = []
PAGE = []   # page dwell rows
for s, e in E.items():
    sub = sid2sub[s]
    t0 = e['startConsent'][0][0]; acc = e['didAcceptConsent'][0][0]; si = e['startInstructions'][0][0]
    v = e['viewInstruction']; q = e['submitQuizAnswers']; sb = e['startBlock']; fb = e['finishBlock']
    # merged page visit list: (t, page) with page 0 at startInstructions
    vis = [(si, 0)] + [(t, p) for t, p in v]
    nxt_t = [vis[i + 1][0] for i in range(len(vis) - 1)] + [sb[0][0]]
    # quiz submit splits the visit after page 12: dwell on page 12 runs until submit
    qts = [t for t, _ in q]
    for i, (t, p) in enumerate(vis):
        end = nxt_t[i]
        if p == 12:
            qs = [qq for qq in qts if t < qq <= end]
            if qs: end = qs[0]
        PAGE.append(dict(sub=sub, page=p, t=t, dwell=(end - t) / 1000, rep=(i > 0 and vis[i - 1][1] == p),
                         attempt=sum(qq < t for qq in qts)))
    # backward navigation (excluding quiz-fail resets to page 0)
    pages = [p for _, p in vis]
    back = sum(1 for a, b in zip(pages[:-1], pages[1:]) if b < a and not (a == 12 and b == 0))
    sameRep = sum(1 for a, b in zip(pages[:-1], pages[1:]) if a == b)
    dur = np.array([(f - st) / 1000 for (st, _), (f, _) in zip(sb, fb)])
    brk = np.array([(sb[i + 1][0] - fb[i][0]) / 1000 for i in range(14)])
    ans = [a for _, a in q]
    P.append(dict(sub=sub, sub_id=s, t_consent_start=t0 / 1000, consent=(acc - t0) / 1000, acc_to_instr=(si - acc) / 1000,
                  instr_first=(qts[0] - si) / 1000, instr_total=(qts[-1] - si) / 1000,
                  quiz_to_block1=(sb[0][0] - qts[-1]) / 1000, n_quiz=len(q), n_views=len(v), n_back=back, n_samepage_rep=sameRep,
                  first_pass=int(ans[0] == KEY), n_answers_first=len(ans[0]),
                  mean_block=dur.mean(), sd_block=dur.std(ddof=1), min_block=dur.min(), max_block=dur.max(), block1=dur[0],
                  task_time=(fb[-1][0] - sb[0][0]) / 1000, break_total=brk.sum(), break_median=np.median(brk), break_max=brk.max(),
                  session=(fb[-1][0]) / 1000, pre_task=(sb[0][0]) / 1000,
                  last_ok=int(ans[-1] == KEY)))
P = pd.DataFrame(P).sort_values('sub').reset_index(drop=True)
PAGE = pd.DataFrame(PAGE)
pr('\n=== participant timeline summary (s)')
desc = P.drop(columns=['sub', 'sub_id']).describe(percentiles=[.25, .5, .75]).T
pr(desc.round(2))

# block-level table
BL = []
for s, e in E.items():
    sb = e['startBlock']; fb = e['finishBlock']
    for i in range(15):
        BL.append(dict(sub=sid2sub[s], block=i, start=sb[i][0] / 1000, finish=fb[i][0] / 1000,
                       dur=(fb[i][0] - sb[i][0]) / 1000, brk_before=(sb[i][0] - fb[i - 1][0]) / 1000 if i else np.nan))
BL = pd.DataFrame(BL)
BL['spt'] = BL.dur / 100
# behaviour per block
T['still'] = (T.upd_c.abs() < 0.01).astype(float); T.loc[T.upd_c.isna(), 'still'] = np.nan
T['absupd'] = T.upd_c.abs()
beh = T.groupby(['sub', 'block']).agg(hit=('hit', 'mean'), large=('large', 'mean'), still=('still', 'mean'),
                                       absupd=('absupd', 'mean'), points=('points', 'sum'), abserr=('err_mean', lambda x: np.abs(x).mean())).reset_index()
BL = BL.merge(beh, on=['sub', 'block']).merge(B[['sub', 'block', 'score']], on=['sub', 'block'])
assert np.allclose(BL.score, 110 + BL.points)
dev = T.groupby('sub').on_grid.mean()
P['kbd'] = (P['sub'].map(dev) > .5).astype(int)
BL['kbd'] = BL['sub'].map(P.set_index('sub').kbd)
BL.to_csv(f'{OUT}/tables/blocks_timing_behaviour.csv', index=False)
PAGE.to_csv(f'{OUT}/tables/instruction_page_visits.csv', index=False)

# ---------------- headline numbers ----------------
m = P.mean_block
pr('\nmean block duration over participants: mean %.1f s, sd %.1f, sem %.2f, median %.1f, range %.1f-%.1f' %
   (m.mean(), m.std(), sem(m), m.median(), m.min(), m.max()))
pr('pooled over 450 blocks: mean %.1f sd %.1f median %.1f min %.1f max %.1f' % (BL.dur.mean(), BL.dur.std(), BL.dur.median(), BL.dur.min(), BL.dur.max()))
pr('s/trial per participant: mean %.3f, median %.3f, range %.3f-%.3f' % ((m / 100).mean(), (m / 100).median(), (m / 100).min(), (m / 100).max()))
pr('session (page load->last finish) min: mean %.1f sd %.1f median %.1f range %.1f-%.1f' % tuple(x / 60 for x in (P.session.mean(), P.session.std(), P.session.median(), P.session.min(), P.session.max())))
pr('pre-task (page load->block1) min: mean %.1f median %.1f range %.1f-%.1f' % tuple(x / 60 for x in (P.pre_task.mean(), P.pre_task.median(), P.pre_task.min(), P.pre_task.max())))
pr('task (block1 start->block15 finish) min: mean %.1f median %.1f range %.1f-%.1f' % tuple(x / 60 for x in (P.task_time.mean(), P.task_time.median(), P.task_time.min(), P.task_time.max())))
pr('consent s: median %.1f range %.1f-%.1f; startConsent after load: median %.2f s range %.2f-%.2f' % (P.consent.median(), P.consent.min(), P.consent.max(), P.t_consent_start.median(), P.t_consent_start.min(), P.t_consent_start.max()))
pr('instr first pass min: median %.1f IQR %.1f-%.1f range %.1f-%.1f' % tuple(x / 60 for x in (P.instr_first.median(), *P.instr_first.quantile([.25, .75]), P.instr_first.min(), P.instr_first.max())))
pr('instr total min: median %.1f range %.1f-%.1f' % tuple(x / 60 for x in (P.instr_total.median(), P.instr_total.min(), P.instr_total.max())))
pr('quiz->block1 s: median %.1f range %.1f-%.1f' % (P.quiz_to_block1.median(), P.quiz_to_block1.min(), P.quiz_to_block1.max()))
pr('n quiz attempts distribution', P.n_quiz.value_counts().sort_index().to_dict(), 'first-pass rate', P.first_pass.mean(), 'all final=key', P.last_ok.all())
pr('n_back (non-reset backward page moves) counts:', P.n_back.value_counts().sort_index().to_dict())
pr('breaks pooled (420): median %.1f s, mean %.1f, IQR %.1f-%.1f, max %.1f; >60s: %d, >120s: %d, >300 s %d' % (
   np.nanmedian(BL.brk_before), np.nanmean(BL.brk_before), *np.nanpercentile(BL.brk_before, [25, 75]), np.nanmax(BL.brk_before),
   (BL.brk_before > 60).sum(), (BL.brk_before > 120).sum(), (BL.brk_before > 300).sum()))
pr('breaks min %.2f s; < 3 s: %d' % (np.nanmin(BL.brk_before), (BL.brk_before < 3).sum()))
pr('longest breaks:\n', BL.nlargest(6, 'brk_before')[['sub', 'block', 'brk_before']])
pr('fastest/slowest blocks:\n', BL.nsmallest(5, 'dur')[['sub', 'block', 'dur', 'score', 'still', 'large']], '\n', BL.nlargest(5, 'dur')[['sub', 'block', 'dur', 'score']])

# per-page dwell: merge consecutive same-page events into one visit
PAGE['visit'] = (~PAGE.rep).cumsum()
V = PAGE.groupby(['sub', 'visit']).agg(page=('page', 'first'), dwell=('dwell', 'sum'), attempt=('attempt', 'first'), nlog=('page', 'size')).reset_index()
first = V[V.attempt == 0].groupby(['sub', 'page']).dwell.sum().unstack()
pg = pd.DataFrame({'median_s_first_pass': first.median(), 'q25': first.quantile(.25), 'q75': first.quantile(.75),
                   'n_logs_per_visit_median': V[V.attempt == 0].groupby('page').nlog.median(),
                   'n_logs_per_visit_max': V.groupby('page').nlog.max(),
                   'median_s_review_per_attempt': V[V.attempt > 0].groupby(['sub', 'attempt', 'page']).dwell.sum().groupby('page').median()})
pr('\n=== per-page dwell (s)\n', pg.round(1)); pg.to_csv(f'{OUT}/tables/page_dwell.csv')
rep = PAGE[PAGE.rep]
pr('same-page re-logs: n %d, %% of all view logs %.1f, pages %s, gap median %.3f s, %% <0.5 s %.1f' % (len(rep), 100 * len(rep) / len(PAGE[PAGE.page.ne(0) | PAGE.t.ne(0)]),
   rep.page.value_counts().to_dict(), PAGE.dwell.shift()[PAGE.rep].median(), 100 * (PAGE.dwell.shift()[PAGE.rep] < .5).mean()))
pr('page-12 (quiz page) dwell by attempt, median s:', V[V.page == 12].groupby('attempt').dwell.median().round(1).head(4).to_dict())

# quiz answers
QA = []
for s, e in E.items():
    for k, (t, a) in enumerate(e['submitQuizAnswers']):
        QA.append(dict(sub=sid2sub[s], attempt=k + 1, answers=''.join(a), n=len(a), **{f'q{j+1}': (a[j] if j < len(a) else '') for j in range(4)}))
QA = pd.DataFrame(QA); QA.to_csv(f'{OUT}/tables/quiz_attempts.csv', index=False)
fails = QA[QA.answers != ''.join(KEY)]
pr('\nfailed submissions', len(fails), 'of', len(QA), 'by', fails['sub'].nunique(), 'participants')
for j in range(4):
    pr(f'Q{j+1}: wrong in %d of failed submissions; wrong answers %s; participants ever wrong %d; wrong on first attempt %d' % (
        (fails[f'q{j+1}'] != KEY[j]).sum(), fails[f'q{j+1}'][fails[f'q{j+1}'] != KEY[j]].value_counts().to_dict(),
        fails[fails[f'q{j+1}'] != KEY[j]]['sub'].nunique(), (QA[QA.attempt == 1][f'q{j+1}'] != KEY[j]).sum()))
nwrong = fails.apply(lambda r: sum(r[f'q{j+1}'] != KEY[j] for j in range(4)), axis=1)
pr('n wrong per failed submission', nwrong.value_counts().to_dict())
pr('first-attempt answer patterns', QA[QA.attempt == 1].answers.value_counts().to_dict())
pr('incomplete submissions', QA[QA.n < 4][['sub', 'attempt', 'answers']].values.tolist())
dup = QA.groupby('sub').apply(lambda d: sum(d.answers.iloc[i] == d.answers.iloc[i - 1] for i in range(1, len(d))))
pr('identical consecutive resubmissions', dup[dup > 0].to_dict())
pr('sub 29 attempts', QA[QA['sub'] == 29].answers.tolist())
pr('sub 29 quiz-page dwell per attempt s', V[(V['sub'] == 29) & (V.page == 12)].dwell.round(1).tolist(), 'instr total min %.1f' % (P.set_index('sub').instr_total[29] / 60))
# did people improve on previously wrong questions between attempts?  (fix rate)
fix = []
for sub, d in QA.groupby('sub'):
    for i in range(1, len(d)):
        for j in range(4):
            a, b = d.iloc[i - 1][f'q{j+1}'], d.iloc[i][f'q{j+1}']
            if a == KEY[j]: fix.append(('was_right', b == KEY[j], sub))
            else: fix.append(('was_wrong', b == KEY[j], sub))
fix = pd.DataFrame(fix, columns=['prev', 'now_right', 'sub'])
pr('transition: P(right now | prev right) = %.2f (n %d), P(right now | prev wrong) = %.2f (n %d)' % (
    fix[fix.prev == 'was_right'].now_right.mean(), (fix.prev == 'was_right').sum(), fix[fix.prev == 'was_wrong'].now_right.mean(), (fix.prev == 'was_wrong').sum()))
fx = fix[fix['sub'] != 29]
pr('  excluding sub 29: %.2f (n %d) / %.2f (n %d)' % (fx[fx.prev == 'was_right'].now_right.mean(), (fx.prev == 'was_right').sum(), fx[fx.prev == 'was_wrong'].now_right.mean(), (fx.prev == 'was_wrong').sum()))

# ---------------- pacing over blocks ----------------
piv = BL.pivot(index='sub', columns='block', values='spt')
pr('\nmean s/trial by block (over 30):', piv.mean().round(3).tolist())
pr('sem by block:', piv.apply(sem).round(3).tolist())
b1 = piv[0]; rest = piv.loc[:, 1:].mean(1)
t = stats.ttest_rel(b1, rest); w = stats.wilcoxon(b1, rest)
pr('block1 vs mean(2-15): %.3f vs %.3f s/trial; diff %.3f, paired t=%.2f p=%.2g, wilcoxon p=%.2g; n block1 slowest = %d' % (b1.mean(), rest.mean(), (b1 - rest).mean(), t.statistic, t.pvalue, w.pvalue, (piv.idxmax(1) == 0).sum()))
first3 = piv.loc[:, 0:2].mean(1); last3 = piv.loc[:, 12:14].mean(1)
t = stats.ttest_rel(first3, last3)
pr('blocks1-3 vs 13-15: %.3f vs %.3f, ratio %.2f, paired t=%.2f p=%.2g, n faster at end %d/30' % (first3.mean(), last3.mean(), (last3 / first3).mean(), t.statistic, t.pvalue, (last3 < first3).sum()))
slopes = np.array([np.polyfit(np.arange(15), np.log(piv.loc[s].values), 1)[0] for s in piv.index])
pr('per-participant log-pace slope per block: mean %.4f (%.1f%%/block), CI %s, n negative %d' % (slopes.mean(), 100 * (np.exp(slopes.mean()) - 1), boot_ci(slopes), (slopes < 0).sum()))
# between vs within variance of pace
lp = np.log(piv)
icc_between = lp.mean(1).var(ddof=1); within = lp.sub(lp.mean(1), axis=0).values.var(ddof=1)
pr('log pace variance: between-participant (of means) %.4f, within %.4f' % (icc_between, within))
pr('participant mean s/trial SD %.3f; CV of block durations within participant median %.3f' % ((m / 100).std(), (P.sd_block / P.mean_block).median()))

# ---------------- pace vs behaviour (between participants) ----------------
SP = BL.groupby('sub')[['spt', 'score', 'hit', 'large', 'still', 'absupd', 'abserr']].mean()
SP = SP.join(P.set_index('sub')[['kbd', 'instr_first', 'instr_total', 'n_quiz', 'consent', 'break_median', 'first_pass']])
SP.to_csv(f'{OUT}/tables/participant_summary.csv')
pr('\n=== between-participant Spearman correlations with s/trial (n=30)')
for c in ['score', 'hit', 'large', 'still', 'absupd', 'abserr', 'instr_first', 'n_quiz', 'break_median']:
    r, p = stats.spearmanr(SP.spt, SP[c]); rp, pp = stats.pearsonr(SP.spt, SP[c])
    pr(f'  {c}: rho={r:.2f} p={p:.3f}  (pearson r={rp:.2f} p={pp:.3f})')
k = SP[SP.kbd == 1]; mo = SP[SP.kbd == 0]
pr('keyboard n=%d mouse n=%d' % (len(k), len(mo)))
for c in ['spt', 'score', 'hit', 'large', 'still', 'absupd', 'instr_first']:
    u = stats.mannwhitneyu(k[c], mo[c]); tt = stats.ttest_ind(k[c], mo[c], equal_var=False)
    pr(f'  {c}: kbd {k[c].mean():.3f}±{sem(k[c]):.3f}  mouse {mo[c].mean():.3f}±{sem(mo[c]):.3f}  MWU p={u.pvalue:.3f} welch p={tt.pvalue:.3f}')
# partial: pace -> score controlling device
fit = smf.ols('score ~ spt + kbd', SP).fit(); pr('OLS score ~ spt + kbd:', fit.params.round(2).to_dict(), 'p', fit.pvalues.round(3).to_dict())
pr('\n=== instruction/quiz predictors of performance (spearman, n=30)')
for c in ['instr_first', 'instr_total', 'n_quiz', 'consent']:
    for y in ['score', 'hit', 'large', 'spt']:
        r, p = stats.spearmanr(SP[c], SP[y]); pr(f'  {c} vs {y}: rho={r:.2f} p={p:.3f}')
pass1 = SP[SP.first_pass == 1]; fail1 = SP[SP.first_pass == 0]
pr('score first-pass (n=%d) %.1f±%.1f vs needed retry (n=%d) %.1f±%.1f, MWU p=%.3f' % (len(pass1), pass1.score.mean(), sem(pass1.score), len(fail1), fail1.score.mean(), sem(fail1.score), stats.mannwhitneyu(pass1.score, fail1.score).pvalue))
pr('sub 29 rank of score (1=best):', SP.score.rank(ascending=False)[29], 'score', SP.score[29].round(1), 'spt', SP.spt[29].round(3))

# ---------------- within-participant speed-accuracy ----------------
pr('\n=== within-participant: block outcome ~ log pace (demeaned) + block (linear), per-participant slopes')
BL['lspt'] = np.log(BL.spt)
WS = {}
for y in ['score', 'hit', 'large', 'still', 'absupd', 'abserr']:
    sl = []
    for s, d in BL.groupby('sub'):
        X = np.column_stack([np.ones(15), (d.lspt - d.lspt.mean()) / d.lspt.std(), d.block])
        sl.append(np.linalg.lstsq(X, d[y].values, rcond=None)[0][1])
    sl = np.array(sl); WS[y] = sl
    tt = stats.ttest_1samp(sl, 0)
    pr(f'  {y}: mean slope per +1 SD of within-participant log pace = {sl.mean():.4f}, CI {np.round(boot_ci(sl), 4)}, t={tt.statistic:.2f} p={tt.pvalue:.3f}, n>0 {np.sum(sl > 0)}')
# mixed model check for score
mm = smf.mixedlm('score ~ lspt_c + block', BL.assign(lspt_c=BL.lspt - BL.groupby('sub').lspt.transform('mean')), groups='sub', re_formula='1').fit()
pr('mixedlm score ~ within log pace + block:', mm.params.round(2).to_dict(), 'p', mm.pvalues.round(4).to_dict())
# also with block as categorical
mm2 = smf.mixedlm('score ~ lspt_c + C(block)', BL.assign(lspt_c=BL.lspt - BL.groupby('sub').lspt.transform('mean')), groups='sub').fit()
pr('mixedlm with block dummies: lspt_c coef %.1f p %.4f' % (mm2.params['lspt_c'], mm2.pvalues['lspt_c']))
# hsd composition of a block could drive both pace and score: fraction high-variance trials
hi = T.groupby(['sub', 'block']).hi.mean().rename('frac_hi').reset_index(); BL = BL.merge(hi, on=['sub', 'block'])
BLc = BL.assign(lspt_c=BL.lspt - BL.groupby('sub').lspt.transform('mean'))
mm3 = smf.mixedlm('score ~ lspt_c + block + frac_hi', BLc, groups='sub').fit()
pr('mixedlm + frac_hi: ', mm3.params.round(2).to_dict(), 'p', mm3.pvalues.round(4).to_dict())
mm4 = smf.mixedlm('lspt_c ~ frac_hi + block', BLc, groups='sub').fit()
pr('within log pace ~ frac_hi + block:', mm4.params.round(4).to_dict(), 'p', mm4.pvalues.round(4).to_dict())
# sequence difficulty: same seq is seen by several participants; does seq predict pace?
seqm = BL.merge(B[['sub', 'block', 'seq']], on=['sub', 'block'])
seqm['lspt_c'] = seqm.lspt - seqm.groupby('sub').lspt.transform('mean')
g = seqm.groupby('seq').lspt_c.agg(['mean', 'size'])
pr('seq-level mean within-participant log pace: SD across seqs %.4f (n seqs %d, mean viewers %.1f)' % (g['mean'].std(), len(g), g['size'].mean()))
# permutation: shuffle seq labels
rng = np.random.default_rng(0); null = []
for _ in range(500):
    sh = seqm.lspt_c.values[rng.permutation(len(seqm))]
    null.append(pd.Series(sh).groupby(seqm.seq.values).mean().std())
pr('  permutation null SD %.4f [95%% %.4f], p=%.3f' % (np.mean(null), np.percentile(null, 95), np.mean(np.array(null) >= g['mean'].std())))
BL.to_csv(f'{OUT}/tables/blocks_timing_behaviour.csv', index=False)

# ---------------- breaks and fatigue ----------------
pr('\n=== breaks: break length before block vs. that block (within participant)')
BB = BLc[BLc.block > 0].copy()
BB['lbrk'] = np.log(BB.brk_before)
BB['lbrk_c'] = BB.lbrk - BB.groupby('sub').lbrk.transform('mean')
BB['score_c'] = BB.score - BB.groupby('sub').score.transform('mean')
for y in ['score', 'lspt_c', 'hit', 'large']:
    f = smf.mixedlm(f'{y} ~ lbrk_c + block', BB, groups='sub').fit()
    pr(f'  {y} ~ log break (within) + block: coef {f.params["lbrk_c"]:.4f} p {f.pvalues["lbrk_c"]:.3f}')
pr('break length vs block number: median break by block', BL.groupby('block').brk_before.median().round(1).tolist()[1:])
rs = [stats.spearmanr(d.block, d.brk_before).statistic for s, d in BL[BL.block > 0].groupby('sub')]
pr('  per-participant spearman(block, break): mean %.2f, t p=%.3f' % (np.mean(rs), stats.ttest_1samp(rs, 0).pvalue))
# blocks right after the participant's longest break vs other blocks
pl = BB.loc[BB.groupby('sub').brk_before.idxmax()]
pr('block after each participant\'s longest break: score_c mean %.1f±%.1f (t p=%.3f); longest break median %.0f s' % (pl.score_c.mean(), sem(pl.score_c), stats.ttest_1samp(pl.score_c, 0).pvalue, pl.brk_before.median()))
# score over session time vs block index: elapsed minutes since block-1 start
BL['elapsed'] = BL.groupby('sub').start.transform(lambda x: (x - x.min()) / 60)
f = smf.mixedlm('score ~ block + elapsed', BL, groups='sub').fit()
pr('score ~ block + elapsed minutes:', f.params.round(2).to_dict(), 'p', f.pvalues.round(3).to_dict(), 'corr(block,elapsed)=%.3f' % np.corrcoef(BL.block, BL.elapsed)[0, 1])
# first-half/second-half score
pr('score blocks 1-3 vs 13-15 (brief): %.1f vs %.1f' % (BL[BL.block < 3].groupby('sub').score.mean().mean(), BL[BL.block > 11].groupby('sub').score.mean().mean()))
P.to_csv(f'{OUT}/tables/participant_timeline.csv', index=False)
