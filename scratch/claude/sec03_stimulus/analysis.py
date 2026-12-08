"""Section 03: statistics of the 100 realised stimulus sequences vs the nominal generative process.
Writes tables/*.csv and results.json (every number quoted in findings.md comes from here)."""
import json
from seqlib import *

rng = np.random.default_rng(3)
S, T, B = seqs()
HM, U, H, O = arrays(S)
R = {}
out = lambda k, v: R.__setitem__(k, v if not isinstance(v, (np.floating, np.integer)) else v.item())

# ---------------------------------------------------------------- 0. identity checks
copies = []
for (s, b), d in T.groupby(['sub', 'block']):
    k = d.seq.iloc[0]
    copies.append(np.allclose(d[['obs', 'hmean', 'hsd']].values, S[S.seq == k][['obs', 'hmean', 'hsd']].values))
out('copies_identical', bool(all(copies)))
nsub = T.groupby('seq')['sub'].nunique()
out('seq_copies_counts', nsub.value_counts().sort_index().to_dict())
out('seq_copies_var', nsub.var())
# random allocation reference: each participant draws 15 of 100 without replacement -> Binomial(30, .15)
out('seq_copies_binom_var', 30 * .15 * .85)
# do two sequences share an identical regime vector or hmean path?
hs = [tuple(h) for h in H]
out('n_unique_regime_vectors', len(set(hs)))
out('n_unique_hmean_paths', len(set(tuple(np.diff(u)) for u in U)))
# block position x sequence property
fh = H.mean(1) == RHI
Bk = B.copy(); Bk['frac_hi'] = (H == RHI).mean(1)[Bk.seq.values]
out('blockpos_frac_hi_spearman', list(stats.spearmanr(Bk.block, Bk.frac_hi)))
out('obs_is_continuous', float((S.obs % 1 != 0).mean()))
out('hmean_is_integer', float((S.hmean % 1 == 0).mean()))

# ---------------------------------------------------------------- 1. the mean walk
d = np.diff(U, axis=1)  # integer steps, 100 x 99
dv = d.ravel()
out('step_n', dv.size)
out('step_mean', dv.mean()); out('step_sd', dv.std(ddof=1))
out('step_skew', stats.skew(dv)); out('step_exkurt', stats.kurtosis(dv))
out('step_absmax', np.abs(dv).max())
out('step_n_abs_gt45', int((np.abs(dv) > 45).sum())); out('step_exp_abs_gt45', dv.size * 2 * stats.norm.sf(3))
out('step_frac_zero', float((dv == 0).mean()))
sdp = np.sqrt(Q ** 2 + 1 / 6)
out('step_exp_frac_zero', stats.norm.cdf(.5 / sdp) - stats.norm.cdf(-.5 / sdp))
# chi-square vs rounded-walk Normal(0, sqrt(225+1/6)) increments, bins of 5 deg, tails merged
edges = np.r_[-np.inf, np.arange(-42.5, 43, 5), np.inf]
obs_c = np.histogram(dv, edges)[0]
exp_c = dv.size * np.diff(stats.norm.cdf(edges, 0, sdp))
chi = ((obs_c - exp_c) ** 2 / exp_c).sum()
out('step_chi2', chi); out('step_chi2_df', len(obs_c) - 1); out('step_chi2_p', stats.chi2.sf(chi, len(obs_c) - 1))
# jittered KS / Shapiro-type check on continuous version
dj = dv + rng.uniform(-.5, .5, dv.size)
out('step_ks_p', stats.kstest(dj / np.sqrt(sdp ** 2 + 1 / 12), 'norm').pvalue)
per_seq_sd = d.std(1, ddof=1)
out('step_sd_per_seq_range', [per_seq_sd.min(), per_seq_sd.max()])
out('step_sd_per_seq_sd', per_seq_sd.std(ddof=1)); out('step_sd_per_seq_sd_theory', Q / np.sqrt(2 * 98))
out('step_sd_per_seq_mean', per_seq_sd.mean())
# max |step| reference from simulation
mx = [np.abs(np.diff(sim_walk(100, rng), axis=1)).max() for _ in range(500)]
out('step_absmax_sim_q', list(np.percentile(mx, [2.5, 50, 97.5])))


def acf_within(X, lags):
    X = X - X.mean()
    v = (X ** 2).mean()
    return [float((X[:, :-L] * X[:, L:]).mean() / v) for L in lags]


lags = list(range(1, 11))
out('step_acf', acf_within(d.astype(float), lags))
out('absstep_acf', acf_within(np.abs(d).astype(float), lags))
out('acf_se', 1 / np.sqrt(d[:, :-1].size))
# step size vs regime (regime of the trial the step leads into)
Hs = H[:, 1:]
out('step_sd_lo', d[Hs == RLO].std(ddof=1)); out('step_sd_hi', d[Hs == RHI].std(ddof=1))
out('step_levene_p', stats.levene(d[Hs == RLO], d[Hs == RHI]).pvalue)
sw = H[:, 1:] != H[:, :-1]
out('step_sd_at_switch', d[sw].std(ddof=1)); out('n_switch_steps', int(sw.sum()))
out('step_sd_not_switch', d[~sw].std(ddof=1))
out('step_corr_abs_with_hsd', stats.spearmanr(np.abs(d).ravel(), Hs.ravel()).statistic)

# displacement
net = U[:, -1] - U[:, 0]
path = np.abs(d).sum(1)
rng_cov = U.max(1) - U.min(1)
out('net_sd', net.std(ddof=1)); out('net_sd_theory', Q * np.sqrt(99))
out('net_absmax', np.abs(net).max()); out('net_abs_median', np.median(np.abs(net)))
out('path_mean', path.mean()); out('path_theory', 99 * Q * np.sqrt(2 / np.pi))
out('path_range', [path.min(), path.max()])
out('range_median', np.median(rng_cov)); out('range_q', list(np.percentile(rng_cov, [0, 25, 75, 100])))
out('n_range_ge_360', int((rng_cov >= 360).sum())); out('n_range_ge_180', int((rng_cov >= 180).sum()))
out('n_abs_net_ge_360', int((np.abs(net) >= 360).sum()))
# raw boundary crossings (hmean jumps between ~359 and ~0 in the stored values)
cross = (np.abs(np.diff(HM, axis=1)) > 180)
out('n_seq_with_0_360_crossing', int(cross.any(1).sum())); out('n_crossings_total', int(cross.sum()))
obs_cross = np.abs(np.diff(O, axis=1)) > 180
out('n_obs_raw_jumps_gt180', int(obs_cross.sum()))
# simulated reference for range / net
Us = np.vstack([sim_walk(100, rng) for _ in range(200)])
rs = Us.max(1) - Us.min(1)
out('sim_range_median', np.median(rs)); out('sim_frac_range_ge_360', float((rs >= 360).mean()))
out('ks_range_vs_sim_p', stats.ks_2samp(rng_cov, rs).pvalue)
out('ks_net_vs_normal_p', stats.kstest(net / (Q * np.sqrt(99)), 'norm').pvalue)

# MSD vs lag
L = np.arange(1, 100)
msd = np.array([((U[:, l:] - U[:, :-l]) ** 2).mean() for l in L])
sim_msd = []
for _ in range(400):
    Ux = sim_walk(100, rng)
    sim_msd.append([((Ux[:, l:] - Ux[:, :-l]) ** 2).mean() for l in L])
sim_msd = np.array(sim_msd)
pd.DataFrame(dict(lag=L, msd=msd, theory=Q ** 2 * L, sim_lo=np.percentile(sim_msd, 2.5, 0),
                  sim_med=np.percentile(sim_msd, 50, 0), sim_hi=np.percentile(sim_msd, 97.5, 0))
             ).to_csv(f'{SEC}/tables/msd_vs_lag.csv', index=False)
out('msd_ratio_lag1_10_50_99', [msd[0] / 225, msd[9] / 2250, msd[49] / (225 * 50), msd[98] / (225 * 99)])
out('msd_frac_lags_outside_band', float(((msd < np.percentile(sim_msd, 2.5, 0)) | (msd > np.percentile(sim_msd, 97.5, 0))).mean()))

# drift episodes: same-sign step runs (zero steps break runs)
sgn = np.sign(d)
rl = []
for row in sgn:
    cur, n = 0, 0
    for s_ in row:
        if s_ != 0 and s_ == cur:
            n += 1
        else:
            if cur != 0: rl.append(n)
            cur, n = s_, 1
    if cur != 0: rl.append(n)
rl = np.array(rl)
out('samesign_run_mean', rl.mean()); out('samesign_run_max', int(rl.max()))
out('samesign_run_frac_ge5', float((rl >= 5).mean())); out('samesign_run_geom_frac_ge5', 0.5 ** 4)
# displacement within <=5 trials from each start t: max_j<=5 |U[t+j]-U[t]|
mx5 = np.max(np.stack([np.abs(U[:, j:][:, :NT - 5] - U[:, :NT - 5]) for j in range(1, 6)]), 0)
out('frac_starts_move_gt45_in5', float((mx5 > 45).mean())); out('frac_starts_move_gt90_in5', float((mx5 > 90).mean()))
d5 = np.abs(U[:, 5:] - U[:, :-5])
out('frac_abs_disp5_gt45', float((d5 > 45).mean())); out('theory_abs_disp5_gt45', 2 * stats.norm.sf(45 / (Q * np.sqrt(5))))
out('frac_abs_disp5_gt90', float((d5 > 90).mean())); out('theory_abs_disp5_gt90', 2 * stats.norm.sf(90 / (Q * np.sqrt(5))))


def n_episodes(Ux, thr):
    """Non-overlapping episodes where the mean moves > thr within <= 5 trials (greedy scan)."""
    cnt = []
    for u in Ux:
        t, c = 0, 0
        while t < NT - 1:
            j = np.arange(1, min(5, NT - 1 - t) + 1)
            hitj = j[np.abs(u[t + j] - u[t]) > thr]
            if len(hitj):
                c += 1; t = t + hitj[0]
            else:
                t += 1
        cnt.append(c)
    return np.array(cnt)


e90 = n_episodes(U, 90); e45 = n_episodes(U, 45)
out('episodes90_per_block_mean', e90.mean()); out('episodes90_frac_blocks_ge1', float((e90 >= 1).mean()))
out('episodes45_per_block_mean', e45.mean())
Us2 = np.vstack([sim_walk(100, rng) for _ in range(20)])
out('sim_episodes90_per_block_mean', n_episodes(Us2, 90).mean()); out('sim_episodes45_per_block_mean', n_episodes(Us2, 45).mean())

# initial mean
m0 = HM[:, 0]
th = np.deg2rad(m0)
Rbar = np.hypot(np.cos(th).mean(), np.sin(th).mean())
z = 100 * Rbar ** 2
out('init_mean_rayleigh_R', Rbar); out('init_mean_rayleigh_p', np.exp(-z) * (1 + (2 * z - z ** 2) / (4 * 100)))
out('init_mean_ks_uniform_p', stats.kstest(m0 / 360, 'uniform').pvalue)
out('init_mean_is_integer', bool((m0 % 1 == 0).all()))

# ---------------------------------------------------------------- 2. variance regime process
RT = run_table(H)
RT.to_csv(f'{SEC}/tables/runs.csv', index=False)
first = RT[RT['first']].len.values; inter = RT[~RT['first'] & ~RT['last']].len.values; last = RT[RT['last']].len.values
complete = RT[~RT['last']].len.values
out('n_runs', len(RT)); out('n_runs_complete', len(complete)); out('n_runs_last', len(last))
out('complete_min_max', [int(complete.min()), int(complete.max())])
out('last_min_max', [int(last.min()), int(last.max())]); out('n_last_lt5', int((last < 5).sum()))
out('first_mean', first.mean()); out('interior_mean', inter.mean()); out('complete_mean', complete.mean())
out('n_complete_eq40', int((complete == 40).sum())); out('n_complete_eq5', int((complete == 5).sum()))
out('n_first_eq40', int((first == 40).sum()))
p = 1 / 16
# model A: shifted geometric from 5, capped at 40 (hazard 1/16 on ages 5..39, forced switch at 40)
pA = np.zeros(41)
for k in range(5, 40): pA[k] = (1 - p) ** (k - 5) * p
pA[40] = (1 - p) ** 35
# model B: geometric(1/16) truncated (renormalised) to [5,40]
pB = np.zeros(41); kk = np.arange(5, 41); pB[kk] = (1 - p) ** (kk - 1) * p; pB /= pB.sum()
out('modelA_mean', (np.arange(41) * pA).sum()); out('modelB_mean', (np.arange(41) * pB).sum())
out('modelA_p40', pA[40]); out('modelB_p40', pB[40])
out('first_exp_n40_A', 100 * pA[40])
# survival / hazard with last runs censored
ages = np.arange(1, 41)
at_risk = np.array([(RT.len >= a).sum() for a in ages])
events = np.array([((RT.len == a) & ~RT['last']).sum() for a in ages])
haz = events / at_risk
hz = pd.DataFrame(dict(age=ages, at_risk=at_risk, events=events, hazard=haz,
                       hazA=[0 if a < 5 else (1 if a == 40 else p) for a in ages]))
hz.to_csv(f'{SEC}/tables/hazard.csv', index=False)
m = (ages >= 5) & (ages <= 39)
out('hazard_5_39_pooled', events[m].sum() / at_risk[m].sum())
out('hazard_5_39_ci', list(stats.binomtest(int(events[m].sum()), int(at_risk[m].sum())).proportion_ci()))
out('hazard_1_4_events', int(events[:4].sum()))
out('hazard_40', haz[39]); out('at_risk_40', int(at_risk[39]))
# likelihood comparison of models A and B on first runs (uncensored, unbiased sample)
out('first_loglik_A', float(np.log(pA[first]).sum())); out('first_loglik_B', float(np.log(pB[first]).sum()))
# full-data loglik with censoring for model A vs B (survival functions)
def loglik(pm):
    sf = 1 - np.cumsum(pm)  # P(L > k)
    ll = 0.0
    for L_, l_ in zip(RT.len.values, RT['last'].values):
        ll += np.log(sf[L_ - 1] if l_ else pm[L_])  # censored: P(L >= L_obs)
    return ll
out('all_loglik_A', loglik(pA)); out('all_loglik_B', loglik(pB))
# regime-specific lengths
out('complete_mean_lo', RT[~RT['last'] & (RT.hsd == RLO)].len.mean()); out('complete_mean_hi', RT[~RT['last'] & (RT.hsd == RHI)].len.mean())
out('mwu_complete_lo_vs_hi_p', stats.mannwhitneyu(RT[~RT['last'] & (RT.hsd == RLO)].len, RT[~RT['last'] & (RT.hsd == RHI)].len).pvalue)
# switches per block, frac high
nsw = (np.diff(H, axis=1) != 0).sum(1)
fhi = (H == RHI).mean(1)
out('switches_mean', nsw.mean()); out('switches_range', [int(nsw.min()), int(nsw.max())])
out('switches_counts', pd.Series(nsw).value_counts().sort_index().to_dict())
out('frac_hi_overall', float((H == RHI).mean())); out('frac_hi_range', [fhi.min(), fhi.max()]); out('frac_hi_sd', fhi.std(ddof=1))
out('frac_hi_q', list(np.percentile(fhi, [10, 25, 50, 75, 90])))
out('init_hi_n', int((H[:, 0] == RHI).sum())); out('init_hi_binom_p', stats.binomtest(int((H[:, 0] == RHI).sum()), 100).pvalue)
out('n_seq_no_switch', int((nsw == 0).sum()))
# simulation: constrained (A), textbook geometric, for switch counts & frac hi
simA = sim_regimes(20000, rng); simG = sim_regimes(20000, rng, lmin=1, lmax=None)
for nm, Hx in [('A', simA), ('G', simG)]:
    sx = (np.diff(Hx, axis=1) != 0).sum(1); fx = (Hx == RHI).mean(1)
    out(f'sim{nm}_switches_mean', sx.mean()); out(f'sim{nm}_switches_sd', sx.std())
    out(f'sim{nm}_frac_hi_sd', fx.std()); out(f'sim{nm}_frac_noswitch', float((sx == 0).mean()))
    out(f'sim{nm}_frac_hi_mean', fx.mean())
out('switches_sd', nsw.std(ddof=1))
out('ks_switches_vs_A_p', stats.ks_2samp(nsw, (np.diff(simA, axis=1) != 0).sum(1)).pvalue)
out('ks_fhi_vs_A_p', stats.ks_2samp(fhi, (simA == RHI).mean(1)).pvalue)
# trial-position profile of P(high) and of switches
out('p_hi_by_trial_decile', list((H == RHI).reshape(100, 10, 10).mean((0, 2))))
np.save(f'{SEC}/tables/simA_regimes_sample.npy', simA[:2000])

# ---------------------------------------------------------------- 3. observation noise
nz = cdiff(O, HM)
for nm, r in [('lo', RLO), ('hi', RHI)]:
    x = nz[H == r]
    out(f'noise_{nm}_n', x.size); out(f'noise_{nm}_mean', x.mean()); out(f'noise_{nm}_sd', x.std(ddof=1))
    out(f'noise_{nm}_mean_se', x.std(ddof=1) / np.sqrt(x.size))
    out(f'noise_{nm}_skew', stats.skew(x)); out(f'noise_{nm}_exkurt', stats.kurtosis(x))
    out(f'noise_{nm}_absmax', np.abs(x).max())
    out(f'noise_{nm}_n_gt3sd', int((np.abs(x) > 3 * r).sum())); out(f'noise_{nm}_exp_gt3sd', x.size * 2 * stats.norm.sf(3))
    out(f'noise_{nm}_ks_p', stats.kstest(x / r, 'norm').pvalue)
    out(f'noise_{nm}_sd_ci', list(np.sqrt(np.array([stats.chi2.ppf(.975, x.size - 1), stats.chi2.ppf(.025, x.size - 1)]) ** -1 * (x.size - 1)) * x.std(ddof=1)))
    ps = [np.std(nz[k][H[k] == r], ddof=1) for k in range(100) if (H[k] == r).sum() > 5]
    out(f'noise_{nm}_per_seq_sd_range', [min(ps), max(ps)])
# timing checks: obs[t] centred on hmean[t] (not t-1 or t+1)
for j in (-1, 1):
    for nm, r in [('lo', RLO), ('hi', RHI)]:
        if j == -1:
            x = cdiff(O[:, 1:], HM[:, :-1])[H[:, 1:] == r]
        else:
            x = cdiff(O[:, :-1], HM[:, 1:])[H[:, :-1] == r]
        out(f'timing_sd_obs_vs_hmean_shift{j}_{nm}', x.std())
# noise SD around a switch (offset 0 = first trial carrying the new hsd label)
tl = {}
for direction, sgn_ in [('lo2hi', 1), ('hi2lo', -1)]:
    rows_, cols_ = np.nonzero(np.sign(np.diff(H, axis=1)) == sgn_)
    cols_ = cols_ + 1
    tl[direction] = {}
    for off in range(-3, 4):
        c = cols_ + off; ok = (c >= 0) & (c < NT)
        tl[direction][off] = float(np.sqrt((nz[rows_[ok], c[ok]] ** 2).mean()))
out('noise_rms_around_switch', tl)
# rounding of hmean: with hmean integer, obs - hmean fractional part should be uniform if obs drawn around
# hmean (continuous noise); any evidence obs drawn around an unrounded mean is undetectable (adds var 1/12).
out('noise_frac_part_ks_uniform_p', stats.kstest(nz.ravel() % 1, 'uniform').pvalue)

# ---------------------------------------------------------------- 4. what the observer faces
inc = cdiff(O[:, 1:], O[:, :-1])
same = H[:, 1:] == H[:, :-1]
for nm, r in [('lo', RLO), ('hi', RHI)]:
    x = inc[same & (H[:, 1:] == r)]
    out(f'inc_{nm}_sd', x.std(ddof=1)); out(f'inc_{nm}_sd_theory', np.sqrt(Q ** 2 + 2 * r ** 2)); out(f'inc_{nm}_n', x.size)
    out(f'inc_{nm}_absmax', np.abs(x).max())
    # lag-1 autocorrelation within pure stretches (three consecutive obs same regime)
    pure3 = (H[:, 2:] == r) & (H[:, 1:-1] == r) & (H[:, :-2] == r)
    a, b_ = inc[:, :-1][pure3], inc[:, 1:][pure3]
    out(f'inc_{nm}_acf1', np.corrcoef(a, b_)[0, 1]); out(f'inc_{nm}_acf1_theory', -r ** 2 / (Q ** 2 + 2 * r ** 2))
    pure4 = pure3[:, :-1] & (H[:, 3:] == r)
    a, b_ = inc[:, :-2][pure4], inc[:, 2:][pure4]
    out(f'inc_{nm}_acf2', np.corrcoef(a, b_)[0, 1])
# mixture of increments: wraps beyond 180? fraction of |inc| > 90 in hi
out('inc_hi_frac_abs_gt90', float((np.abs(inc[same & (H[:, 1:] == RHI)]) > 90).mean()))
out('inc_lo_frac_abs_gt60', float((np.abs(inc[same & (H[:, 1:] == RLO)]) > 60).mean()))

# discriminability vs window length: windows of k increments fully inside one regime
K = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
rows = []
for k in K:
    pos, neg, posM, negM = [], [], [], []
    for i in range(100):
        for t in range(k, NT):
            h = H[i, t - k:t + 1]
            if (h == h[0]).all():
                D = inc[i, t - k:t][None]
                l = llr_windows(D, k)[0]
                ms = (D ** 2).mean()
                (pos if h[0] == RHI else neg).append(l); (posM if h[0] == RHI else negM).append(ms)
    pos, neg = np.array(pos), np.array(neg)
    # theory by simulation (pure regime windows)
    th_ = {}
    for r in (RLO, RHI):
        Dm = rng.multivariate_normal(np.zeros(k), inc_cov(k, r), 20000)
        th_[r] = llr_windows(Dm, k)
    rows.append(dict(k=k, n_hi=len(pos), n_lo=len(neg), auc_llr=auc(pos, neg), auc_msq=auc(np.array(posM), np.array(negM)),
                     acc_llr0=0.5 * ((pos > 0).mean() + (neg <= 0).mean()),
                     auc_theory=auc(th_[RHI], th_[RLO]),
                     acc_theory=0.5 * ((th_[RHI] > 0).mean() + (th_[RLO] <= 0).mean())))
DK = pd.DataFrame(rows); DK.to_csv(f'{SEC}/tables/discriminability_vs_window.csv', index=False)
out('discrim', DK.round(4).to_dict('records'))

# trailing-window classifier accuracy vs trials since the last switch (realised sequences)
since = np.zeros_like(H, dtype=int)
for i in range(100):
    c = 10 ** 6
    for t in range(NT):
        if t > 0 and H[i, t] != H[i, t - 1]: c = 0
        since[i, t] = c if t > 0 and c < 10 ** 6 else 999
        c += 1
rows = []
for k in [1, 3, 5, 10, 20]:
    for i in range(100):
        for t in range(k, NT):
            D = inc[i, t - k:t][None]
            l = llr_windows(D, k)[0]
            rows.append(dict(k=k, seq=i, t=t, since=since[i, t], truth_hi=H[i, t] == RHI, call_hi=l > 0))
TW = pd.DataFrame(rows)
TW['correct'] = TW.truth_hi == TW.call_hi
acc_since = TW[TW.since <= 30].groupby(['k', 'since']).correct.mean().unstack(0)
acc_since.to_csv(f'{SEC}/tables/trailing_window_acc_vs_since_switch.csv')
out('trailing_acc_overall', TW[TW.t >= 20].groupby('k').correct.mean().to_dict())
out('trailing_acc_overall_note', 'trials t>=20, all trials (pure + straddling windows)')

# ---------------------------------------------------------------- 5. heterogeneity + oracle benchmarks
rows = []
for i in range(100):
    pts, evs, lg = kalman_oracle(O[i], H[i])
    # full oracle: knows hmean & hsd -> centred at hmean; width by EV with SD=hsd
    es_lo, el_lo = ev_points(RLO); es_hi, el_hi = ev_points(RHI)
    ev_full = np.where(H[i] == RLO, max(es_lo, el_lo), max(es_hi, el_hi))
    lg_full = H[i] == RHI
    w = np.where(lg_full, 60, 30)
    hit = np.abs(nz[i]) <= w
    pts_full = np.where(hit, np.where(lg_full, 5, 10), -10)
    rows.append(dict(seq=i, frac_hi=fhi[i], n_switch=nsw[i], path=path[i], range=rng_cov[i], net=net[i],
                     init_hi=H[i, 0] == RHI, n_copies=nsub.get(i, 0),
                     kf_score=110 + pts.sum(), kf_ev=110 + evs.sum(), kf_frac_large=lg.mean(),
                     full_score=110 + pts_full.sum(), full_ev=110 + ev_full.sum(),
                     noise_sd_lo=np.std(nz[i][H[i] == RLO]) if (H[i] == RLO).any() else np.nan,
                     noise_sd_hi=np.std(nz[i][H[i] == RHI]) if (H[i] == RHI).any() else np.nan,
                     step_sd=per_seq_sd[i]))
SQ = pd.DataFrame(rows); SQ.to_csv(f'{SEC}/tables/per_sequence.csv', index=False)
for c in ['frac_hi', 'n_switch', 'path', 'kf_score', 'kf_ev', 'full_score', 'kf_frac_large']:
    out(f'seq_{c}_summary', dict(mean=SQ[c].mean(), sd=SQ[c].std(ddof=1), min=SQ[c].min(), max=SQ[c].max()))
out('corr_kfscore_frac_hi', np.corrcoef(SQ.kf_score, SQ.frac_hi)[0, 1])
out('corr_kfscore_switch', np.corrcoef(SQ.kf_score, SQ.n_switch)[0, 1])
out('corr_kfscore_path', np.corrcoef(SQ.kf_score, SQ.path)[0, 1])
ols = np.polyfit(SQ.frac_hi, SQ.kf_score, 1); out('kfscore_vs_frac_hi_slope_intercept', list(ols))
out('corr_frac_hi_nswitch', stats.spearmanr(SQ.frac_hi, SQ.n_switch).statistic)
# known-regime steady-state reference values
for r in (RLO, RHI):
    a = Q ** 2; Pss = (-a + np.sqrt(a ** 2 + 4 * a * r ** 2)) / 2  # posterior var solves P = (P+q)r/(P+q+r)
    Pp = Pss + a
    out(f'kf_ss_gain_{int(r)}', Pp / (Pp + r ** 2)); out(f'kf_ss_predSD_{int(r)}', np.sqrt(Pp + r ** 2))
    es, el = ev_points(np.sqrt(Pp + r ** 2)); out(f'kf_ss_ev_small_large_{int(r)}', [es, el])

# per participant (the 15 sequences each saw)
Bm = B.merge(SQ, on='seq')
P = Bm.groupby('sub').agg(frac_hi=('frac_hi', 'mean'), n_switch=('n_switch', 'mean'), kf_score=('kf_score', 'mean'),
                          kf_ev=('kf_ev', 'mean'), path=('path', 'mean'), n_hi_trials=('frac_hi', lambda x: 100 * x.sum()))
P.to_csv(f'{SEC}/tables/per_participant_stimulus.csv')
out('pp_frac_hi_range', [P.frac_hi.min(), P.frac_hi.max()]); out('pp_frac_hi_sd', P.frac_hi.std(ddof=1))
out('pp_n_hi_trials_range', [P.n_hi_trials.min(), P.n_hi_trials.max()])
out('pp_kf_score_range', [P.kf_score.min(), P.kf_score.max()]); out('pp_kf_score_sd', P.kf_score.std(ddof=1))
out('pp_kf_ev_range', [P.kf_ev.min(), P.kf_ev.max()]); out('pp_kf_ev_sd', P.kf_ev.std(ddof=1))
# reference: SD of the mean of 15 random draws from the 100 sequences
out('pp_frac_hi_sd_random15', SQ.frac_hi.std(ddof=1) / np.sqrt(15) * np.sqrt((100 - 15) / 99))
# pointer for the lead (behaviour, one line): does a-priori difficulty predict the human block score?
out('corr_human_blockscore_vs_kf_ev_450blocks', np.corrcoef(Bm.score, Bm.kf_ev)[0, 1])
out('corr_human_blockscore_vs_frac_hi_450blocks', np.corrcoef(Bm.score, Bm.frac_hi)[0, 1])
Bm['res'] = Bm.score - Bm.groupby('sub').score.transform('mean')
Bm['kres'] = Bm.kf_ev - Bm.groupby('sub').kf_ev.transform('mean')
out('corr_within_sub_score_vs_kf_ev', np.corrcoef(Bm.res, Bm.kres)[0, 1])
out('human_score_mean', Bm.score.mean())

json.dump(R, open(f'{SEC}/results.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
for k, v in R.items():
    print(k, ':', v if not isinstance(v, float) else round(v, 4))
