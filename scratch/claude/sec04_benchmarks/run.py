"""Section 04: compute all yardsticks, human comparisons and the shortfall decomposition.
Writes tables/*.csv, results.json (every number quoted in findings.md) and cache.npz (for figs.py)."""
import sys, json
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec04_benchmarks')
from core import *
from scipy.optimize import brentq
from scipy import stats

T, Bk = load()
obs, hm, hsd = seq_arrays(T)
hi = hsd == 30
hloc, hlg, hseq = human_arrays(T)
R = {}
TAB = f'{SEC}/tables'

# sanity: our scoring reproduces the human points
hp = points(hloc, hlg, obs[hseq])
assert np.array_equal(hp.ravel(), T.sort_values(['sub', 'block', 'trial']).points.to_numpy(float))

def blk(p):                      # points per block -> score incl. 110 base
    return p.sum(-1) + 110

# ================================================================ closed form
cf = []
def gauss_cap(halfw, sd):
    return 2 * norm.cdf(halfw / sd) - 1
for regime, r in [('low', SD_LO), ('high', SD_HI)]:
    k = kalman_ss(Q_SD ** 2, r ** 2)
    for agent, sd_err_mean, sd_pred in [('oracle (paddle on hmean)', 0.0, r),
                                        ('Kalman, known regime (steady state)', np.sqrt(k['P']), np.sqrt(k['pred_obs'])),
                                        ('paddle on last beam', np.sqrt(Q_SD ** 2 + r ** 2), np.sqrt(Q_SD ** 2 + 2 * r ** 2))]:
        ps, pl = gauss_cap(30, sd_pred), gauss_cap(60, sd_pred)
        cf.append(dict(regime=regime, agent=agent, gain=k['K'] if 'Kalman' in agent else (1.0 if 'last' in agent else np.nan),
                       sd_paddle_minus_hmean=sd_err_mean, sd_beam_minus_paddle=sd_pred,
                       p_hit_small=ps, p_hit_large=pl, ev_small=20 * ps - 10, ev_large=15 * pl - 10))
cf = pd.DataFrame(cf)
# wrapped versions (exact on the circle) for the oracle row: check
for regime, r in [('low', SD_LO), ('high', SD_HI)]:
    R[f'oracle_wrapped_ev_small_{regime}'] = float(20 * p_capture_true(0, 30, 0, r) - 10)
    R[f'oracle_wrapped_ev_large_{regime}'] = float(15 * p_capture_true(0, 60, 0, r) - 10)
cf.to_csv(f'{TAB}/closed_form_reference.csv', index=False)
f = lambda s: 20 * gauss_cap(30, s) - 15 * gauss_cap(60, s)
R['breakeven_pred_sd'] = brentq(f, 5, 100)
R['breakeven_p_small'] = gauss_cap(30, R['breakeven_pred_sd'])
R['breakeven_p_large'] = gauss_cap(60, R['breakeven_pred_sd'])
R['breakeven_ev'] = 20 * R['breakeven_p_small'] - 10
# random (uninformed) paddle
R['chance_ev_small'] = 20 * 60 / 360 - 10; R['chance_ev_large'] = 15 * 120 / 360 - 10
# hit rate needed to break even per width
R['p_hit_breakeven_small'] = 0.5; R['p_hit_breakeven_large'] = 10 / 15

# ================================================================ agents on the 100 sequences
agents = {}   # name -> (loc, large)
oracle_w = hi.copy()                       # width with knowledge of hsd[t] of the bet trial
agents['Oracle (hmean, best width per regime)'] = (hm % 360, oracle_w)
agents['Oracle loc, always small'] = (hm % 360, np.zeros_like(hi))
agents['Oracle loc, always large'] = (hm % 360, np.ones_like(hi))

io = ideal_observer(obs, keep_curves=True)
ioc = ideal_observer(obs, constrained=True)
agents['Ideal observer (nominal hazard 1/16)'] = (io['loc'], io['large'])
agents['Ideal observer knowing 5-40 run lengths'] = (ioc['loc'], ioc['large'])
agents['IO locations, oracle width'] = (io['loc'], oracle_w)

kal_gain = np.where(hi, kalman_ss(225, 900)['K'], kalman_ss(225, 100)['K'])   # gain for obs[t] by its regime
kal = delta_rule(obs, kal_gain)
lo1 = last_obs(obs)
nm = never_move(obs)
for nm_, L in [('Kalman, regime told (gains .75/.39)', kal), ('Last beam (alpha = 1)', lo1), ('Never move', nm)]:
    for wname, W in [('small', np.zeros_like(hi)), ('large', np.ones_like(hi)), ('oracle width', oracle_w)]:
        agents[f'{nm_}, {wname}'] = (L, W)

alphas = np.round(np.arange(0.05, 1.0001, 0.05), 2)
dr = {a: delta_rule(obs, a) for a in alphas}
rows = []
for a in alphas:
    for wname, W in [('small', np.zeros_like(hi)), ('large', np.ones_like(hi)), ('oracle width', oracle_w)]:
        p = points(dr[a], W, obs)
        rows.append(dict(alpha=a, width=wname, score_per_block=blk(p).mean(),
                         pts_per_trial_low=p[~hi].mean(), pts_per_trial_high=p[hi].mean(),
                         hit=(p > 0).mean(), abs_err_low=np.abs(cdiff(dr[a], hm))[~hi].mean(),
                         abs_err_high=np.abs(cdiff(dr[a], hm))[hi].mean()))
alpha_tab = pd.DataFrame(rows)
alpha_tab.to_csv(f'{TAB}/delta_rule_alpha_sweep.csv', index=False)
ao = alpha_tab[alpha_tab.width == 'oracle width']
best_a = float(ao.loc[ao.score_per_block.idxmax(), 'alpha'])
R['delta_best_alpha_oracle_width'] = best_a
R['delta_best_alpha_low_only'] = float(ao.loc[ao.pts_per_trial_low.idxmax(), 'alpha'])
R['delta_best_alpha_high_only'] = float(ao.loc[ao.pts_per_trial_high.idxmax(), 'alpha'])
for wname in ['small', 'large']:
    aw = alpha_tab[alpha_tab.width == wname]
    R[f'delta_best_alpha_{wname}'] = float(aw.loc[aw.score_per_block.idxmax(), 'alpha'])
agents[f'Delta rule, best alpha={best_a:g}, oracle width'] = (dr[best_a], oracle_w)
agents[f'Delta rule, best alpha={best_a:g}, small'] = (dr[best_a], np.zeros_like(hi))
agents[f'Delta rule, best alpha={best_a:g}, large'] = (dr[best_a], np.ones_like(hi))

ladder = []
for name, (L, W) in agents.items():
    p = points(L, W, obs)
    e = expected_points_true(L, W, hm, hsd)
    s = blk(p)
    ladder.append(dict(agent=name, score_mean=s.mean(), score_sd_over_seq=s.std(ddof=1), score_min=s.min(),
                       score_max=s.max(), expected_score=blk(e).mean(), hit_rate=(p > 0).mean(),
                       frac_large=np.mean(W), frac_large_low=np.mean(np.asarray(W)[~hi]),
                       frac_large_high=np.mean(np.asarray(W)[hi]),
                       mean_abs_err_hmean=np.abs(cdiff(L, hm))[:, 1:].mean()))
ladder = pd.DataFrame(ladder)

# humans (same numbers computed from T): per participant mean over blocks, then mean +- sem
hs = blk(hp)                                         # (30, 15)
hum = dict(agent='Humans (mean over 30 participants)', score_mean=hs.mean(1).mean(),
           score_sd_over_seq=hs.mean(1).std(ddof=1), score_min=hs.mean(1).min(), score_max=hs.mean(1).max(),
           expected_score=blk(expected_points_true(hloc, hlg, hm[hseq], hsd[hseq])).mean(),
           hit_rate=(hp > 0).mean(), frac_large=hlg.mean(), frac_large_low=hlg[~hi[hseq]].mean(),
           frac_large_high=hlg[hi[hseq]].mean(), mean_abs_err_hmean=np.abs(cdiff(hloc, hm[hseq]))[..., 1:].mean())
ladder = pd.concat([ladder, pd.DataFrame([hum])], ignore_index=True).sort_values('score_mean', ascending=False)
ladder.to_csv(f'{TAB}/yardstick_ladder.csv', index=False)
R['human_score_mean'] = hs.mean(1).mean(); R['human_score_sem'] = sem(hs.mean(1))
R['human_hit_mean'] = (hp > 0).mean(axis=(1, 2)).mean(); R['human_hit_sem'] = sem((hp > 0).mean(axis=(1, 2)))
R['human_large_mean'] = hlg.mean(axis=(1, 2)).mean(); R['human_large_sem'] = sem(hlg.mean(axis=(1, 2)))

# IO per-trial output table
iop = points(io['loc'], io['large'], obs)
pd.DataFrame(dict(seq=np.repeat(np.arange(100), 100), trial=np.tile(np.arange(100), 100),
                  io_loc=io['loc'].ravel(), io_large=io['large'].ravel().astype(int),
                  io_p_high=io['p_high'].ravel(), io_pred_sd=io['pred_sd'].ravel(),
                  io_points=iop.ravel().astype(int))).to_csv(f'{TAB}/ideal_observer_by_seq.csv', index=False)

# ================================================================ IO validation
val = {}
bins = np.linspace(0, 1, 11)
def calib(ph, y):
    idx = np.clip(np.digitize(ph, bins) - 1, 0, 9)
    return pd.DataFrame(dict(b=idx, p=ph, y=y)).groupby('b').agg(p=('p', 'mean'), y=('y', 'mean'), n=('y', 'size'))
cal = {k: calib(o_['p_high'][:, 1:].ravel(), hi[:, 1:].ravel()) for k, o_ in [('nominal', io), ('constrained', ioc)]}
calp = {k: calib(o_['p_high_post'].ravel(), hi.ravel()) for k, o_ in [('nominal', io), ('constrained', ioc)]}
for k in cal:
    cal[k].to_csv(f'{TAB}/io_calibration_predictive_{k}.csv'); calp[k].to_csv(f'{TAB}/io_calibration_posterior_{k}.csv')
    o_ = io if k == 'nominal' else ioc
    ph = o_['p_high'][:, 1:].ravel(); y = hi[:, 1:].ravel()
    val[f'{k}_brier_pred'] = float(np.mean((ph - y) ** 2))
    val[f'{k}_brier_post'] = float(np.mean((o_['p_high_post'].ravel() - hi.ravel()) ** 2))
    val[f'{k}_mean_p_high_pred'] = float(ph.mean())
    val[f'{k}_acc_post'] = float(np.mean((o_['p_high_post'].ravel() > .5) == hi.ravel()))
    pit = o_['pit'][:, 1:].ravel()
    val[f'{k}_pit_ks_p'] = float(stats.kstest(pit, 'uniform').pvalue)
    for c in (0.5, 0.8, 0.95):
        val[f'{k}_coverage_{int(c*100)}'] = float(np.mean(np.abs(pit - 0.5) <= c / 2))
    val[f'{k}_ev_sum_per_block'] = float(o_['ev'].sum(1).mean() + 110)
    val[f'{k}_realized_per_block'] = float(blk(points(o_['loc'], o_['large'], obs)).mean())
    val[f'{k}_expected_true_per_block'] = float(blk(expected_points_true(o_['loc'], o_['large'], hm, hsd)).mean())
val['nominal_pred_sd_low_median'] = float(np.median(io['pred_sd'][:, 5:][~hi[:, 5:]]))
val['nominal_pred_sd_high_median'] = float(np.median(io['pred_sd'][:, 5:][hi[:, 5:]]))
val['nominal_frac_large_given_low'] = float(io['large'][:, 1:][~hi[:, 1:]].mean())
val['nominal_frac_large_given_high'] = float(io['large'][:, 1:][hi[:, 1:]].mean())
# relation of IO width to its predictive SD: threshold
sdv = io['pred_sd'][:, 1:].ravel(); lgv = io['large'][:, 1:].ravel()
val['io_max_sd_small'] = float(sdv[~lgv].max()); val['io_min_sd_large'] = float(sdv[lgv].min())
# IO width switches lag after a true regime switch (trials until IO width matches new regime)
lags = {'to_high': [], 'to_low': []}
for s_ in range(100):
    for t in np.flatnonzero(np.diff(hsd[s_]) != 0) + 1:
        new_hi = hi[s_, t]; seg = io['large'][s_, t:t + 15] == new_hi
        lag = int(np.argmax(seg)) if seg.any() else 15
        lags['to_high' if new_hi else 'to_low'].append(lag)
val['io_width_lag_to_high_median'] = float(np.median(lags['to_high'])); val['io_width_lag_to_low_median'] = float(np.median(lags['to_low']))
val['io_width_lag_to_high_mean'] = float(np.mean(lags['to_high'])); val['io_width_lag_to_low_mean'] = float(np.mean(lags['to_low']))
val['n_switches'] = len(lags['to_high']) + len(lags['to_low'])
# IO vs constrained variant per sequence
d = blk(points(ioc['loc'], ioc['large'], obs)) - blk(iop)
val['constrained_minus_nominal_mean'] = float(d.mean()); val['constrained_minus_nominal_sem'] = float(sem(d))
de = blk(expected_points_true(ioc['loc'], ioc['large'], hm, hsd)) - blk(expected_points_true(io['loc'], io['large'], hm, hsd))
val['constrained_minus_nominal_expected_mean'] = float(de.mean()); val['constrained_minus_nominal_expected_sem'] = float(sem(de))
R['io_validation'] = val

# IO vs Kalman-told-regime + oracle width, per seq (expected), to check IO is at least as good as an informed heuristic
dk = blk(expected_points_true(io['loc'], io['large'], hm, hsd)) - blk(expected_points_true(kal, oracle_w, hm, hsd))
R['io_minus_kalman_oracle_expected_mean'] = float(dk.mean()); R['io_minus_kalman_oracle_expected_sem'] = float(sem(dk))

# ================================================================ humans vs yardsticks
ios = blk(iop)                     # (100,)
ors = blk(points(hm % 360, oracle_w, obs))
iose, orse = blk(expected_points_true(io['loc'], io['large'], hm, hsd)), blk(expected_points_true(hm % 360, oracle_w, hm, hsd))
he = blk(expected_points_true(hloc, hlg, hm[hseq], hsd[hseq]))
per = pd.DataFrame(dict(sub=np.arange(30),
                        human_score=hs.mean(1), io_score_same_seq=ios[hseq].mean(1), oracle_score_same_seq=ors[hseq].mean(1),
                        human_expected=he.mean(1), io_expected_same_seq=iose[hseq].mean(1)))
per['frac_of_io_earned'] = (per.human_score - 110) / (per.io_score_same_seq - 110)
per['frac_of_oracle_earned'] = (per.human_score - 110) / (per.oracle_score_same_seq - 110)
per['frac_of_io_score'] = per.human_score / per.io_score_same_seq
per['frac_of_io_expected_earned'] = (per.human_expected - 110) / (per.io_expected_same_seq - 110)
per['shortfall_vs_io'] = per.io_score_same_seq - per.human_score
per['n_blocks_beat_io'] = (hs > ios[hseq]).sum(1); per['n_blocks_tie_io'] = (hs == ios[hseq]).sum(1)
per['frac_large'] = hlg.mean(axis=(1, 2)); per['hit_rate'] = (hp > 0).mean(axis=(1, 2))
for k in ['frac_of_io_earned', 'frac_of_oracle_earned', 'frac_of_io_score', 'frac_of_io_expected_earned', 'shortfall_vs_io']:
    x = per[k].to_numpy(); R[f'hum_{k}'] = dict(mean=x.mean(), sem=sem(x), median=np.median(x), min=x.min(), max=x.max(),
                                                 q25=np.percentile(x, 25), q75=np.percentile(x, 75), ci=list(boot_ci(x)))
R['io_score_mean_100seq'] = ios.mean(); R['io_score_sd_100seq'] = ios.std(ddof=1)
R['io_score_on_human_seqs'] = per.io_score_same_seq.mean()
R['blocks_beat_io'] = int((hs > ios[hseq]).sum()); R['blocks_tie_io'] = int((hs == ios[hseq]).sum())
R['subs_with_any_block_beating_io'] = int((per.n_blocks_beat_io > 0).sum())
R['blocks_beat_oracle'] = int((hs > ors[hseq]).sum())
R['blocks_beat_io_expected'] = int((he > iose[hseq]).sum())
R['max_block_margin_over_io'] = float((hs - ios[hseq]).max())
R['best_sub_mean_vs_io'] = float((per.human_score - per.io_score_same_seq).max())
t_ = stats.ttest_1samp(per.human_score - per.io_score_same_seq, 0); R['human_minus_io_t'] = [float(t_.statistic), float(t_.pvalue)]
# correlation of human block score with IO block score on same sequence (sequence difficulty shared?)
R['corr_human_block_vs_io_block'] = float(np.corrcoef(hs.ravel(), ios[hseq].ravel())[0, 1])
R['corr_human_block_vs_io_block_sub_centered'] = float(np.corrcoef((hs - hs.mean(1, keepdims=True)).ravel(),
                                                                    (ios[hseq] - ios[hseq].mean(1, keepdims=True)).ravel())[0, 1])
# nearest heuristic: which ladder agents bracket the human mean
R['ladder'] = ladder[['agent', 'score_mean', 'hit_rate', 'frac_large']].to_dict('records')
# human points per trial by regime vs delta rule curve
hlo = np.array([hp[s][~hi[hseq[s]]].mean() for s in range(30)]); hhi = np.array([hp[s][hi[hseq[s]]].mean() for s in range(30)])
R['human_pts_low'] = [hlo.mean(), sem(hlo)]; R['human_pts_high'] = [hhi.mean(), sem(hhi)]
R['io_pts_low'] = iop[~hi].mean(); R['io_pts_high'] = iop[hi].mean()
per['pts_low'] = hlo; per['pts_high'] = hhi
# human apparent learning rate (median of upd_c/pe per participant, |pe|>5 deg to avoid division blow-up) for reference
Tq = T[(T.pe.abs() > 5) & T.upd_c.notna()].copy(); Tq['lr'] = Tq.upd_c / Tq.pe
lr = Tq.groupby(['sub', 'hi']).lr.median().unstack()
per['lr_med_low'] = lr[0].to_numpy(); per['lr_med_high'] = lr[1].to_numpy()
R['human_lr_med_low'] = [lr[0].mean(), sem(lr[0])]; R['human_lr_med_high'] = [lr[1].mean(), sem(lr[1])]
# IO's own effective learning rate (location update / prediction error) for reference
io_upd = cdiff(io['loc'][:, 2:], io['loc'][:, 1:-1]); io_pe = cdiff(obs[:, 1:-1], io['loc'][:, 1:-1])
m_ = np.abs(io_pe) > 5
R['io_lr_med_low'] = float(np.median((io_upd / io_pe)[m_ & ~hi[:, 1:-1]])); R['io_lr_med_high'] = float(np.median((io_upd / io_pe)[m_ & hi[:, 1:-1]]))

# ================================================================ counterfactual decomposition
O, HM, HS, HI = obs[hseq], hm[hseq], hsd[hseq], hi[hseq]
IOL, IOW = io['loc'][hseq], io['large'][hseq]
# IO-optimal width given the human location (IO predictive capture probs at the human paddle)
j = np.round(hloc / DX).astype(int) % N
psx = np.take_along_axis(io['ps_curve'][hseq], j[..., None], -1)[..., 0]
plx = np.take_along_axis(io['pl_curve'][hseq], j[..., None], -1)[..., 0]
W_e = (15 * plx - 10) > (20 * psx - 10)
# best constant width per regime in hindsight given own realized prediction errors
ape = np.abs(cdiff(O, hloc))
W_c = np.zeros_like(hlg)
best_w = np.zeros((30, 2), bool)
own = []
for s in range(30):
    for g in (0, 1):
        msk = HI[s] == g
        evS = np.mean(np.where(ape[s][msk] <= 30, 10, -10)); evL = np.mean(np.where(ape[s][msk] <= 60, 5, -10))
        best_w[s, g] = evL > evS
        W_c[s][msk] = evL > evS
        own.append(dict(sub=s, regime='high' if g else 'low', ev_small_own=evS, ev_large_own=evL,
                        p30=np.mean(ape[s][msk] <= 30), p60=np.mean(ape[s][msk] <= 60),
                        rms_pe=np.sqrt(np.mean(cdiff(O, hloc)[s][msk] ** 2)),
                        rms_track=np.sqrt(np.mean(cdiff(hloc, HM)[s][msk][..., ] ** 2)),
                        frac_large=hlg[s][msk].mean()))
own = pd.DataFrame(own); own.to_csv(f'{TAB}/own_error_width_choice_by_sub_regime.csv', index=False)
cfs = {
    'H: human loc + human width': (hloc, hlg),
    'IO: IO loc + IO width': (IOL, IOW),
    'a: human loc + IO width': (hloc, IOW),
    'b: IO loc + human width': (IOL, hlg),
    'c: human loc + best constant width per regime (hindsight, own errors)': (hloc, W_c),
    'c2: human loc + oracle-regime width (large iff hsd=30)': (hloc, HI),
    'd1: human loc + always small': (hloc, np.zeros_like(hlg)),
    'd2: human loc + always large': (hloc, np.ones_like(hlg)),
    'e: human loc + IO-optimal width given that loc': (hloc, W_e),
    'f: oracle loc (hmean) + human width': (HM % 360, hlg),
}
cf_r, cf_e = {}, {}
for k, (L, W) in cfs.items():
    cf_r[k] = blk(points(L, W, O)).mean(1)                         # per participant score per block
    cf_e[k] = blk(expected_points_true(L, W, HM, HS)).mean(1)
dec = pd.DataFrame({'sub': np.arange(30), **{f'R|{k}': v for k, v in cf_r.items()}, **{f'E|{k}': v for k, v in cf_e.items()}})
dec.to_csv(f'{TAB}/counterfactual_scores_by_sub.csv', index=False)
summ = []
for k in cfs:
    summ.append(dict(counterfactual=k, realized_mean=cf_r[k].mean(), realized_sem=sem(cf_r[k]),
                     expected_mean=cf_e[k].mean(), expected_sem=sem(cf_e[k]),
                     gain_vs_human_realized=(cf_r[k] - cf_r['H: human loc + human width']).mean(),
                     n_subs_improved=int((cf_r[k] > cf_r['H: human loc + human width']).sum())))
summ = pd.DataFrame(summ); summ.to_csv(f'{TAB}/counterfactual_summary.csv', index=False)

DEC = {}
for tag, cfd in [('realized', cf_r), ('expected', cf_e)]:
    H, I, A, Bc, E = (cfd[k] for k in ['H: human loc + human width', 'IO: IO loc + IO width', 'a: human loc + IO width',
                                      'b: IO loc + human width', 'e: human loc + IO-optimal width given that loc'])
    S = I - H
    d = dict(total=S,
             # sequential (primary): first give the human the IO-optimal width for their own location, then move the paddle
             seq_width=E - H, seq_location=I - E,
             # order 1: swap location first (keep human width), then width
             o1_location=Bc - H, o1_width=I - Bc,
             # order 2: swap width first (IO width at human location), then location
             o2_width=A - H, o2_location=I - A,
             interaction=I - A - Bc + H)
    d['shapley_location'] = (d['o1_location'] + d['o2_location']) / 2
    d['shapley_width'] = (d['o1_width'] + d['o2_width']) / 2
    pd.DataFrame(d).assign(sub=np.arange(30)).to_csv(f'{TAB}/decomposition_{tag}_by_sub.csv', index=False)
    DEC[tag] = {k: dict(mean=float(v.mean()), sem=float(sem(v)), min=float(v.min()), max=float(v.max()),
                        n_pos=int((v > 0).sum()), ci=list(map(float, boot_ci(v)))) for k, v in d.items()}
R['decomposition'] = DEC
R['own_best_width'] = dict(n_best_large_low=int(best_w[:, 0].sum()), n_best_large_high=int(best_w[:, 1].sum()))
# does the human's width agree with the IO-optimal width given their location? trial-level agreement
R['agree_human_vs_We'] = float((hlg == W_e)[..., 1:].mean()); R['agree_human_vs_IOW'] = float((hlg == IOW)[..., 1:].mean())
R['frac_large_We'] = [float(W_e[..., 1:][~HI[..., 1:]].mean()), float(W_e[..., 1:][HI[..., 1:]].mean())]
R['frac_large_human_by_regime'] = [float(hlg[~HI].mean()), float(hlg[HI].mean())]
# per-sub frac large of W_e and human
per['frac_large_We'] = W_e.mean(axis=(1, 2))
per['agree_We'] = (hlg == W_e)[..., 1:].mean(axis=(1, 2))
per.to_csv(f'{TAB}/human_vs_yardsticks_by_sub.csv', index=False)

# tracking error: humans vs IO (|paddle - hmean|)
R['abs_track_err'] = dict(human=float(np.abs(cdiff(hloc, HM))[..., 1:].mean()), io=float(np.abs(cdiff(io['loc'], hm))[:, 1:].mean()),
                          kalman=float(np.abs(cdiff(kal, hm))[:, 1:].mean()))

np.savez_compressed(f'{SEC}/cache.npz', io_loc=io['loc'], io_large=io['large'], io_p_high=io['p_high'], io_pred_sd=io['pred_sd'],
                    ioc_p_high=ioc['p_high'], io_pit=io['pit'], ioc_pit=ioc['pit'], kal=kal, W_e=W_e, W_c=W_c, ios=ios, ors=ors)

def tojson(o):
    if isinstance(o, dict): return {k: tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tojson(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(tojson(R), open(f'{SEC}/results.json', 'w'), indent=1)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 70)
print(cf.round(3).to_string())
print(ladder.round(3).to_string())
print(summ.round(2).to_string())
print(json.dumps(tojson({k: v for k, v in R.items() if k != 'ladder'}), indent=1))
