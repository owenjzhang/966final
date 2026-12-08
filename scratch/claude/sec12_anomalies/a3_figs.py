"""Section 12 — step 3: figures. Run after a1_compute.py, a2_analyse.py, a2b_extra.py."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracelib import *

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = f'{HERE}/figs'; os.makedirs(FIG, exist_ok=True)
T = pd.read_pickle(f'{HERE}/work/T.pkl'); E = pd.read_pickle(f'{HERE}/work/E2.pkl')
BL = pd.read_pickle(f'{HERE}/work/BL.pkl'); PS = pd.read_pickle(f'{HERE}/work/PS.pkl'); SS = pd.read_pickle(f'{HERE}/work/SS.pkl')
R = pd.read_pickle(f'{HERE}/work/R.pkl'); IM = pd.read_csv(f'{HERE}/tables/impact_exclusions.csv')
MR = pd.read_csv(f'{HERE}/tables/miss_run_vs_shuffle.csv')
CLS = ['chase', 'lag', 'parked', 'jump']
CLS_LAB = {'chase': 'followed an outlying beam', 'lag': 'lagged behind the mean', 'parked': 'parked (no move)', 'jump': 'jump not to the beam'}
CLS_COL = {'chase': C['light'], 'lag': C['grey'], 'parked': 'white', 'jump': C['ink']}   # neutral: no semantic role

# ============ fig 1: tail of |err_mean| ============
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1.25]))
ax = axs[0]
x = np.arange(0, 181)
def surv(v): v = np.asarray(v); return np.array([(v > xi).mean() for xi in x])
sets = [('trials 0–2 (n=1,350)', T[T.trial <= 2].abserr, C['grey'], '-'),
        ('trials 3–99 (n=43,650)', T[T.trial >= 3].abserr, C['human'], '-'),
        ('Kalman filter, trials 3–99', T[T.trial >= 3].kf_abserr, C['ideal'], '-')]
for lab, v, c, ls in sets:
    s = surv(v); s[s == 0] = np.nan
    ax.plot(x, s, ls, color=c, lw=1.2, label=lab)
ax.set_yscale('log'); ax.set_ylim(1e-5, 1.2); ax.set_xlim(0, 180); ax.set_xticks([0, 45, 90, 135, 180])
ax.set_xlabel('|paddle − generative mean| (deg)'); ax.set_ylabel('P(|error| > x)')
ax.set_title('Tail of tracking error'); ax.legend(loc='lower left', fontsize=6.3); panel_label(ax, 'a')
ax = axs[1]
tb = np.where(T.trial < 10, T.trial, 10 + (T.trial - 10) // 10 * 10 + 4.5)   # single trials 0-9, then 10-trial bins
pos = T.assign(tb=tb).groupby('tb').apply(lambda d: pd.Series({'>60': (d.abserr > 60).mean(), '>90': (d.abserr > 90).mean(), '>135': (d.abserr > 135).mean()}), include_groups=False)
for k, c in zip(['>60', '>90', '>135'], ['#86b6ef', '#3987e5', '#0d366b']):
    ax.plot(pos.index, pos[k].values * 100, 'o-', color=c, lw=1.0, ms=2, label=f'|error| {k}°')
ax.set_yscale('log'); ax.set_xlim(-1, 99); ax.set_ylim(0.1, 100)
ax.set_xlabel('trial in block (10-trial bins after 9)'); ax.set_ylabel('% of trials')
ax.set_title('Gross errors by trial position'); ax.legend(loc='upper right', fontsize=6.3); panel_label(ax, 'b')
ax = axs[2]
mid = T[(T.in_gross_ep == 1)]
cnt = mid.groupby(['sub', 'ep_cls']).size().unstack(fill_value=0).reindex(index=range(30), columns=CLS, fill_value=0)
order = cnt.sum(1).sort_values(ascending=False).index
bot = np.zeros(30)
for c in CLS:
    ax.bar(np.arange(30), cnt.loc[order, c].values, bottom=bot, color=CLS_COL[c], width=0.8, label=CLS_LAB[c],
           hatch='//////' if c == 'parked' else None, edgecolor=C['grey'] if c == 'parked' else 'none', linewidth=0.4 if c == 'parked' else 0); bot += cnt.loc[order, c].values
ax.set_xticks(np.arange(30)); ax.set_xticklabels([f'P{o}' for o in order], fontsize=5, rotation=90)
ax.set_xlabel('participant (sorted)'); ax.set_ylabel('trials in gross mid-block episodes')
ax.set_title('Who makes mid-block gross errors'); ax.legend(loc='upper right', fontsize=6.0, handlelength=1); ax.grid(axis='x', visible=False)
panel_label(ax, 'c')
save(fig, f'{FIG}/fig1_error_tail')

# ============ fig 2: gallery of anomaly classes ============
gal = [  # (sub, block, t0, t1, episode window, title)
    (2, 2, 0, 14, (0, 4), 'Start of block: paddle left at the 0° default (=360), 171° off'),
    (20, 11, 86, 99, (95, 95), 'Followed an outlying beam (benign, high learning rate)'),
    (21, 0, 74, 92, (81, 84), 'Lost track: moved away from the beams, 4 trials to recover'),
    (9, 0, 4, 22, (11, 14), 'Parked: no move while the mean ran 107° away'),
    (14, 13, 0, 14, (7, 7), 'Slip: one-trial jump of 150° and straight back'),
    (14, 8, 22, 38, (30, 31), 'Opposite side: jump to ~180° from the beams'),
]
fig, axs = plt.subplots(3, 2, figsize=(FULL_W, 6.4))
for k, (ax, (s, b, t0, t1, w, ttl)) in enumerate(zip(axs.flat, gal)):
    trace(ax, T, s, b, t0, t1, mark=w, legend=(k == 0))
    ax.set_title(f'{ttl}\n(P{s}, block {b})', fontsize=7.5)
    panel_label(ax, 'abcdef'[k])
    if k < 4: ax.set_xlabel('')
    if k != 0: ax.legend().remove() if ax.get_legend() else None
save(fig, f'{FIG}/fig2_anomaly_gallery')

# ============ fig 3: participant x block heat maps ============
fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.9))
Z = BL.pivot(index='sub', columns='block', values='z_score').values
Zs = BL.pivot(index='sub', columns='block', values='seq_loo_z').values
G = T[T.preacq == 0].assign(g=lambda d: d.abserr > 90).groupby(['sub', 'block']).g.sum().unstack().values
ax = axs[0]
im = ax.imshow(Z, cmap=DIV.reversed(), vmin=-3, vmax=3, aspect='auto', interpolation='nearest')
ax.set_title('Block score, z within participant'); ax.set_xlabel('block'); ax.set_ylabel('participant')
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02); cb.set_label('z (red = worse than own mean)', fontsize=7); cb.ax.tick_params(labelsize=6.5)
# mark blocks whose sequence was also hard for others (loo seq z < -1) with a dot
yy, xx = np.where(Zs < -1)
ax.plot(xx, yy, 'o', ms=2.2, mfc='none', mec=C['ink'], mew=0.6, label='sequence also hard for others (mean z < −1)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), fontsize=6.3, handletextpad=0.3)
panel_label(ax, 'a')
ax = axs[1]
im = ax.imshow(G, cmap=SEQ, vmin=0, vmax=8, aspect='auto', interpolation='nearest')
ax.set_title('Mid-block trials with |paddle − mean| > 90°'); ax.set_xlabel('block'); ax.set_ylabel('participant')
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02); cb.set_label('trials per block (after acquisition)', fontsize=7); cb.ax.tick_params(labelsize=6.5)
panel_label(ax, 'b')
for a in axs:
    a.set_yticks(range(0, 30, 2)); a.set_xticks(range(0, 15, 2)); a.grid(False)
save(fig, f'{FIG}/fig3_block_heatmaps')

# ============ fig 4: runs ============
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.5))
nm = R[R.kind == 'nomove']
ax = axs[0]
mx = nm.groupby('sub').len.max().reindex(range(30), fill_value=0)
nf = T.groupby('sub').nomove.mean()
ax.scatter(nf.values * 100, mx.values, s=12, color=[C['kbd'] if k else C['mouse'] for k in PS.kb], zorder=3)
for s in mx.sort_values().index[-4:]:
    ax.annotate(f'P{s}', (nf[s] * 100, mx[s]), xytext=(3, -2), textcoords='offset points', fontsize=6)
ax.scatter([], [], s=12, color=C['kbd'], label='keyboard'); ax.scatter([], [], s=12, color=C['mouse'], label='mouse')
ax.legend(loc='upper left', fontsize=6.3, handletextpad=0.2)
ax.set_xlabel('no-move updates (% of updates)'); ax.set_ylabel('longest run of zero updates')
ax.set_title('No-move runs'); panel_label(ax, 'a')
ax = axs[1]
lr_ = nm[nm.len >= 10]
ax.scatter(lr_.max_abserr, lr_.hits * 100, s=np.clip(lr_.len, 10, 30) * 0.6, color=C['human'], alpha=0.6, lw=0, rasterized=True)
ax.axvline(60, color=C['grey'], lw=0.6, ls='--')
ax.set_xlabel('max |paddle − mean| in run (deg)'); ax.set_ylabel('hits in run (%)')
ax.set_title(f'No-move runs ≥10 (n={len(lr_)})'); panel_label(ax, 'b')
ax = axs[2]
o = np.argsort(MR.obs.values)
ax.scatter(np.arange(30), MR.obs.values[o], s=12, color=C['human'], label='observed', zorder=3)
ax.plot(np.arange(30), MR.shuffle_median.values[o], 'o', ms=4, mfc='none', mec=C['grey'], mew=0.8, lw=0, label='hits shuffled in block (median)', zorder=4)
for i, k in enumerate(o):
    if MR.p_ge[k] < 0.05: ax.annotate(f"P{MR['sub'][k]}", (i, MR.obs[k]), xytext=(-9 if i == 28 else 2, 2), textcoords='offset points', fontsize=6)
ax.set_xticks([]); ax.set_xlabel('participant (sorted)'); ax.set_ylabel('longest run of misses (trials)')
ax.set_title('Miss runs'); ax.legend(loc='upper left', fontsize=6.3, handletextpad=0.2); panel_label(ax, 'c')
save(fig, f'{FIG}/fig4_runs')

# ============ fig 5: participant-level benchmarks + lapse ============
fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
order = PS.sort_values('score')['sub'].values
ax.scatter(np.arange(30), PS.set_index('sub').loc[order, 'score'], s=12, color=C['human'], zorder=3, label='participant (mean of 15 blocks)')
bench = [('random paddle, small (expected)', 110 + 100 * (10 / 6 - 50 / 6), C['bad']), ('paddle left at 0°, large', SS['fixed_120'].mean(), C['bad']),
         ('paddle on last beam, small', SS['lastbeam_60'].mean(), C['alt']), ('Kalman filter, large', SS['kf_120'].mean(), C['ideal']),
         ('true mean, small (oracle)', SS['oracle_mean_60'].mean(), C['ideal'])]
for lab, v, c in bench:
    ax.axhline(v, color=c, lw=0.8, ls='--' if 'oracle' in lab or 'random' in lab else '-')
    if 'last' in lab:
        ax.text(29.5, v - 16, f'{lab}: {v:.0f}', ha='right', va='top', fontsize=6.2, color=c); continue
    ax.text(-0.5, v + (14 if 'Kalman' in lab or 'oracle' in lab or 'left at' in lab or 'random' in lab else -16), f'{lab}: {v:.0f}', ha='left', va='bottom' if 'last' not in lab else 'top', fontsize=6.2, color=c)
ax.axhline(110, color=C['grey'], lw=0.6, ls=':'); ax.text(29.5, 118, 'start-of-block 110', fontsize=6, color=C['grey'], ha='right')
for s in order[:3]:
    i = list(order).index(s); ax.annotate(f'P{s}', (i, PS.set_index('sub').loc[s, 'score']), xytext=[(-6, -12), (3, -12), (4, -9)][i], textcoords='offset points', fontsize=6)
ax.set_xticks([]); ax.set_xlabel('participant (sorted by score)'); ax.set_ylabel('block score (points)')
ax.set_ylim(-650, 900); ax.set_title('Nobody is near chance'); panel_label(ax, 'a')
ax = axs[1]
ax.scatter(PS.lapse * 100, PS.score, s=12, color=[C['kbd'] if k else C['mouse'] for k in PS.kb], zorder=3)
for s in PS.sort_values('lapse')['sub'].values[-4:]:
    r = PS.set_index('sub').loc[s]; ax.annotate(f'P{s}', (r.lapse * 100, r.score), xytext=(3, 1), textcoords='offset points', fontsize=6)
ax.scatter([], [], s=12, color=C['kbd'], label='keyboard'); ax.scatter([], [], s=12, color=C['mouse'], label='mouse'); ax.legend(fontsize=6.3, loc='lower left')
ax.set_xlabel('lapse weight, % (uniform share of tracking error)'); ax.set_ylabel('block score (points)')
ax.set_title('Lapse-prone participants score worst'); panel_label(ax, 'b')
save(fig, f'{FIG}/fig5_participants')

# ============ fig 6: impact ============
import statsmodels.api as sm
rules = [('all', np.ones(len(T), bool)), ('drop\nt0–2', (T.trial >= 3).values), ('drop\ngross ep.', (T.in_gross_ep == 0).values),
         ('drop\nboth', ((T.trial >= 3) & (T.in_gross_ep == 0)).values)]
per = {}
for name, m in rules:
    d = T[m]
    per[name] = d.groupby('sub')[['err_mean', 'pe', 'upd_c', 'hit']].apply(lambda x: pd.Series(dict(
        rms=np.sqrt(np.mean(x.err_mean ** 2)), lr=np.polyfit(x[x.upd_c.notna()].pe, x[x.upd_c.notna()].upd_c, 1)[0], hit=x.hit.mean())))
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
ax = axs[0]
se = T.err_mean ** 2
shares = [('worst 1% of trials', (T.abserr >= np.percentile(T.abserr, 99))), ('trials 0–2 (3%)', T.trial <= 2),
          ('gross episodes (0.7%)', T.in_gross_ep == 1), ('worst participant (3.3%)', T['sub'] == 14)]
vals = [se[m].sum() / se.sum() * 100 for _, m in shares]
ax.barh(np.arange(4)[::-1], vals, color=C['human'], height=0.6)
for i, v in enumerate(vals): ax.text(v + 0.5, 3 - i, f'{v:.0f}%', va='center', fontsize=6.5)
ax.set_yticks(np.arange(4)[::-1]); ax.set_yticklabels([s for s, _ in shares], fontsize=6.5)
ax.set_xlabel('% of total squared tracking error'); ax.set_xlim(0, 25); ax.set_title('Concentration of error'); ax.grid(axis='y', visible=False)
panel_label(ax, 'a')
for ax, key, lab, ttl in [(axs[1], 'rms', 'RMS tracking error (deg)', 'Tracking error'), (axs[2], 'lr', 'slope of upd_c on pe', 'Learning-rate slope')]:
    M = np.array([per[n][key].values for n, _ in rules])
    for j in range(30): ax.plot(np.arange(4), M[:, j], '-', color=C['light'], lw=0.6)
    ax.plot(np.arange(4), M.mean(1), 'o-', color=C['human'], lw=1.4, ms=3.5)
    ax.errorbar(np.arange(4), M.mean(1), yerr=sem(M, axis=1), color=C['human'], lw=0, elinewidth=1, capsize=0)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels([n for n, _ in rules], fontsize=6.2)
    ax.set_ylabel(lab); ax.set_title(ttl)
panel_label(axs[1], 'b'); panel_label(axs[2], 'c')
save(fig, f'{FIG}/fig6_impact')
print('done')
