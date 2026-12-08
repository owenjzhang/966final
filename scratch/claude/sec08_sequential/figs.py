"""All figures for section 08."""
from seqlib import *
FIG = f'{SEC}/figs'
H = pd.read_pickle(f'{SEC}/cache/human.pkl'); K = pd.read_pickle(f'{SEC}/cache/kalman.pkl'); D = pd.read_pickle(f'{SEC}/cache/delta.pkl')
rng = np.random.default_rng(0)
def jit(n, w=0.12): return rng.uniform(-w, w, n)

# ---------------- fig1: gain depends on chosen width more than on the true regime
X = H[H.upd_c.notna() & H.pe.abs().between(10, 90)].copy(); X['gain'] = X.upd_c / X.pe
edges = [10, 20, 30, 45, 60, 90]; mids = [15, 25, 37.5, 52.5, 75]
X['pb'] = pd.cut(X.pe.abs(), edges, labels=mids).astype(float)
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
for ax, h, ttl in [(axs[0], 0, 'Low-variance regime (SD 10)'), (axs[1], 1, 'High-variance regime (SD 30)')]:
    for L, col, lab in [(0, C['small'], 'small paddle on trial t'), (1, C['large'], 'large paddle on trial t')]:
        m = X[(X.hi == h) & (X.large == L)].groupby(['sub', 'pb']).gain.median().unstack()
        m = m.loc[:, m.notna().sum() >= 10]
        ax.errorbar(m.columns, m.mean(), yerr=m.apply(sem), color=col, marker='o', ms=3.5, lw=1.4, capsize=0, label=lab)
    ax.axhline(0.75 if h == 0 else 0.39, color=C['ideal'], lw=1, ls='--')
    ax.text(88, (0.75 if h == 0 else 0.39) + 0.02, 'Kalman gain', color=C['ink2'], ha='right', va='bottom', fontsize=7)
    ax.set_title(ttl); ax.set_xlabel('|prediction error| on trial t (deg)'); ax.set_ylim(0.1, 0.9); ax.set_xlim(0, 90)
axs[0].set_ylabel('median update / pe'); axs[0].legend(loc='lower right', fontsize=7)
panel_label(axs[0], 'a'); panel_label(axs[1], 'b')
R = pd.read_csv(f'{SEC}/tables/gain_width_check.csv')
ax = axs[2]
for i, (c, lab) in enumerate([('dgain_L', 'large − small\n(within regime)'), ('dgain_reg', 'high − low regime\n(within width)')]):
    v = R[c].dropna()
    ax.scatter(i + jit(len(v)), v, s=9, color=C['grey'], alpha=0.8, lw=0, zorder=2)
    ax.errorbar(i + 0.28, v.mean(), yerr=1.96 * sem(v), color=C['human'], marker='o', ms=4, capsize=0, lw=1.4, zorder=3)
ax.axhline(0, color=C['ink2'], lw=0.6); ax.set_xticks([0, 1]); ax.set_xticklabels(['large − small\n(within regime)', 'high − low\n(within width)'])
ax.set_xlim(-0.5, 1.6); ax.set_ylabel('Δ median gain (matched |pe| bins)'); ax.set_title('Width vs regime effect')
panel_label(ax, 'c')
save(fig, f'{FIG}/fig1_gain_by_width')

# ---------------- fig2: autocorrelation
A = pd.read_csv(f'{SEC}/tables/acf_per_subject.csv')
A['regime'] = A.regime.astype(str)
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
for ax, h, ttl in [(axs[0], '0', 'Signed pe ACF, low variance'), (axs[1], '1', 'Signed pe ACF, high variance')]:
    for ag, col, lab, ls in [('human', C['human'], 'participants', '-'), ('delta', C['alt'], 'own-gain delta rule', '--'), ('kalman', C['ideal'], 'Kalman (knows regime)', '-')]:
        g = A[(A.agent == ag) & (A.regime == h)].groupby('lag').pe
        ax.errorbar(g.mean().index, g.mean(), yerr=g.apply(sem), color=col, ls=ls, marker='o' if ag == 'human' else None, ms=3, lw=1.3, capsize=0, label=lab)
    if ag == 'human':
        pass
    ax.axhline(0, color=C['ink2'], lw=0.6); ax.set_xlabel('lag (trials)'); ax.set_title(ttl); ax.set_xticks(range(1, 11))
    ax.set_ylim(-0.15, 0.45)
axs[0].set_ylabel('autocorrelation'); axs[0].legend(fontsize=6.8, loc='upper right')
for i, a in enumerate(axs[:2]): panel_label(a, 'ab'[i])
G = pd.read_csv(f'{SEC}/tables/null2_params.csv', index_col=0)
h1 = A[(A.agent == 'human') & (A.lag == 1)].pivot_table(index='sub', columns='regime', values='pe')
ax = axs[2]
ax.scatter(G.k_lo, h1['0'], s=12, color=C['lo'], label='low variance', lw=0)
ax.scatter(G.k_hi, h1['1'], s=12, color=C['hi'], label='high variance', lw=0)
ax.axhline(0, color=C['ink2'], lw=0.6)
for k, col in [(0.75, C['lo']), (0.39, C['hi'])]:
    ax.axvline(k, color=col, lw=0.8, ls=':')
ax.set_xlabel('participant gain (update/pe slope)'); ax.set_ylabel('lag-1 pe autocorrelation')
ax.set_title('Lag-1 ACF tracks the gain'); ax.legend(fontsize=7, loc='upper right'); panel_label(ax, 'c')
save(fig, f'{FIG}/fig2_pe_autocorrelation')

# ---------------- fig3: outcome RD at paddle edge (small paddle)
X = H[H.upd_c.notna() & (H.betwid == 60) & ((H.pe.abs() - 30).abs() < 20)].copy()
X['gain'] = X.upd_c / X.pe; X['x'] = X.pe.abs() - 30
X['bin'] = np.floor(X.x / 2.5) * 2.5 + 1.25
RD = pd.read_csv(f'{SEC}/tables/rd_per_subject.csv'); RD = RD[(RD.agent == 'human') & (RD.wid == 60)]
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.3))
for ax, y, lab, key in [(axs[0], 'gain', 'update / pe', 'gain'), (axs[1], 'moved', 'P(paddle moved)', 'moved'), (axs[2], 'next_large', 'P(switch to large)', 'next_large')]:
    m = X.groupby(['sub', 'bin'])[y].mean().unstack()
    mu, se = m.mean(), m.apply(sem)
    for side, col, mfc in [(mu.index < 0, C['ink'], C['ink']), (mu.index > 0, C['grey'], 'white')]:
        ax.errorbar(mu.index[side], mu[side], yerr=se[side], color=col, marker='o', ms=3.5, lw=1.3, capsize=0, mfc=mfc, mec=col)
    ax.axvline(0, color=C['ink2'], lw=0.8, ls='--')
    v = RD[key]
    ax.set_title(f'{lab.split("(")[0].strip() if "(" not in lab else lab}')
    ax.text(0.03, 0.9 if key == 'next_large' else 0.04, f'jump at edge: {v.mean():+.3f} ± {sem(v):.3f}', transform=ax.transAxes, fontsize=7, color=C['ink2'])
    ax.set_xlabel('|pe| − 30 (deg)'); ax.set_ylabel(lab)
axs[0].text(-19, axs[0].get_ylim()[1] * 0.98, 'hit (filled)', color=C['ink'], va='top', fontsize=7.5)
axs[0].text(19, axs[0].get_ylim()[1] * 0.98, 'miss (open)', color=C['grey'], va='top', ha='right', fontsize=7.5)
axs[0].set_title('Update gain'); axs[1].set_title('Probability of moving'); axs[2].set_title('Switch to large paddle')
for i, a in enumerate(axs): panel_label(a, 'abc'[i])
save(fig, f'{FIG}/fig3_outcome_discontinuity')

# ---------------- fig4: momentum / extrapolation is small
M = pd.read_csv(f'{SEC}/tables/momentum_per_subject.csv')
LR = pd.read_csv(f'{SEC}/tables/lead_lag.csv')
RR = pd.read_csv(f'{SEC}/tables/gain_by_samesign_run.csv')
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
ags = [('human', C['human'], 'participants'), ('delta', C['alt'], 'delta-rule null'), ('kalman', C['ideal'], 'Kalman')]
ax = axs[0]
for i, (ag, col, lab) in enumerate(ags):
    v = M[M.agent == ag].b3_prevpe
    ax.scatter(i + jit(len(v)), v, s=9, color=col, alpha=0.6, lw=0)
    ax.errorbar(i + 0.28, v.mean(), yerr=1.96 * sem(v), color=col, marker='o', ms=4, capsize=0)
ax.axhline(0, color=C['ink2'], lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels([a[2].replace(' null', '\nnull') for a in ags])
ax.set_ylabel('weight on pe(t−1), given pe(t)'); ax.set_title('Previous error adds little'); panel_label(ax, 'a')
ax = axs[1]
P = RR.pivot_table(index=['agent', 'sub'], columns='run', values='med_gain')
for ag, col, lab in ags:
    p = P.loc[ag]
    ax.errorbar(p.columns, p.mean(), yerr=p.apply(sem), color=col, marker='o', ms=3, lw=1.3, capsize=0, label=lab)
ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(['1', '2', '3', '4+'])
ax.set_xlabel('consecutive same-sign pe (incl. t)'); ax.set_ylabel('median update / pe'); ax.set_title('No acceleration in runs')
ax.legend(fontsize=6.8, loc='lower left'); ax.set_ylim(0.2, 0.75); panel_label(ax, 'b')
ax = axs[2]
for i, (ag, col, lab) in enumerate(ags):
    v = LR[LR.agent == ag].lead
    ax.scatter(i + jit(len(v)), v, s=9, color=col, alpha=0.6, lw=0)
    ax.errorbar(i + 0.28, v.mean(), yerr=1.96 * sem(v), color=col, marker='o', ms=4, capsize=0)
ax.set_xticks(range(3)); ax.set_xticklabels([a[2].replace(' null', '\nnull') for a in ags]); ax.axhline(0, color=C['ink2'], lw=0.6)
ax.set_ylabel('paddle − mean along drift (deg)'); ax.set_title('Paddle lags, never leads'); panel_label(ax, 'c')
save(fig, f'{FIG}/fig4_momentum')

# ---------------- fig5: overshoot / wrong-way vs |pe|, and update-ratio distribution after misses
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
edges = [0, 2, 5, 10, 20, 30, 60, 180]; labs = ['0–2', '2–5', '5–10', '10–20', '20–30', '30–60', '>60']
for ax, kind, ttl in [(axs[0], 'over', 'Overshoot past the beam'), (axs[1], 'wrong', 'Wrong-way update')]:
    for ag, X, col, lab in [('human', H, C['human'], 'participants'), ('delta', D, C['alt'], 'delta-rule null')]:
        X = X[X.upd_c.notna()].copy()
        same = np.sign(X.upd_c) == np.sign(X.pe)
        X['over'] = (same & (X.upd_c.abs() > X.pe.abs() + 0.5)).astype(float)
        X['wrong'] = ((~same) & (X.upd_c.abs() >= 1)).astype(float)
        X['pb'] = pd.cut(X.pe.abs(), edges, labels=range(7)).astype(float)
        m = X.groupby(['sub', 'pb'])[kind].mean().unstack()
        ax.errorbar(m.columns, m.mean(), yerr=m.apply(sem), color=col, marker='o' if ag == 'human' else None,
                    ls='-' if ag == 'human' else '--', ms=3, lw=1.3, capsize=0, label=lab)
    ax.set_xticks(range(7)); ax.set_xticklabels(labs, rotation=40); ax.set_xlabel('|pe| on trial t (deg)')
    ax.set_ylabel('fraction of trials'); ax.set_title(ttl); ax.set_ylim(0, 0.28)
axs[0].legend(fontsize=7, loc='upper right')
gh = pd.read_csv(f'{SEC}/cache/gain_hist.csv')
ax = axs[2]; bins = np.arange(-0.5, 2.01, 0.05)
for hit, col, lab in [(0, C['ink'], 'after miss'), (1, C['grey'], 'after hit')]:
    v = gh[gh.hit == hit].gain.clip(-0.5, 2)
    ax.hist(v, bins=bins, density=True, histtype='step', color=col, lw=1.3, label=lab)
ax.axvline(1, color=C['ink2'], lw=0.8, ls=':'); ax.text(1.03, ax.get_ylim()[1] * 0.9, 'onto\nbeam', fontsize=7, color=C['ink2'])
ax.set_xlabel('update / pe (|pe| 15–90°, pooled)'); ax.set_ylabel('density'); ax.set_title('No "jump onto the beam" mode')
ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(0.0, 0.75))
for i, a in enumerate(axs): panel_label(a, 'abc'[i])
save(fig, f'{FIG}/fig5_overshoot_wrongway')

# ---------------- fig6: block starts
f = H[H.trial == 0]
BS = pd.read_csv(f'{SEC}/tables/block_start.csv')
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.3))
ax = axs[0]
ax.hist(cdiff(f.betloc, 0), bins=np.arange(-180, 181, 10), color=C['grey'], rwidth=0.9)
ax.set_xlabel('trial-0 paddle position (deg from 0°)'); ax.set_ylabel('blocks (of 450)'); ax.set_title('Paddle starts at 0°'); ax.set_xticks([-180, -90, 0, 90, 180])
ax.text(12, 125, f'{(f.betloc == 0).mean()*100:.0f}% left exactly at 0°', fontsize=7, color=C['ink2'])
panel_label(ax, 'a')
ax = axs[1]
for ag, col, lab in [('human', C['human'], 'participants'), ('kalman', C['ideal'], 'Kalman (flat prior)')]:
    g = BS[BS.agent == ag].groupby('trial').gain
    ax.errorbar(g.mean().index, g.mean(), yerr=g.apply(sem), color=col, marker='o', ms=3, lw=1.3, capsize=0, label=lab)
ax.set_xlabel('trial in block'); ax.set_ylabel('median update / pe'); ax.set_title('First-beam update is too small'); ax.legend(fontsize=7)
ax.set_ylim(0, 1.05); panel_label(ax, 'b')
ax = axs[2]
g = BS[BS.agent == 'human'].groupby('trial').large
ax.errorbar(g.mean().index, g.mean(), yerr=g.apply(sem), color=C['large'], marker='o', ms=3, lw=1.3, capsize=0)
ax.axhline(H[H.trial >= 10].large.mean(), color=C['grey'], lw=0.8, ls='--'); ax.text(-0.3, H[H.trial >= 10].large.mean() - 0.012, 'mean, trials 10–99', ha='left', va='top', fontsize=7, color=C['ink2'])
ax.set_xlabel('trial in block'); ax.set_ylabel('P(large paddle)'); ax.set_title('Large paddle early in block'); ax.set_ylim(0.25, 0.7)
panel_label(ax, 'c')
save(fig, f'{FIG}/fig6_block_start')
print('ok')
