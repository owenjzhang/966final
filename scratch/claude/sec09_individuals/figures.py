"""All figures for sec09_individuals. Run after metrics.py and analysis.py."""
import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from matplotlib.lines import Line2D

D = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec09_individuals'
FIG = f'{D}/figs'
T, B = load()
M = pd.read_csv(f'{D}/tables/participant_metrics_with_pcs.csv')
R = pd.read_csv(f'{D}/tables/metric_reliability.csv').set_index('metric')
PB = pd.read_csv(f'{D}/tables/metrics_perblock.csv')
Ea = pd.read_csv(f'{D}/tables/metrics_early.csv'); La = pd.read_csv(f'{D}/tables/metrics_late.csv')
devcol = lambda k: C['kbd'] if k else C['mouse']
M['dev'] = np.where(M.keyboard == 1, 'K', 'M')
order = M.sort_values('score', ascending=False)['sub'].tolist()

LABEL = dict(score='Score (points/block)', hit='Hit rate', p_large='P(large)', p_large_lo='P(large | low SD)',
             p_large_hi='P(large | high SD)', width_sens='Width sensitivity\nP(L|hi) − P(L|lo)',
             width_switch_100='Width switches\n(per 100 trials)', large_after_miss='P(L|prev miss) − P(L|prev hit)',
             track_sd='Tracking error SD (deg)', track_sd_lo='Track. err SD, low (deg)', track_sd_hi='Track. err SD, high (deg)',
             lr='Learning rate\n(slope upd on pe)', lr_lo='Learning rate, low', lr_hi='Learning rate, high',
             lr_diff='LR low − LR high', lr_median_ratio='Median upd/pe', no_move='No-move fraction',
             full_upd='Full-update fraction', over_upd='Over-update fraction', wrong_dir='Wrong-direction fraction',
             med_abs_upd_move='Median |update| when\nmoving (deg)', upd_resid_sd='Update noise\n(resid. SD, deg)',
             secs_trial='Seconds per trial', score_slope='Score slope\n(points/block)', score_sd='Score SD over blocks',
             partial_upd='Partial-update fraction', abs_pe_lo='Mean |pe|, low (deg)', abs_pe_hi='Mean |pe|, high (deg)')

# ============ 1. metric distributions with reliability ============
SHORT = dict(score='Score\n(pts/block)', hit='Hit rate\n', p_large='P(large)\n', width_sens='Width sens.\nP(L|hi)−P(L|lo)',
             width_switch_100='Width switches\n/100 trials', track_sd='Tracking err.\nSD (deg)', lr='Learning rate\n(slope)',
             lr_diff='LR low −\nLR high', upd_resid_sd='Update noise\n(deg)', no_move='No-move\nfraction',
             full_upd='Full-update\nfraction', over_upd='Over-update\nfraction', med_abs_upd_move='Median |upd|\nmoving (deg)',
             secs_trial='Seconds\nper trial', large_after_miss='P(L|miss)−\nP(L|hit)', score_slope='Score slope\n(pts/block)')
show = ['score', 'hit', 'p_large', 'width_sens', 'width_switch_100', 'track_sd',
        'lr', 'lr_diff', 'upd_resid_sd', 'no_move', 'full_upd', 'over_upd', 'med_abs_upd_move', 'secs_trial',
        'large_after_miss', 'score_slope']
fig, axs = plt.subplots(2, 8, figsize=(FULL_W, 3.6))
rng = np.random.default_rng(0)
for ax, m in zip(axs.flat, show):
    jit = rng.uniform(-0.25, 0.25, 30)
    ax.scatter(jit, M[m], s=9, c=[devcol(k) for k in M.keyboard], lw=0, alpha=0.9)
    ax.hlines(M[m].median(), -0.4, 0.4, color=C['ink'], lw=1)
    ax.set_xlim(-0.6, 0.6); ax.set_xticks([])
    rel = R.loc[m, 'rel_SB']
    ax.set_title(SHORT[m], fontsize=6.3, fontweight='bold', loc='center')
    ax.text(0.5, -0.04, f'rel {rel:.2f}', transform=ax.transAxes, ha='center', va='top', fontsize=6.5,
            color=C['ink'] if rel >= 0.7 else C['bad'])
    ax.tick_params(labelsize=6)
    ax.grid(axis='x', visible=False)
axs[0, 0].legend(handles=[Line2D([], [], marker='o', ls='', color=C['kbd'], label='keyboard', ms=3),
                          Line2D([], [], marker='o', ls='', color=C['mouse'], label='mouse', ms=3)],
                 loc='lower left', fontsize=6, handletextpad=0.1, borderaxespad=0.1)
save(fig, f'{FIG}/metric_distributions')

# ============ 2. clustered Spearman correlation matrix ============
cm = ['score', 'hit', 'p_large', 'width_sens', 'width_switch_100', 'large_after_miss', 'track_sd', 'upd_resid_sd',
      'lr', 'lr_diff', 'lr_median_ratio', 'no_move', 'full_upd', 'partial_upd', 'over_upd', 'wrong_dir',
      'med_abs_upd_move', 'secs_trial', 'keyboard', 'score_slope']
lab = {**LABEL, 'keyboard': 'Keyboard (1/0)'}
rho = M[cm].corr(method='spearman')
dist = 1 - np.abs(rho.values); np.fill_diagonal(dist, 0)
o = leaves_list(linkage(squareform(dist, checks=False), 'average'))
rr = rho.iloc[o, o]
fig, ax = plt.subplots(figsize=(FULL_W, 5.3))
im = ax.imshow(rr.values, cmap=DIV.reversed(), vmin=-1, vmax=1)
names = [lab[c].replace('\n', ' ') for c in rr.columns]
ax.set_xticks(range(len(cm))); ax.set_xticklabels(names, rotation=60, ha='right', fontsize=6.5)
ax.set_yticks(range(len(cm))); ax.set_yticklabels(names, fontsize=6.5)
ax.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)):
        if i != j and abs(rr.values[i, j]) >= 0.5:
            ax.text(j, i, f'{rr.values[i, j]:.1f}'.replace('0.', '.'), ha='center', va='center', fontsize=5,
                    color='white' if abs(rr.values[i, j]) > 0.75 else C['ink'])
cb = fig.colorbar(im, ax=ax, shrink=0.6, label='Spearman ρ (n = 30)')
ax.set_title('Spearman correlations among participant metrics (hierarchically ordered; |ρ| ≥ .5 printed)')
save(fig, f'{FIG}/correlation_matrix')

# ============ 3. what explains score ============
wt = np.where(M.p_large < 0.10, 's', np.where(M.p_large > 0.90, 'D', 'o'))
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.5))
def lab_scatter(ax, x, y):
    for mk in ['o', 's', 'D']:
        sel = wt == mk
        ax.scatter(M[x][sel], M[y][sel], s=14, marker=mk, c=[devcol(k) for k in M.keyboard[sel]], lw=0)
    # label only the participants discussed in the text, with hand-set offsets (points) so labels clear markers
    off = LABEL_OFF.get(x, {})
    for sid in NOTABLE:
        r = M[M['sub'] == sid].iloc[0]
        o = off.get(sid, (3, 1.5)); far = abs(o[0]) > 15 or abs(o[1]) > 9
        ax.annotate('P' + str(sid), (r[x], r[y]), xytext=o, textcoords='offset points', fontsize=6, color=C['ink'],
                    ha='center' if far else 'left', va='center' if far else 'baseline',
                    arrowprops=dict(arrowstyle='-', lw=0.4, color=C['grey'], shrinkA=1, shrinkB=2) if far else None)
NOTABLE = [11, 21, 14, 3, 15, 4, 2, 13]
LABEL_OFF = {'track_sd': {14: (-14, 2), 21: (-14, -7), 2: (-30, -40), 4: (-20, -45), 13: (22, 18), 11: (3, 1.5)},
             'upd_resid_sd': {14: (-14, -7), 4: (-35, 18), 3: (-25, 25), 2: (3, -6), 11: (20, -12)},
             'lr': {2: (-12, 3), 4: (3, -6), 3: (-10, 4)}}
def rho_s(a, b):
    v = stats.spearmanr(a, b).statistic
    return f'{v:.2f}'.replace('-0.00', '0.00').replace('-', '\u2212')
ax = axs[0]; lab_scatter(ax, 'track_sd', 'score')
ax.set_xlabel('Tracking error SD (deg)'); ax.set_ylabel('Score (points/block)')
ax.set_title(f'Score vs tracking err. (ρ {rho_s(M.track_sd, M.score)})'); panel_label(ax, 'a')
ax = axs[1]; lab_scatter(ax, 'upd_resid_sd', 'track_sd')
ax.set_xlabel('Update noise (resid. SD, deg)'); ax.set_ylabel('Tracking error SD (deg)')
ax.set_title(f'Track. err. vs update noise (ρ {rho_s(M.upd_resid_sd, M.track_sd)})'); panel_label(ax, 'b')
ax = axs[2]; lab_scatter(ax, 'lr', 'score')
ax.set_xlabel('Learning rate (slope of upd on pe)'); ax.set_ylabel('Score (points/block)')
ax.set_title(f'Score vs learning rate (ρ {rho_s(M.lr, M.score)})'); panel_label(ax, 'c')
h = [Line2D([], [], marker='o', ls='', color=C['kbd'], label='keyboard', ms=3.5),
     Line2D([], [], marker='o', ls='', color=C['mouse'], label='mouse', ms=3.5),
     Line2D([], [], marker='o', ls='', color=C['grey'], label='mixed width', ms=3.5),
     Line2D([], [], marker='s', ls='', color=C['grey'], label='fixed small', ms=3.5),
     Line2D([], [], marker='D', ls='', color=C['grey'], label='fixed large', ms=3.5)]
fig.legend(handles=h, loc='outside lower center', ncol=5, fontsize=6.5)
save(fig, f'{FIG}/score_predictors')

# ============ 4. PCA ============
Lg = pd.read_csv(f'{D}/tables/pca_loadings.csv', index_col=0)
fig = plt.figure(figsize=(FULL_W, 3.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.75])
for i, (a, b) in enumerate([('PC1', 'PC2'), ('PC1', 'PC3')]):
    ax = fig.add_subplot(gs[i])
    for mk in ['o', 's', 'D']:
        sel = wt == mk
        ax.scatter(M[a][sel], M[b][sel], s=16, marker=mk, c=[devcol(k) for k in M.keyboard[sel]], lw=0)
    for _, r in M.iterrows():
        ax.annotate('P' + str(int(r['sub'])), (r[a], r[b]), xytext=(2, 1), textcoords='offset points', fontsize=5.5, color=C['ink2'])
    ax.axhline(0, color=C['light'], lw=0.6); ax.axvline(0, color=C['light'], lw=0.6)
    ax.set_xlabel(f'{a} (31.7%): + = imprecise, slow')
    ax.set_ylabel({'PC2': 'PC2 (25.9%): + = big updates, width switching', 'PC3': 'PC3 (16.7%): + = sticky (no-move)'}[b])
    ax.set_title(f'Participants in {a}–{b} space'); panel_label(ax, 'ab'[i])
ax = fig.add_subplot(gs[2])
Lp = Lg[['PC1', 'PC2', 'PC3']]
im = ax.imshow(Lp.values, cmap=DIV.reversed(), vmin=-0.6, vmax=0.6, aspect='auto')
ax.set_yticks(range(len(Lp))); ax.set_yticklabels([LABEL[c].replace('\n', ' ') for c in Lp.index], fontsize=5.5)
ax.set_xticks(range(3)); ax.set_xticklabels(['PC1', 'PC2', 'PC3']); ax.grid(False)
for i in range(len(Lp)):
    for j in range(3):
        ax.text(j, i, f'{Lp.values[i, j]:.2f}', ha='center', va='center', fontsize=5)
ax.set_title('Loadings'); panel_label(ax, 'c')
fig.legend(handles=h, loc='outside lower center', ncol=5, fontsize=6.5)
save(fig, f'{FIG}/pca_participants')

# ============ 5. fingerprint: update vs pe ============
fig, axs = plt.subplots(5, 6, figsize=(FULL_W, 7.6), sharex=True, sharey=True)
xx = np.array([-90, 90])
for ax, s in zip(axs.flat, order):
    r = M[M['sub'] == s].iloc[0]
    d = T[(T['sub'] == s) & T.upd_c.notna()]
    for reg, col in [(0, C['lo']), (1, C['hi'])]:
        e = d[d.hi == reg]
        ax.scatter(e.pe, e.upd_c, s=1.0, c=col, alpha=0.35, lw=0, rasterized=True)
    ax.plot(xx, xx, color=C['grey'], lw=0.6, ls='--')
    ax.plot(xx, r.lr_lo * xx, color=C['lo'], lw=1.0)
    ax.plot(xx, r.lr_hi * xx, color=C['hi'], lw=1.0)
    ax.set_xlim(-90, 90); ax.set_ylim(-90, 90)
    ax.set_xticks([-60, 0, 60]); ax.set_yticks([-60, 0, 60]); ax.tick_params(labelsize=5.5)
    ax.set_title(f'P{s} {r.dev}  {r.score:.0f}', fontsize=7, pad=2)
    ax.text(0.03, 0.97, f'stay {100*r.no_move:.0f}%\nnoise {r.upd_resid_sd:.0f}°', transform=ax.transAxes,
            fontsize=6, va='top', ha='left', color=C['ink'])
    ax.text(0.97, 0.03, f'L {r.p_large_lo:.2f}', transform=ax.transAxes, fontsize=6, va='bottom', ha='right', color=C['lo'])
    ax.text(0.97, 0.15, f'L {r.p_large_hi:.2f}', transform=ax.transAxes, fontsize=6, va='bottom', ha='right', color=C['hi'])
for ax in axs[-1]: ax.set_xlabel('pe (deg)', fontsize=6.5)
for ax in axs[:, 0]: ax.set_ylabel('update (deg)', fontsize=6.5)
fig.suptitle('Participant fingerprints: update after trial t vs prediction error on t (sorted by score; K = keyboard, M = mouse)',
             fontsize=7.5, x=0.0, ha='left')
fig.legend(handles=[Line2D([], [], color=C['lo'], label='low SD (10°): points, slope, P(large)'),
                    Line2D([], [], color=C['hi'], label='high SD (30°)'),
                    Line2D([], [], color=C['grey'], ls='--', label='full update (slope 1)')],
           loc='outside lower center', ncol=3, fontsize=6.5)
save(fig, f'{FIG}/fingerprint_updates')

# ============ 6. fingerprint: width use per block ============
fig, axs = plt.subplots(5, 6, figsize=(FULL_W, 6.4), sharex=True, sharey=True)
for ax, s in zip(axs.flat, order):
    r = M[M['sub'] == s].iloc[0]
    p = PB[PB['sub'] == s].sort_values('block')
    ax.plot(p.block, p.p_large_lo, color=C['lo'], lw=0.9, marker='o', ms=1.6)
    ax.plot(p.block, p.p_large_hi, color=C['hi'], lw=0.9, marker='o', ms=1.6)
    ax.set_ylim(-0.05, 1.05); ax.set_xlim(-0.5, 14.5)
    ax.set_xticks([0, 7, 14]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=5.5)
    ax.set_title(f'P{s} {r.dev}  {r.score:.0f}  sw {r.width_switch_100:.1f}', fontsize=7, pad=2)
for ax in axs[-1]: ax.set_xlabel('block', fontsize=6.5)
for ax in axs[:, 0]: ax.set_ylabel('P(large)', fontsize=6.5)
fig.suptitle('Width fingerprints: P(large paddle) per block in each regime (sorted by score; sw = width switches per 100 trial-to-trial transitions)',
             fontsize=7.5, x=0.0, ha='left')
fig.legend(handles=[Line2D([], [], color=C['lo'], label='low-SD trials'), Line2D([], [], color=C['hi'], label='high-SD trials')],
           loc='outside lower center', ncol=2, fontsize=6.5)
save(fig, f'{FIG}/fingerprint_width')

# ============ 7. early vs late stability ============
sm_ = ['p_large', 'width_sens', 'no_move', 'lr', 'track_sd', 'secs_trial']
flag = {'p_large': [10, 13, 15, 9], 'no_move': [8, 23, 14], 'lr': [21], 'width_sens': [17, 20, 29], 'track_sd': [21], 'secs_trial': []}
fig, axs = plt.subplots(1, 6, figsize=(FULL_W, 1.9))
for ax, m in zip(axs, sm_):
    a, b = Ea[m], La[m]
    lo_, hi_ = min(a.min(), b.min()), max(a.max(), b.max()); pad = 0.05 * (hi_ - lo_)
    ax.plot([lo_ - pad, hi_ + pad], [lo_ - pad, hi_ + pad], color=C['grey'], lw=0.6, ls='--')
    ax.scatter(a, b, s=9, c=[devcol(k) for k in M.keyboard], lw=0)
    for s in flag[m]:
        ax.annotate('P' + str(s), (a[s], b[s]), xytext=(2, -5), textcoords='offset points', fontsize=5.5, color=C['ink'])
    ax.set_xlim(lo_ - pad, hi_ + pad); ax.set_ylim(lo_ - pad, hi_ + pad)
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(f'{LABEL[m].split(chr(10))[0]}\nρ = {R.loc[m, "r_early_late"]:.2f}', fontsize=6.5)
    ax.tick_params(labelsize=5.5)
    ax.set_xlabel('blocks 0–4', fontsize=6.5)
axs[0].set_ylabel('blocks 10–14', fontsize=6.5)
save(fig, f'{FIG}/stability_early_late')

# ============ 8. example traces ============
def trace(ax, s, blk, title):
    d = T[(T['sub'] == s) & (T.block == blk)].sort_values('trial')
    ref = np.rad2deg(np.unwrap(np.deg2rad(d.hmean.values)))
    t = d.trial.values
    pad = ref + cdiff(d.betloc.values, d.hmean.values)
    ob = ref + cdiff(d.obs.values, d.hmean.values)
    half = d.betwid.values / 2
    # regime shading
    for i in range(len(t)):
        if d.hi.values[i]:
            ax.axvspan(t[i] - 0.5, t[i] + 0.5, color=C['light'], alpha=0.35, lw=0)
    ax.bar(t, 2 * half, bottom=pad - half, width=0.8, color=C['paddle'], alpha=0.35, lw=0)
    ax.plot(t, ref, color=C['hmean'], lw=1.0)
    hit = d.hit.values == 1
    ax.scatter(t[hit], ob[hit], s=5, color=C['obs'], lw=0, zorder=3)
    ax.scatter(t[~hit], ob[~hit], s=7, facecolor='white', edgecolor=C['obs'], lw=0.6, zorder=3)
    ax.set_xlim(-1, 100); ax.set_ylabel('angle (deg, unwrapped)', fontsize=6.5)
    sc = B[(B['sub'] == s) & (B.block == blk)].score.iloc[0]
    ax.set_title(f'P{s}: {title}; block {blk} (median-scoring block), score {sc}', fontsize=7.5)
    ax.tick_params(labelsize=6)
def med_block(s):
    b = B[B['sub'] == s]; return int(b.iloc[np.argmin(np.abs(b.score.values - b.score.median()))].block)
ex = [(11, 6, 'Best overall (keyboard; partial updates, adaptive width)'),
      (4, 2, 'Sticky mover (mouse; 70% no-move trials, large jumps when moving)'),
      (2, 9, 'Fixed large paddle (mouse; 97% large)'),
      (14, 6, 'Lowest-scoring mouse user (noisy updates, always small)')]
fig, axs = plt.subplots(len(ex), 1, figsize=(FULL_W, 7.0), sharex=True)
for ax, (s, blk, ttl) in zip(axs, ex):
    trace(ax, s, med_block(s), ttl)
axs[-1].set_xlabel('trial')
fig.legend(handles=[Line2D([], [], color=C['hmean'], label='generative mean'),
                    Line2D([], [], marker='o', ls='', color=C['obs'], label='beam (hit)', ms=3),
                    Line2D([], [], marker='o', ls='', mfc='white', mec=C['obs'], label='beam (miss)', ms=3),
                    plt.Rectangle((0, 0), 1, 1, color=C['paddle'], alpha=0.35, label='paddle'),
                    plt.Rectangle((0, 0), 1, 1, color=C['light'], alpha=0.35, label='high-SD trials')],
           loc='outside lower center', ncol=5, fontsize=6.5)
save(fig, f'{FIG}/example_traces')

# ============ 9. strategy changes ============
chg = [(13, 'p_large'), (10, 'p_large'), (15, 'p_large'), (23, 'no_move'), (8, 'no_move'), (21, 'score')]
CHG_BLOCK = {13: 6, 10: 3, 15: 13, 23: 3, 8: 3, 21: 2}   # first block after the change (permutation-scan split / visual)
fig, axs = plt.subplots(1, 6, figsize=(FULL_W, 1.8), sharex=True)
for ax, (s, m) in zip(axs, chg):
    p = PB[PB['sub'] == s].sort_values('block')
    y = p[m] if m != 'score' else B[B['sub'] == s].sort_values('block').score
    colr = {'p_large': C['large'], 'no_move': C['ink'], 'score': C['human']}[m]
    ax.axvline(CHG_BLOCK[s] - 0.5, color=C['grey'], lw=0.8, ls='--')
    ax.plot(p.block, y, color=colr, marker='o', ms=2, lw=1)
    panel_label(ax, 'abcdef'[chg.index((s, m))])
    if m != 'score':
        ax.set_ylim(-0.05, 1.05)
    r = M[M['sub'] == s].iloc[0]
    ax.set_title(f'P{s} {r.dev}: {dict(p_large="P(large)", no_move="no-move frac.", score="score")[m]}', fontsize=6.5)
    ax.set_xlabel('block', fontsize=6.5); ax.tick_params(labelsize=5.5)
    ax.set_xticks([0, 7, 14])
    if s == 21: ax.set_ylabel('points/block', fontsize=6.5)
axs[0].set_ylabel('proportion of trials', fontsize=6.5)
save(fig, f'{FIG}/strategy_changes')
print('done')
