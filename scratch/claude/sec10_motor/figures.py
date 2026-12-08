"""Section 10 figures. Run after analysis.py."""
import sys, json
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from matplotlib.lines import Line2D

HERE = f'{WORK}/sec10_motor'; F = f'{HERE}/figs'
T = pd.read_pickle(f'{HERE}/derived/T.pkl'); S = pd.read_pickle(f'{HERE}/derived/S.pkl')
CMP = pd.read_csv(f'{HERE}/tables/group_comparison.csv')
cur = pd.read_csv(f'{HERE}/tables/curves_by_abspe.csv')
BU = pd.read_csv(f'{HERE}/tables/block_upd_on_grid.csv', index_col=0)
t0 = pd.read_csv(f'{HERE}/tables/block_starts.csv')
dcol = lambda k: C['kbd'] if k else C['mouse']
leg_dev = [Line2D([], [], marker='o', ls='', color=C['kbd'], label='keyboard (n=15)'),
           Line2D([], [], marker='o', ls='', color=C['mouse'], label='mouse/touchpad (n=15)')]

# ---------- fig 1: device classification ----------
fig = plt.figure(figsize=(FULL_W, 4.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1])
ax = fig.add_subplot(gs[0, 0])
o = S.sort_values('upd_on_grid').index
xs = np.arange(30)
ax.scatter(xs, S.loc[o, 'pos_on_grid'], s=16, c=[dcol(k) for k in S.loc[o, 'kbd']], label='positions', zorder=3)
ax.scatter(xs, S.loc[o, 'upd_on_grid'], s=26, facecolors='none', edgecolors=[dcol(k) for k in S.loc[o, 'kbd']], lw=0.8, zorder=3)
i8 = list(o).index(8)
ax.annotate('P8: mixed (keyboard,\n3 blocks with mouse)', (i8, S.loc[8, 'pos_on_grid']), xytext=(i8 - 16, 0.78), fontsize=7,
            arrowprops=dict(arrowstyle='-', color=C['grey'], lw=0.6))
ax.set_xticks([]); ax.set_xlabel('participants (sorted)'); ax.set_ylabel('fraction on 1.5° grid')
ax.set_ylim(-0.05, 1.05)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C['ink2'], label='paddle positions'),
                   Line2D([], [], marker='o', ls='', mfc='none', color=C['ink2'], label='non-zero updates')] + leg_dev,
          loc='center left', bbox_to_anchor=(0.0, 0.38), fontsize=6.5)
ax.set_title('Per participant: share of values on the 1.5° grid'); panel_label(ax, 'a')

ax = fig.add_subplot(gs[:, 1])
order = list(S[S.kbd].sort_values('upd_on_grid').index) + list(S[~S.kbd].sort_values('upd_on_grid').index)
im = ax.imshow(BU.loc[order].values, aspect='auto', cmap=SEQ, vmin=0, vmax=1, interpolation='nearest')
ax.set_yticks(range(30)); ax.set_yticklabels([f'P{s}' for s in order], fontsize=5.5)
for lab, k in zip(ax.get_yticklabels(), order): lab.set_color(dcol(S.loc[k, 'kbd']))
ax.set_xticks(range(15)); ax.set_xticklabels(range(15), fontsize=6); ax.set_xlabel('block (0-based)')
ax.grid(False); ax.axhline(14.5, color='white', lw=2)
cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02); cb.set_label('non-zero updates on grid', fontsize=7); cb.ax.tick_params(labelsize=6)
ax.set_title('Per block: grid share of non-zero updates'); panel_label(ax, 'c')

ax = fig.add_subplot(gs[1, 0])
d = T[(T['sub'] == 8) & (T.block == 5)]
ax.plot(d.trial, d.betloc_raw, color=C['ink2'], lw=0.8, zorder=2)
ax.scatter(d.trial, d.betloc_raw, s=7, c=np.where(d.on_grid == 1, C['kbd'], C['mouse']), zorder=3)
ax.axvspan(45.5, 80.5, color=C['mouse'], alpha=0.12, lw=0)
ax.text(63, 30, 'continuous\n(mouse)', ha='center', fontsize=6.5, color=C['ink2'])
ax.text(90, 30, 'off-grid base +\n1.5° steps', ha='center', fontsize=6.5, color=C['ink2'])
ax.set_xlabel('trial'); ax.set_ylabel('betloc_raw (deg)')
ax.set_title('P8, block 5: keys, mouse, keys again'); panel_label(ax, 'b')
save(fig, f'{F}/fig1_device_classification')

# ---------- fig 2: update sizes ----------
fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 4.3))
bins = np.arange(0, 20.01, 0.125)
for ax, k, lab in [(axs[0, 0], True, 'Keyboard: a comb at multiples of 1.5°'), (axs[0, 1], False, 'Mouse/touchpad: continuum, excess below 1°')]:
    u = T[(T.kbd == k) & T.upd_c.notna()].upd_c.abs()
    pz = (u < 1e-9).mean()
    if k:
        st = np.round(u[u > 1e-9] / 1.5).astype(int).value_counts().sort_index()
        st = st[st.index <= 13]
        ax.bar(st.index * 1.5, st.values, width=0.35, color=dcol(k))
        ax.set_ylabel('updates (pooled)')
    else:
        ax.hist(u[u > 1e-9], bins=bins, color=dcol(k), rasterized=True)
    ax.set_xlim(0, 20); ax.set_xlabel('|update| (deg), non-zero only')
    if not k: ax.set_ylabel('updates (pooled), 0.125° bins')
    ax.text(0.98, 0.95, f'exact zeros: {pz:.1%} of updates\n(not shown)', transform=ax.transAxes, ha='right', va='top', fontsize=7)
    ax.set_title(lab)
    if k: ax.set_xticks(np.arange(0, 21, 3))
panel_label(axs[0, 0], 'a'); panel_label(axs[0, 1], 'b')
ax = axs[1, 0]
lb = np.arange(-2.6, 2.61, 0.1)
for k in [False]:
    u = T[(T.kbd == k) & T.upd_c.notna()].upd_c.abs(); u = u[u > 1e-9]
    ax.hist(np.log10(u), bins=lb, color=C['mouse'], rasterized=True)
ax.axvline(np.log10(1.5), color=C['kbd'], lw=0.8, ls='--'); ax.text(np.log10(1.5) - 0.07, ax.get_ylim()[1] * 0.85, 'smallest keyboard\nstep (1.5°)', fontsize=6.5, color=C['kbd'], ha='right')
ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xticklabels(['0.01', '0.1', '1', '10', '100'])
ax.set_xlabel('|update| (deg, log scale), non-zero, mouse users'); ax.set_ylabel('updates (pooled)')
ax.set_title('Mouse: no gap between "jitter" and moves'); panel_label(ax, 'c')
ax = axs[1, 1]
for k in [True, False]:
    s = S[S.kbd == k]
    ax.scatter(s.p_zero, s['p_0_1'], s=18, color=dcol(k), zorder=3, label=('keyboard' if k else 'mouse/touchpad'))
ax.set_xlabel('P(update exactly 0)'); ax.set_ylabel('P(0 < |update| < 1°)')
ax.legend(loc='upper right'); ax.set_title('Per participant: exact zeros vs tiny moves'); panel_label(ax, 'd')
save(fig, f'{F}/fig2_update_sizes')

# ---------- fig 3: update vs pe ----------
cen = {s: float(s.strip('(]').split(',')[0]) / 2 + float(s.strip('(]').split(',')[1]) / 2 for s in cur.apeb.unique()}
cur['c'] = cur.apeb.map(cen)
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.5))
for ax, col, yl, tt in [(axs[0], 'frac_corr', 'median update / |pe|', 'Fraction of error corrected'),
                        (axs[1], 'nomove', 'P(update exactly 0)', 'P(no move) vs |pe|')]:
    for k in [True, False]:
        d = cur[cur.kbd == k]
        for s, ds in d.groupby('sub'):
            ax.plot(ds.c, ds[col], color=dcol(k), lw=0.4, alpha=0.35)
        m = d.groupby('c')[col].agg(['mean', sem])
        ax.errorbar(m.index, m['mean'], m['sem'], color=dcol(k), lw=1.6, capsize=0, marker='o', ms=2.5,
                    label=('keyboard' if k else 'mouse/touchpad'))
    ax.set_xscale('log'); ax.set_xticks([2, 5, 10, 20, 50, 100]); ax.set_xticklabels([2, 5, 10, 20, 50, 100])
    ax.set_xlabel('|prediction error| (deg, bin centre)'); ax.set_ylabel(yl); ax.set_title(tt)
axs[0].set_ylim(-0.3, 1.1); axs[0].legend(loc='upper left', fontsize=6.5)
panel_label(axs[0], 'a'); panel_label(axs[1], 'b')
ax = axs[2]
x = pd.read_pickle(f'{HERE}/derived/x.pkl')
b = np.arange(0, 6.01, 0.125)
for k in [True, False]:
    le = x[(x.kbd == k)].land_err
    ax.hist(le[le < 6], bins=b, histtype='step', color=dcol(k), lw=1.2, density=False, label=('keyboard' if k else 'mouse/touchpad'))
ax.set_xlabel('|next paddle − beam| (deg)'); ax.set_ylabel('updates (pooled)')
ax.set_title('No pile-up exactly on the beam'); panel_label(ax, 'c'); ax.legend(fontsize=6.5)
save(fig, f'{F}/fig3_update_vs_pe')

# ---------- fig 4: unwrapped coordinate ----------
fig = plt.figure(figsize=(FULL_W, 4.2))
gs = fig.add_gridspec(2, 2, width_ratios=[2.1, 1])
for r, (s, k) in enumerate([(0, True), (10, False)]):
    ax = fig.add_subplot(gs[r, 0])
    d = T[T['sub'] == s]
    ax.plot(d.gtrial, d.betloc_raw, color=dcol(k), lw=0.5, rasterized=True)
    for bb in range(1, 15): ax.axvline(100 * bb, color=C['light'], lw=0.6, zorder=0)
    for yv in [-360, 360]: ax.axhline(yv, color=C['grey'], lw=0.6, ls='--')
    ax.set_ylim(-400, 400); ax.set_yticks([-360, -180, 0, 180, 360]); ax.set_ylabel('betloc_raw (deg)')
    ax.set_title(f'P{s} ({"keyboard" if k else "mouse/touchpad"}): raw coordinate over the session')
    panel_label(ax, 'ab'[r])
    if r == 1: ax.set_xlabel('trial in session (block boundaries = grey lines)')
ax = fig.add_subplot(gs[:, 1])
x = T[T.upd.notna()]
dd = x[np.abs(x.upd - x.upd_c) > 1e-6]
s_ = dd.betloc_raw + dd.upd_c
wr = ((s_ >= 360) | (s_ <= -360)) & (np.abs(np.fmod(s_, 360) - dd.next_raw) < 1e-6)
for k in [True, False]:
    for w_, mk in [(True, 'x'), (False, 'o')]:
        q = dd[(dd.kbd == k) & (wr == w_)]
        ax.scatter(q.upd_c, q.upd, s=10 if w_ else 6, marker=mk, lw=0.7, color=dcol(k), alpha=0.85, rasterized=True)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C['kbd'], label='keyboard'),
                   Line2D([], [], marker='o', ls='', color=C['mouse'], label='mouse/touchpad'),
                   Line2D([], [], marker='x', ls='', color=C['ink2'], label='wrap at ±360 (fmod)'),
                   Line2D([], [], marker='o', ls='', color=C['ink2'], label='net path the long way')],
          loc='upper right', fontsize=6)
xx = np.array([-180, 180])
for off in [-360, 360]: ax.plot(xx, xx + off, color=C['grey'], lw=0.6, ls='--')
ax.set_xlabel('upd_c, shortest path (deg)'); ax.set_ylabel('upd, raw difference (deg)')
ax.set_xlim(-185, 185); ax.set_xticks([-180, -90, 0, 90, 180])
ax.set_title(f'The {len(dd)} updates where\nupd ≠ upd_c')
ax.text(-170, -520, 'dashed: upd = upd_c ± 360', fontsize=6.5, color=C['ink2'])
panel_label(ax, 'c')
save(fig, f'{F}/fig4_raw_coordinate')

# ---------- fig 5: block starts ----------
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4), gridspec_kw=dict(width_ratios=[1.5, 0.8, 1.1]))
ax = axs[0]
hb = np.arange(-360, 361, 15)
for k in [True, False]:
    v = t0[t0.kbd == k].betloc_raw
    ax.hist(v, bins=hb, histtype='step', lw=1.2, color=dcol(k), label=('keyboard' if k else 'mouse/touchpad'))
ax.set_xticks([-360, -180, 0, 180, 360]); ax.set_xlabel('betloc_raw on trial 0 of block (deg)'); ax.set_ylabel('blocks')
ax.set_title('Paddle at block start (450 blocks)'); ax.legend(fontsize=6.5); panel_label(ax, 'a')
ax = axs[1]
rng = np.random.default_rng(1)
for i, k in enumerate([True, False]):
    v = S[S.kbd == k].t0_zero_frac
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=dcol(k), zorder=3)
    ax.errorbar(i + 0.32, v.mean(), sem(v), color=C['ink'], marker='o', ms=3, capsize=0)
ax.set_xticks([0, 1]); ax.set_xticklabels(['kbd', 'mouse']); ax.set_xlim(-0.5, 1.6)
ax.set_ylabel('fraction of blocks'); ax.set_title('Paddle exactly 0\non trial 0'); panel_label(ax, 'b')
ax = axs[2]
tt = t0[t0.block > 0]
w = 0.35
for i, k in enumerate([True, False]):
    m = tt[tt.kbd == k].groupby('large_prevlast').large.agg(['mean', 'size'])
    se = np.sqrt(m['mean'] * (1 - m['mean']) / m['size'])
    ax.bar(np.arange(2) + (i - 0.5) * w, m['mean'], w * 0.9, yerr=se, color=dcol(k), label=('keyboard' if k else 'mouse/touchpad'),
           error_kw=dict(lw=0.8))
ax.set_xticks([0, 1]); ax.set_xticklabels(['small', 'large']); ax.set_xlabel('width on last trial of previous block')
ax.set_ylabel('P(large on trial 0)'); ax.set_ylim(0, 1); ax.legend(fontsize=6.5, loc='upper left')
ax.set_title('Block-start width (blocks 1–14)'); panel_label(ax, 'c')
save(fig, f'{F}/fig5_block_start')

# ---------- fig 6: group comparison ----------
lab = dict(score='score (pts/block)', hit='hit rate', abs_err_mean='tracking error (deg)', lr_slope='slope of upd_c on PE',
           p_no_move='P(update = 0)', p_jump_beam_3='P(land < 3° of beam)', p_large='P(large)', p_switch='P(width switch)',
           width_sens='P(lg|hi) − P(lg|lo)', sec_per_trial='s per trial (median)')
ms = list(lab)
fig, axs = plt.subplots(2, 5, figsize=(FULL_W - 0.15, 3.8))
for ax, m in zip(axs.flat, ms):
    for i, k in enumerate([True, False]):
        v = S[S.kbd == k][m]
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=9, color=dcol(k), zorder=3, alpha=0.9)
        ax.errorbar(i + 0.33, v.mean(), sem(v), color=C['ink'], marker='o', ms=3, capsize=0, zorder=4)
    ax.set_title(lab[m], fontsize=7.5, fontweight='normal')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['kbd', 'mouse']); ax.set_xlim(-0.5, 1.6)
    ax.tick_params(labelsize=7)
save(fig, f'{F}/fig6_group_comparison')
print('done')
