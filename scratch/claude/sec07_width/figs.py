"""Section 07 figures. Run after analysis.py: python3 figs.py"""
import sys, json
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec07_width'
F = f'{OUT}/figs'; TB = f'{OUT}/tables'
R = json.load(open(f'{OUT}/results.json'))
T, B = load(); T = T.sort_values(['sub', 'gtrial']).reset_index(drop=True)
P = pd.read_csv(f'{TB}/per_participant_width.csv', index_col=0)
reg = P.index[P.group == 'regular'].values; rare = P.index[P.group == 'rare'].values
GC = {'regular': C['human'], 'rare': C['grey']}

# ---------- Fig 1: base rates, sensitivity, switch rate ----------
fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.45), gridspec_kw=dict(width_ratios=[1, 1, 1]))
a = ax[0]
a.plot([0, 1], [0, 1], color=C['light'], lw=0.8, zorder=0)
for g, mk in [('regular', 'o'), ('rare', 'o')]:
    q = P[P.group == g]
    a.scatter(q.pL_lo, q.pL_hi, s=16, marker=mk, facecolor=GC[g] if g == 'regular' else 'white',
              edgecolor=GC[g], lw=0.8, label=f'{g} switchers (n={len(q)})', zorder=3)
a.errorbar(P.pL_lo.mean(), P.pL_hi.mean(), xerr=sem(P.pL_lo), yerr=sem(P.pL_hi), color=C['bad'], marker='D', ms=4, lw=1, zorder=4, label='mean ± s.e.m. (n=30)')
a.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel='P(large | low variance)', ylabel='P(large | high variance)', aspect='equal')
a.set_title('Width vs generative regime'); a.legend(loc='lower right', fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
panel_label(a, 'a')
a = ax[1]
order = P.sort_values('sw_per_block').index
y = np.arange(30)
cols = [GC[P.group[s]] for s in order]
a.scatter(P.loc[order, 'sw_per_block'], y, s=12, c=cols, zorder=3)
a.axvline(R['regime_switches_per_block_mean'], color=C['hi'], lw=1, ls='--')
a.text(R['regime_switches_per_block_mean'] * 1.08, 1.0, 'regime switches\nper block (5.2)', color=C['hi'], fontsize=6.5, va='bottom')
a.set_xscale('log'); a.set_xlim(0.08, 40); a.set_yticks([]); a.set_ylabel('participants (sorted)')
a.set_xlabel('within-block width switches per block')
a.set_title('Width switch rate'); panel_label(a, 'b')
a = ax[2]
for g in ['regular', 'rare']:
    q = P[P.group == g]
    a.scatter(q.sw_per_block, q.d, s=16, facecolor=GC[g] if g == 'regular' else 'white', edgecolor=GC[g], lw=0.8, zorder=3)
a.axhline(0, color=C['light'], lw=0.8)
a.set_xscale('log'); a.set_xlim(0.08, 40)
a.set_xlabel('width switches per block'); a.set_ylabel('sensitivity  P(L|high) − P(L|low)')
a.set_title('Sensitivity needs switching'); panel_label(a, 'c')
save(fig, f'{F}/width_base_rates')

# ---------- Fig 2: rasters ----------
ordr = list(P[P.group == 'rare'].sort_values('pL').index) + list(P[P.group == 'regular'].sort_values('d').index)
cS, cL = np.array(to_rgb(C['small'])), np.array(to_rgb(C['large']))
cLo, cHi = np.array(to_rgb(C['lo'])), np.array(to_rgb(C['hi']))
white = np.ones(3)
fig = plt.figure(figsize=(FULL_W, 7.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.35])
a = fig.add_subplot(gs[0])
img = np.zeros((30, 1500 + 14 * 6, 3)) + 1
for i, s in enumerate(ordr):
    q = T[T['sub'] == s]
    for b in range(15):
        L = q[q.block == b].large.values
        x0 = b * 106
        img[i, x0:x0 + 100] = np.where(L[:, None] == 1, cL, cS)
a.imshow(img, aspect='auto', interpolation='nearest')
a.set_yticks(range(30)); a.set_yticklabels([f'P{s}' for s in ordr], fontsize=5.5)
a.set_xticks([b * 106 + 50 for b in range(15)]); a.set_xticklabels(range(15)); a.set_xlabel('block (100 trials each)')
a.grid(False); a.axhline(len(rare) - 0.5, color=C['ink'], lw=0.8)
a.text(1.005, (len(rare) - 1) / 2, 'rare\nswitchers', transform=a.get_yaxis_transform(), fontsize=6.5, va='center')
a.text(1.005, len(rare) + len(reg) / 2, 'regular\nswitchers\n(sorted by\nsensitivity)', transform=a.get_yaxis_transform(), fontsize=6.5, va='center')
a.set_title('Width choice on every trial of the session (green = small, magenta = large)'); panel_label(a, 'a')
a = fig.add_subplot(gs[1])
blks = [7, 8]
rows = []
for s in ordr:
    q = T[(T['sub'] == s) & T.block.isin(blks)]
    reg_row = np.ones((100 * 2 + 4, 3)); wid_row = np.ones((100 * 2 + 4, 3))
    for j, b in enumerate(blks):
        qq = q[q.block == b]; x0 = j * 104
        reg_row[x0:x0 + 100] = np.where(qq.hi.values[:, None] == 1, cHi, cLo)
        wid_row[x0:x0 + 100] = np.where(qq.large.values[:, None] == 1, cL, cS)
    rows += [reg_row, reg_row, reg_row * 0 + 1, wid_row, wid_row, wid_row, wid_row * 0 + 1, wid_row * 0 + 1]
img2 = np.array(rows)
a.imshow(img2, aspect='auto', interpolation='nearest')
a.set_yticks([i * 8 + 4 for i in range(30)]); a.set_yticklabels([f'P{s}' for s in ordr], fontsize=5.5)
a.set_xticks([0, 50, 99, 104, 154, 203]); a.set_xticklabels([0, 50, 99, 0, 50, 99]); a.grid(False)
a.set_xlabel(f'trial in block (blocks {blks[0]} and {blks[1]}; each participant saw different sequences)')
a.axhline(len(rare) * 8 - 1.5, color=C['ink'], lw=0.8)
a.set_title('Zoom: generative regime (thin strip: blue = low, orange = high) above each participant\'s width'); panel_label(a, 'b')
h = [Patch(color=C['small'], label='small paddle'), Patch(color=C['large'], label='large paddle'),
     Patch(color=C['lo'], label='low variance (SD 10)'), Patch(color=C['hi'], label='high variance (SD 30)')]
fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.025), fontsize=7)
save(fig, f'{F}/width_raster')

# ---------- Fig 3: event-locked ----------
cl = pd.read_csv(f'{TB}/eventlocked_clean.csv', index_col=[0, 1]); cl.columns = cl.columns.astype(int)
K = cl.columns.values
LAT = pd.read_csv(f'{TB}/eventlocked_latency.csv', index_col=0)
fig, ax = plt.subplots(1, 4, figsize=(FULL_W, 2.4), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.1, 0.9]))
for j, (dr, ttl, col) in enumerate([('up', 'Low-to-high variance switch', C['hi']), ('down', 'High-to-low variance switch', C['lo'])]):
    a = ax[j]
    a.axvspan(-10, 0.5, color='#f4f4f1', zorder=0, lw=0)
    for s in reg:
        a.plot(K, cl.loc[(dr, s)].values, color=col, lw=0.35, alpha=0.35)
    for g, ss in [('rare', rare), ('regular', reg)]:
        m = cl.loc[dr].loc[ss].mean(); e = sem(cl.loc[dr].loc[ss].values)
        a.fill_between(K, m - e, m + e, color=GC[g], alpha=0.2, lw=0)
        a.plot(K, m, color=GC[g], lw=1.4, label=f'{g} (n={len(ss)})')
    a.axvline(0.5, color=C['ink2'], lw=0.6, ls=':')
    a.set(ylim=(0, 1), xlim=(-10, 25), xlabel='beams since switch', ylabel='P(large)' if j == 0 else None)
    a.set_title(ttl); panel_label(a, 'ab'[j])
    nn = R['n_switch_events'][dr]
    a.text(0.98, 0.02, f'{nn} events', transform=a.transAxes, ha='right', va='bottom', fontsize=6.5, color=C['ink2'])
ax[0].legend(loc='upper left', fontsize=6.5)
a = ax[2]
tsc = pd.read_csv(f'{TB}/p_large_by_time_since_switch.csv', index_col=[0, 1]); tsc.columns = tsc.columns.astype(int)
for h, col, lab in [(1, C['hi'], 'in high regime'), (0, C['lo'], 'in low regime')]:
    e = tsc.loc[h].loc[reg, 0:39]
    m = e.mean(); s_ = sem(e.values)
    a.fill_between(m.index, m - s_, m + s_, color=col, alpha=0.2, lw=0); a.plot(m.index, m, color=col, lw=1.3, label=lab)
a.set(ylim=(0, 1), xlim=(0, 39), xlabel='beams since regime started')
a.set_title('Asymptote (regular)'); a.legend(loc='center right', fontsize=6.5); panel_label(a, 'c')
a = ax[3]
q = LAT.dropna(subset=['up_half', 'down_half'])
a.plot([0, 9], [0, 9], color=C['light'], lw=0.8, zorder=0)
a.scatter(q.down_half, q.up_half, s=14, color=C['human'], zorder=3)
a.set(xlim=(0, 8.5), ylim=(0, 8.5), xlabel='decrease (beams)', ylabel='increase (beams)')
a.set_title('Half-time'); panel_label(a, 'd')
save(fig, f'{F}/width_eventlocked')

# ---------- Fig 4: drivers ----------
fig, ax = plt.subplots(2, 2, figsize=(FULL_W, 4.6))
a = ax[0, 0]
pl = pd.read_csv(f'{TB}/p_next_large_by_abspe.csv')
mids = {'[0, 10)': 5, '[10, 20)': 15, '[20, 30)': 25, '[30, 45)': 37.5, '[45, 60)': 52.5, '[60, 90)': 75, '[90, 181)': 120}
pl['x'] = pl.pebin.map(mids)
for w, col, lab in [(0, C['small'], 'current paddle small'), (1, C['large'], 'current paddle large')]:
    q = pl[(pl.large == w) & pl['sub'].isin(reg) & (pl['size'] >= 5)]
    for s in reg:
        qq = q[q['sub'] == s]; a.plot(qq.x, qq['mean'], color=col, lw=0.3, alpha=0.4)
    g = q.groupby('x')['mean'].agg(['mean', sem])
    a.errorbar(g.index, g['mean'], yerr=g['sem'], color=col, marker='o', ms=3, lw=1.4, label=lab)
for v in [30, 60]: a.axvline(v, color=C['ink2'], lw=0.6, ls=':')
a.set(xlabel='|prediction error| on trial t (deg)', ylabel='P(large on t+1)', ylim=(0, 1), xlim=(0, 130))
a.set_title('Next width vs current error (regular, n=18)'); a.legend(loc='center right', fontsize=6.5); panel_label(a, 'a')
a = ax[0, 1]
oc = pd.read_csv(f'{TB}/p_switch_by_outcome.csv')
cats = ['S hit', 'S miss near (30-60)', 'S miss far (>60)', 'L hit inner (<=30)', 'L hit outer (30-60)', 'L miss (>60)']
labs = ['S hit\n≤30°', 'S miss\n30–60°', 'S miss\n>60°', 'L hit\n≤30°', 'L hit\n30–60°', 'L miss\n>60°']
rng = np.random.default_rng(1)
for i, c in enumerate(cats):
    q = oc[(oc.ocat == c) & oc['sub'].isin(reg) & (oc.n >= 5)]
    col = C['small'] if c.startswith('S') else C['large']
    a.bar(i, q.psw.mean(), color=col, alpha=0.55, width=0.7)
    a.errorbar(i, q.psw.mean(), yerr=sem(q.psw), color=C['ink'], lw=1, capsize=0)
    a.scatter(i + rng.uniform(-0.2, 0.2, len(q)), q.psw, s=4, color=C['ink'], zorder=3, alpha=0.7)
a.set_xticks(range(6)); a.set_xticklabels(labs, fontsize=6.5); a.set_ylabel('P(switch width on t+1)'); a.set_ylim(0, 1)
a.set_title('Win-stay / lose-shift by outcome on t (regular)'); panel_label(a, 'b')
a = ax[1, 0]
co = pd.read_csv(f'{TB}/logit_coefs_regular.csv')
lags = np.arange(8)
for mdl, col, lab, off in [('pe', C['human'], 'with current & previous width', -0.12), ('pe_nowidth', C['grey'], 'without width terms', 0.12)]:
    q = co[co.model == mdl].pivot(index='sub', columns='term', values='b')[[f'abspe_lag{l}' for l in lags]]
    for s in q.index: a.scatter(lags + 1 + off, q.loc[s].values, s=3, color=col, alpha=0.4, zorder=2)
    a.errorbar(lags + 1 + off, q.mean(), yerr=sem(q.values), color=col, marker='o', ms=3.5, lw=1.3, label=lab, zorder=3)
a.axhline(0, color=C['ink2'], lw=0.6)
a.set(xlabel='lag (1 = error on the trial just before the choice)', ylabel='logit weight per 30° of |pe|', xticks=lags + 1)
a.set_title('|pe| history kernel for next width (logistic, n=18)'); a.legend(fontsize=6.5); panel_label(a, 'c')
a = ax[1, 1]
acc = pd.read_csv(f'{TB}/accumulation_two_trials.csv', dtype={'pat': str})
pats = ['00', '10', '01', '11']; pl_ = ['neither', 'only t−1', 'only t', 'both']
q = acc[acc['sub'].isin(reg)].pivot(index='sub', columns='pat', values='mean')[pats]
for s in q.index: a.plot(range(4), q.loc[s].values, color=C['small'], lw=0.35, alpha=0.5)
a.errorbar(range(4), q.mean(), yerr=sem(q.values), color=C['ink'], marker='o', ms=4, lw=1.4)
a.set_xticks(range(4)); a.set_xticklabels(pl_); a.set_ylim(0, 1)
a.set(xlabel='which of the last two small-paddle trials had |pe| > 30°', ylabel='P(large on t+1)')
a.set_title('One-shot vs accumulation (small on t−1, t)'); panel_label(a, 'd')
save(fig, f'{F}/width_drivers')

# ---------- Fig 5: trial position, session, cost ----------
fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.5), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
a = ax[0]
for h, col, lab in [(1, C['hi'], 'high regime'), (0, C['lo'], 'low regime')]:
    q = T[T['sub'].isin(reg) & (T.hi == h)].groupby(['sub', 'trial']).large.mean().unstack()
    m = q.mean(); a.plot(m.index, m.rolling(1).mean(), color=col, lw=0.9, label=lab)
q = T[T['sub'].isin(reg)].groupby(['sub', 'trial']).large.mean().unstack(); m = q.mean(); e = sem(q.values)
a.fill_between(m.index, m - e, m + e, color=C['human'], alpha=0.15, lw=0); a.plot(m.index, m, color=C['human'], lw=1.2, label='all trials ± s.e.m.')
a.set(xlabel='trial in block', ylabel='P(large)', ylim=(0, 1), xlim=(0, 99))
a.set_title('By trial position (regular, n=18)'); a.legend(fontsize=6.5, loc='lower right', ncol=1); panel_label(a, 'a')
a = ax[1]
pbk = pd.read_csv(f'{TB}/per_block_width.csv')
for g, ss in [('rare', rare), ('regular', reg)]:
    q = pbk[pbk['sub'].isin(ss)].pivot(index='sub', columns='block', values='d')
    m = q.mean(); e = sem(q.values)
    a.fill_between(m.index, m - e, m + e, color=GC[g], alpha=0.2, lw=0); a.plot(m.index, m, color=GC[g], lw=1.2, marker='o', ms=2.5, label=g)
a.axhline(0, color=C['ink2'], lw=0.6)
a.set(xlabel='block', ylabel='P(L|high) − P(L|low)', ylim=(-0.15, 0.5)); a.set_title('Sensitivity across session')
a.legend(fontsize=6.5, loc='upper right'); panel_label(a, 'b')
a = ax[2]
cost = pd.read_csv(f'{TB}/points_by_regime_width.csv')
cost = cost[cost.n >= 20]
for j, (h, lab) in enumerate([(0, 'low'), (1, 'high')]):
    q = cost[cost.hi == h].pivot(index='sub', columns='large', values='pts').dropna()
    xs = np.array([0, 1]) + j * 2.6
    for s in q.index: a.plot(xs, q.loc[s].values, color=C['lo'] if h == 0 else C['hi'], lw=0.4, alpha=0.6)
    a.scatter(np.repeat(xs[None], len(q), 0).ravel(), q.values.ravel(), c=[C['small'], C['large']] * len(q), s=5, zorder=3)
    a.errorbar(xs, q.mean(), yerr=sem(q.values), color=C['ink'], lw=1.4, marker='_', ms=10, zorder=4)
a.axhline(0, color=C['ink2'], lw=0.6)
a.set_xticks([0, 1, 2.6, 3.6]); a.set_xticklabels(['S', 'L', 'S', 'L'])
a.text(0.5, -0.17, 'low variance', transform=a.get_xaxis_transform(), ha='center', fontsize=7, color=C['lo'])
a.text(3.1, -0.17, 'high variance', transform=a.get_xaxis_transform(), ha='center', fontsize=7, color=C['hi'])
a.set_ylabel('points per trial'); a.set_title('Payoff by regime × width'); panel_label(a, 'c')
save(fig, f'{F}/width_position_session_cost')
print('done')
