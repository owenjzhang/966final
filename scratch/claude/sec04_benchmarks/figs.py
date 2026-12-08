"""Section 04 figures. Run after run.py."""
import sys, json
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec04_benchmarks')
from core import *

T, Bk = load()
obs, hm, hsd = seq_arrays(T); hi = hsd == 30
hloc, hlg, hseq = human_arrays(T)
Z = np.load(f'{SEC}/cache.npz')
R = json.load(open(f'{SEC}/results.json'))
TAB = f'{SEC}/tables'; FIG = f'{SEC}/figs'
lad = pd.read_csv(f'{TAB}/yardstick_ladder.csv')
per = pd.read_csv(f'{TAB}/human_vs_yardsticks_by_sub.csv')
hs = (points(hloc, hlg, obs[hseq]).sum(-1) + 110)

# ------------------------------------------------------------- 1. ladder
show = [('Oracle (hmean, best width per regime)', 'Oracle: paddle on true mean, best width per regime', 'k'),
        ('Kalman, regime told (gains .75/.39), oracle width', 'Kalman told regime + oracle width', 'k'),
        ('IO locations, oracle width', 'Ideal-observer location + oracle width', 'k'),
        ('Ideal observer (nominal hazard 1/16)', 'Ideal Bayesian observer (main yardstick)', 'io'),
        ('Ideal observer knowing 5-40 run lengths', 'Ideal observer that knows 5–40 run lengths', 'io'),
        ([a for a in lad.agent if a.startswith('Delta rule') and a.endswith(', small')][0], 'Delta rule α=0.6, always small', 'h'),
        ([a for a in lad.agent if a.startswith('Delta rule') and a.endswith(', large')][0], 'Delta rule α=0.6, always large', 'h'),
        ('Last beam (alpha = 1), large', 'Paddle on last beam, always large', 'h'),
        ('Last beam (alpha = 1), small', 'Paddle on last beam, always small', 'h'),
        ('Never move, large', 'Never move (paddle fixed at 0 deg), always large', 'h')]
XL = -800
fig, ax = plt.subplots(figsize=(FULL_W, 3.3))
ys = np.arange(len(show) + 1)[::-1]
for y, (key, lab, kind) in zip(ys[:-1], show):
    r = lad[lad.agent == key].iloc[0]
    col = C['ideal'] if kind == 'io' else (C['grey'] if kind == 'h' else C['ink2'])
    ax.plot([r.score_mean - r.score_sd_over_seq, r.score_mean + r.score_sd_over_seq], [y, y], color=col, lw=1, alpha=.6)
    ax.plot(r.score_mean, y, 'o', color=col, ms=5)
    ax.text(XL, y, lab, ha='right', va='center', fontsize=7.5)
    ax.text(r.score_mean, y + .28, f'{r.score_mean:.0f}', ha='center', va='bottom', fontsize=6.5, color=col)
yh = ys[-1]
rng = np.random.default_rng(1)
ax.scatter(per.human_score, yh + rng.uniform(-.18, .18, 30), s=9, color=C['human'], alpha=.75, lw=0, zorder=3)
ax.plot(per.human_score.mean(), yh, '|', color=C['bad'], ms=14, mew=1.6, zorder=4)
ax.text(XL, yh, 'Humans (30 participants, mean of 15 blocks)', ha='right', va='center', fontsize=7.5, fontweight='bold')
ax.text(per.human_score.mean(), yh + .3, f'{per.human_score.mean():.0f}', ha='center', va='bottom', fontsize=6.5, color=C['bad'])
ax.axvline(110, color=C['light'], lw=.8, zorder=0); ax.text(112, ys[0] + .45, 'start (110)', fontsize=6.5, color=C['grey'], va='bottom')
ax.set_yticks([]); ax.set_xlim(XL, 1000); ax.set_ylim(-.7, ys[0] + .9)
ax.set_xlabel('score per block (points, incl. 110 starting points)')
ax.set_title('Yardsticks on the same 100 sequences vs. human scores')
ax.spines['left'].set_visible(False)
save(fig, f'{FIG}/fig04_1_ladder')

# ------------------------------------------------------------- 2. alpha sweep
al = pd.read_csv(f'{TAB}/delta_rule_alpha_sweep.csv')
fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
ax = axs[0]
for wname, col, lab in [('small', C['small'], 'always small'), ('large', C['large'], 'always large'), ('oracle width', C['alt'], 'oracle width (large iff SD 30)')]:
    a = al[al.width == wname]; ax.plot(a.alpha, a.score_per_block, color=col, label=lab, lw=1.3)
ax.axhline(R['io_score_mean_100seq'], color=C['ideal'], lw=1.2, ls='--'); ax.text(0.03, R['io_score_mean_100seq'] + 12, 'ideal observer', color=C['ideal'], fontsize=7)
m, s = R['human_score_mean'], R['human_score_sem']
ax.axhspan(m - s, m + s, color=C['human'], alpha=.10, lw=0); ax.axhline(m, color=C['human'], lw=1, ls='--')
ax.text(0.97, m - 40, 'humans (mean ± s.e.m.)', ha='right', fontsize=7)
ax.set_ylim(100, 680); ax.set_xlim(0, 1.02)
ax.set_xlabel('delta-rule learning rate α'); ax.set_ylabel('score per block (points)')
ax.set_title('Fixed-α delta rule: score vs. α'); ax.legend(loc='lower right', bbox_to_anchor=(1, 0.12)); panel_label(ax, 'a')
ax = axs[1]
a = al[al.width == 'oracle width']
for reg, col, k, hk, iok in [('low (SD 10)', C['lo'], 'pts_per_trial_low', 'human_pts_low', 'io_pts_low'),
                             ('high (SD 30)', C['hi'], 'pts_per_trial_high', 'human_pts_high', 'io_pts_high')]:
    ax.plot(a.alpha, a[k], color=col, lw=1.3, label=f'delta rule, {reg}')
    ax.axhline(R[hk][0], color=col, lw=.9, ls=':'); ax.axhline(R[iok], color=col, lw=.9, ls='--')
    i = a[k].idxmax(); ax.plot(a.alpha[i], a[k][i], 'o', color=col, ms=4)
ax.text(0.02, R['human_pts_low'][0] + .15, 'humans', ha='left', fontsize=6.5, color=C['lo'])
ax.text(0.02, R['io_pts_low'] + .15, 'ideal obs.', ha='left', fontsize=6.5, color=C['lo'])
ax.text(1.0, R['human_pts_high'][0] - .45, 'humans', ha='right', fontsize=6.5, color=C['hi'])
ax.text(1.0, R['io_pts_high'] + .15, 'ideal obs.', ha='right', fontsize=6.5, color=C['hi'])
for reg, col, k in [('low', C['lo'], 'human_lr_med_low'), ('high', C['hi'], 'human_lr_med_high')]:
    ax.plot(R[k][0], -1.35, '^', color=col, ms=5, clip_on=False)
ax.text(R['human_lr_med_low'][0] + .04, -1.45, 'human median update/PE', fontsize=6.5, va='center')
ax.set_ylim(-1.6, 7.8); ax.set_xlim(0, 1.02)
ax.set_xlabel('delta-rule learning rate α'); ax.set_ylabel('points per trial (oracle width)')
ax.set_title('Per regime: low wants α≈0.75, high α≈0.35'); ax.legend(loc='center right', bbox_to_anchor=(1, .58)); panel_label(ax, 'b')
save(fig, f'{FIG}/fig04_2_alpha_sweep')

# ------------------------------------------------------------- 3. humans vs IO
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4), gridspec_kw=dict(width_ratios=[1.1, 1, 1.1]))
ax = axs[0]
ax.scatter(per.io_score_same_seq, per.human_score, s=12, color=C['human'], lw=0)
lo_, hi_ = 250, 650; ax.plot([lo_, hi_], [lo_, hi_], color=C['ideal'], lw=1, ls='--')
ax.text(600, 625, 'y = x', color=C['ideal'], fontsize=7, rotation=38)
ax.set_xlim(500, 650); ax.set_ylim(250, 650)
ax.set_xlabel('ideal observer, same 15 sequences'); ax.set_ylabel('human score per block')
ax.set_title('Every participant below the IO'); panel_label(ax, 'a')
ax = axs[1]
v = per.frac_of_io_earned
ax.scatter(np.zeros(30) + rng.uniform(-.12, .12, 30), v, s=10, color=C['human'], lw=0)
v2 = per.frac_of_oracle_earned
ax.scatter(np.ones(30) + rng.uniform(-.12, .12, 30), v2, s=10, color=C['human'], lw=0)
for x, vv in [(0, v), (1, v2)]:
    ax.plot([x - .25, x + .25], [vv.mean()] * 2, color=C['bad'], lw=1.5)
    ax.text(x + .28, vv.mean(), f'{vv.mean():.2f}', va='center', fontsize=7, color=C['bad'])
ax.set_xticks([0, 1]); ax.set_xticklabels(['of ideal\nobserver', 'of oracle']); ax.set_xlim(-.5, 1.6); ax.set_ylim(0, 1.05)
ax.set_ylabel('fraction of points earned (excl. 110)'); ax.set_title('Share of achievable points'); panel_label(ax, 'b')
ax = axs[2]
d = (hs - Z['ios'][hseq]).ravel()
ax.hist(d, bins=np.arange(-400, 201, 20), color=C['human'], alpha=.7)
ax.axvline(0, color=C['ideal'], lw=1.2, ls='--')
ax.text(5, ax.get_ylim()[1] * .9, f'{R["blocks_beat_io"]} of 450 blocks\nbeat the IO', fontsize=7, color=C['ink2'])
ax.set_xlabel('human − IO score, same block (points)'); ax.set_ylabel('blocks')
ax.set_title('Block level: beating the IO is luck'); panel_label(ax, 'c')
save(fig, f'{FIG}/fig04_3_human_vs_io')

# ------------------------------------------------------------- 4. decomposition
dr = pd.read_csv(f'{TAB}/decomposition_realized_by_sub.csv')
own = pd.read_csv(f'{TAB}/own_error_width_choice_by_sub_regime.csv')
fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]
o = np.argsort(dr.total.to_numpy())
x = np.arange(30)
ax.bar(x, dr.seq_width.to_numpy()[o], color=SEQ(0.85), width=.75, label='width: human widths -> best width at human locations')
ax.bar(x, dr.seq_location.to_numpy()[o], bottom=dr.seq_width.to_numpy()[o], color=SEQ(0.35), width=.75,
       label='location: human locations -> ideal observer')
ax.plot(x, dr.shapley_location.to_numpy()[o], '_', color=C['ink'], ms=6, mew=1.2, label='location share, Shapley')
ax.set_xticks([]); ax.set_xlabel('participants, sorted by total shortfall'); ax.set_ylabel('points per block lost vs. IO')
ax.set_title('Shortfall vs. ideal observer: location vs. width'); ax.legend(loc='upper left'); panel_label(ax, 'a')
ax.set_xlim(-.8, 29.8)
ax = axs[1]
for reg, col, mk in [('low', C['lo'], 'o'), ('high', C['hi'], 's')]:
    q = own[own.regime == reg]
    ax.scatter(q.ev_large_own - q.ev_small_own, q.frac_large, s=12, color=col, marker=mk, lw=0, label=f'{reg}-variance trials', alpha=.85)
ax.axvline(0, color=C['grey'], lw=.8)
ax.text(.1, 1.02, 'large better >', fontsize=6.5, color=C['ink2'], va='bottom'); ax.text(-.1, 1.02, '< small better', fontsize=6.5, color=C['ink2'], ha='right', va='bottom')
ax.set_xlabel('own EV(large) − EV(small), pts/trial'); ax.set_ylabel('fraction of trials with large paddle')
ax.set_ylim(-.03, 1.1); ax.set_title('Width use vs. what own errors favour'); ax.legend(loc='center', bbox_to_anchor=(0.78, .33)); panel_label(ax, 'b')
save(fig, f'{FIG}/fig04_4_decomposition')

# ------------------------------------------------------------- 5. example block
# participant closest to the median fraction-of-IO; block with score closest to their mean and >=2 regime runs
med = per.frac_of_io_earned.median(); s = int((per.frac_of_io_earned - med).abs().idxmin())
cand = []
for b in range(15):
    q = hseq[s, b]; nsw = (np.diff(hsd[q]) != 0).sum()
    cand.append((abs(hs[s, b] - hs[s].mean()) - 30 * min(nsw, 3), b))
b = min(cand)[1]; q = hseq[s, b]
base = np.rad2deg(np.unwrap(np.deg2rad(hm[q])))
un = lambda v: base + cdiff(v, hm[q])
t = np.arange(100)
fig, axs = plt.subplots(3, 1, figsize=(FULL_W, 4.3), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, .45]))
iol, iolg = Z['io_loc'][q], Z['io_large'][q].astype(bool)
pio = points(iol, iolg, obs[q]); ph = points(hloc[s, b], hlg[s, b], obs[q])
for ax, L, W, lab, pts in [(axs[0], iol, iolg, 'Ideal observer', pio), (axs[1], hloc[s, b], hlg[s, b], f'P{s}', ph)]:
    for g in np.flatnonzero(hi[q]):
        ax.axvspan(g - .5, g + .5, color=C['hi'], alpha=.07, lw=0)
    y = un(L); hw = np.where(W, 60, 30)
    ax.bar(t, 2 * hw, bottom=y - hw, width=1.0, color=C['paddle'], alpha=.28, lw=0)
    ax.plot(t, base, color=C['hmean'], lw=1.1)
    yo = un(obs[q]); miss = pts < 0
    ax.plot(t[~miss], yo[~miss], 'o', color=C['obs'], ms=2.3, lw=0)
    ax.plot(t[miss], yo[miss], 'x', color=C['bad'], ms=3, mew=.8, lw=0)
    ax.set_ylabel('angle (deg, unwrapped)')
    ax.set_title(f'{lab}: score {pts.sum() + 110:.0f}, {np.mean(W):.0%} large paddle')
panel_label(axs[0], 'a'); panel_label(axs[1], 'b')
ax = axs[2]
ax.fill_between(t, 0, hi[q].astype(float), step='mid', color=C['hi'], alpha=.15, lw=0, label='true high-variance')
ax.plot(t, Z['io_p_high'][q], color=C['ideal'], lw=1.2, label='IO predictive P(high)')
ax.step(t, hlg[s, b].astype(float) * .9 + .05, where='mid', color=C['human'], lw=.7, alpha=.7, label='human large paddle')
ax.set_ylim(-.05, 1.05); ax.set_yticks([0, .5, 1]); ax.set_xlabel('trial'); ax.set_ylabel('P(high)')
ax.legend(loc='upper left', ncol=3, bbox_to_anchor=(0, 1.45)); panel_label(ax, 'c', dx=-0.07, dy=0.95)
axs[0].plot([], [], color=C['hmean'], label='generative mean'); axs[0].plot([], [], 'o', color=C['obs'], ms=2.3, label='beam (hit)')
axs[0].plot([], [], 'x', color=C['bad'], ms=3, label='beam (miss)'); axs[0].bar([0], [0], color=C['paddle'], alpha=.28, label='paddle')
axs[0].legend(loc='upper left', ncol=4)
save(fig, f'{FIG}/fig04_5_example_block')
json.dump(dict(example_sub=s, example_block=b, example_seq=int(q), human=float(ph.sum() + 110), io=float(pio.sum() + 110)),
          open(f'{SEC}/example_block.json', 'w'))

# ------------------------------------------------------------- 6. IO validation
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.3))
ax = axs[0]
for k, col, mk in [('nominal', C['ideal'], 'o'), ('constrained', C['alt'], 's')]:
    c = pd.read_csv(f'{TAB}/io_calibration_predictive_{k}.csv'); c = c[c.n >= 30]
    ax.plot(c.p, c.y, marker=mk, color=col, ms=3.5, lw=1, label={'nominal': 'hazard 1/16', 'constrained': 'knows 5–40'}[k])
ax.plot([0, 1], [0, 1], color=C['grey'], lw=.8, ls='--')
ax.set_xlabel('IO predictive P(high)'); ax.set_ylabel('observed fraction high'); ax.set_title('P(high) is calibrated')
ax.legend(loc='upper left'); ax.set_aspect('equal'); panel_label(ax, 'a')
ax = axs[1]
ax.hist(Z['io_pit'][:, 1:].ravel(), bins=20, color=C['ideal'], alpha=.75, density=True)
ax.axhline(1, color=C['grey'], lw=.8, ls='--')
ax.set_xlabel('probability integral transform (PIT)\nof beam under IO predictive'); ax.set_ylabel('density'); ax.set_title('Predictive is calibrated (flat PIT)'); panel_label(ax, 'b')
ax.set_ylim(0, 1.4)
ax = axs[2]
sd = Z['io_pred_sd'][:, 1:].ravel(); lg = Z['io_large'][:, 1:].ravel().astype(float)
bins = np.arange(18, 50, 1.0); idx = np.digitize(sd, bins)
mx = [sd[idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 20]
my = [lg[idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 20]
ax.plot(mx, my, 'o-', color=C['ideal'], ms=3, lw=1)
ax.axvline(R['breakeven_pred_sd'], color=C['ink2'], lw=.9, ls='--')
ax.text(R['breakeven_pred_sd'] - .6, .55, f'Gaussian\nbreak-even\n{R["breakeven_pred_sd"]:.1f}°', fontsize=6.5, ha='right')
ax.set_xlabel('IO predictive SD of next beam (deg)'); ax.set_ylabel('P(IO picks large)'); ax.set_title('IO width vs. predictive SD'); panel_label(ax, 'c')
save(fig, f'{FIG}/fig04_6_io_validation')
print('example', s, b, q)
