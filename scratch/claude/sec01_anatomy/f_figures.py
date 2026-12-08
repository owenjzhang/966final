"""Section 1 figures. Run after a2_integrity.py and a3_sequences.py."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from scipy import stats
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
OUT = os.path.dirname(os.path.abspath(__file__))
FIG = f'{OUT}/figs'; os.makedirs(FIG, exist_ok=True)
R = pd.read_pickle(f'{OUT}/tables/_R.pkl')
S = pd.read_csv(f'{OUT}/tables/seq_ids.csv')
BL = pd.read_csv(f'{OUT}/tables/block_scores.csv')
TOT = pd.read_csv(f'{OUT}/tables/totals_by_participant.csv')
M = np.load(f'{OUT}/tables/assignment_matrix.npy')

# ---------------------------------------------------------------- 1. one block, annotated
g = R.groupby(['sub', 'block'])
cand = g.agg(sw=('hsd', lambda x: (np.diff(x.values) != 0).sum()), score=('points', 'sum'),
             lg=('large', 'mean')).reset_index()
cand['score'] += 110
med = BL.score.median()
cand = cand[(cand.sw >= 3) & (cand.sw <= 5) & (cand.lg.between(0.3, 0.7))]
pick = cand.iloc[(cand.score - med).abs().argsort()].iloc[0]
s0, b0 = int(pick['sub']), int(pick['block'])
print('example block: sub', s0, 'block', b0, 'score', pick.score, 'switches', pick.sw)
d = R[(R['sub'] == s0) & (R.block == b0)].sort_values('trial')
t = d.trial.values
hm = np.rad2deg(np.unwrap(np.deg2rad(d.hmean.values)))
ob = hm + cdiff(d.obs.values, d.hmean.values)
bl = hm + cdiff(d.bl.values, d.hmean.values)
w = d.betwid.round().values

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(FULL_W, 3.9), sharex=True, gridspec_kw=dict(height_ratios=[4, 1]))
hi = d.hsd.values == 30
edges = np.flatnonzero(np.diff(np.r_[0, hi.astype(int), 0]))
for a0, a1 in zip(edges[::2], edges[1::2]):
    ax.axvspan(a0 - 0.5, a1 - 0.5, color=C['hi'], alpha=0.10, lw=0)
for i in range(len(t)):
    ax.add_patch(plt.Rectangle((t[i] - 0.42, bl[i] - w[i] / 2), 0.84, w[i], color=C['paddle'], alpha=0.30 if w[i] == 120 else 0.55, lw=0))
ax.plot(t, hm, color=C['hmean'], lw=1.4)
ax.scatter(t, ob, s=9, color=C['obs'], zorder=3, lw=0)
ax.set_ylabel('angle (deg; unwrapped for display)')
ax.set_title(f'One block as stored: participant {s0}, block {b0} (file block-{b0+1}), score {int(pick.score)}')
yl = ax.get_ylim(); ax.set_ylim(yl[0] - 10, yl[1] + 25)
leg = [Line2D([], [], marker='o', ls='', color=C['obs'], ms=4, label='obs[t]: beam angle (float, 0–360)'),
       Line2D([], [], color=C['hmean'], label='hmean[t]: generative mean (integer deg)'),
       Patch(color=C['paddle'], alpha=0.55, label='betloc[t] ± betwid[t]/2: paddle, small (60)'),
       Patch(color=C['paddle'], alpha=0.30, label='paddle, large (120)'),
       Patch(color=C['hi'], alpha=0.15, label='hsd[t] = 30 (unshaded: hsd = 10)')]
ax.legend(handles=leg, loc='upper left', ncol=2, fontsize=6.8, handlelength=1.4, columnspacing=1.0, borderaxespad=0.2)
panel_label(ax, 'a')
cols = np.where(d.points == 10, C['small'], np.where(d.points == 5, C['large'], C['grey']))
ax2.bar(t, d.points.values, color=cols, width=0.8)
ax2.axhline(0, color=C['ink2'], lw=0.5)
ax2.set_yticks([-10, 0, 5, 10]); ax2.set_ylabel('points')
ax2.set_xlabel('trialIdx (0-based trial within block)')
ax2.set_title('Points per trial (+10 small hit, +5 large hit, −10 miss); block score = 110 + sum', fontsize=7.5)
ax2.set_xlim(-1, 100)
panel_label(ax2, 'b')
save(fig, f'{FIG}/fig01_block_anatomy')

# ---------------------------------------------------------------- 2. sequence-reuse design
cnt = np.bincount(M.ravel(), minlength=100)
fig = plt.figure(figsize=(FULL_W, 3.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
ax = fig.add_subplot(gs[:, 0])
yy, xx = np.indices(M.shape)
from matplotlib.colors import ListedColormap
cm = ListedColormap(SEQ(np.linspace(0.25, 1, 15)))
sc = ax.scatter(M.ravel(), yy.ravel(), c=xx.ravel(), cmap=cm, vmin=-0.5, vmax=14.5, s=7, lw=0, rasterized=True)
ax.invert_yaxis(); ax.set_xlim(-2, 101); ax.set_ylim(29.8, -0.8)
ax.set_xlabel('sequence ID (order of first appearance)'); ax.set_ylabel('participant (subjects.csv order)')
ax.set_title('Which of the 100 sequences each participant saw')
cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01, aspect=25); cb.set_label('block (0–14)'); cb.set_ticks([0, 7, 14])
cb.outline.set_visible(False)
panel_label(ax, 'a')
ax = fig.add_subplot(gs[0, 1])
k = np.arange(0, 13)
obsh = np.bincount(cnt, minlength=13)[:13]
nullh = np.load(f'{OUT}/tables/null_cnt_hist.npy')[:13]
ax.bar(k, obsh, color=C['human'], width=0.7, label='observed')
ax.plot(k, nullh, 'o-', color=C['ideal'], ms=3, lw=1, label='random 15-of-100 draws')
ax.set_xlabel('participants who saw the sequence'); ax.set_ylabel('sequences')
ax.set_title('Viewers per sequence (100 sequences)'); ax.legend(loc='upper left', fontsize=6.5); ax.set_xticks(range(0, 13, 2)); ax.set_ylim(0, 31)
panel_label(ax, 'b')
ax = fig.add_subplot(gs[1, 1])
o = np.load(f'{OUT}/tables/pair_overlap.npy')
k = np.arange(0, 9)
ax.bar(k, np.bincount(o, minlength=9)[:9], color=C['human'], width=0.7, label='observed')
ax.plot(k, len(o) * stats.hypergeom.pmf(k, 100, 15, 15), 'o-', color=C['ideal'], ms=3, lw=1, label='hypergeometric')
ax.set_xlabel('sequences shared by a pair'); ax.set_ylabel('participant pairs')
ax.set_title('Pairwise overlap (435 pairs)'); ax.legend(loc='upper left', fontsize=6.5); ax.set_xticks(k)
panel_label(ax, 'c')
save(fig, f'{FIG}/fig02_sequence_reuse')

# ---------------------------------------------------------------- 3. reward bookkeeping
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1, 1.15]))
ax = axs[0]
ax.hist(BL.score, bins=np.arange(-100, 760, 20), color=C['grey'], label='450 blocks')
pm = BL.groupby('sub').score.mean()
ax.plot(pm, np.full(30, -2.5), '|', color=C['human'], ms=7, mew=0.8, label='30 participant means', clip_on=False)
ax.axvline(110, color=C['ink2'], lw=0.6, ls='--'); ax.text(118, ax.get_ylim()[1] * 0.92, 'start = 110', fontsize=6.5, color=C['ink2'])
ax.set_xlabel('block score (points)'); ax.set_ylabel('blocks'); ax.set_title('Block scores')
ax.set_xlim(-100, 760); ax.legend(loc='upper left', bbox_to_anchor=(0, 0.85), fontsize=6.5)
panel_label(ax, 'a')
ax = axs[1]
tt = TOT.sort_values('totalPounds').reset_index(drop=True)
ax.scatter(np.arange(30), tt.totalPounds, color=C['human'], s=10, lw=0)
ax.axhline(4.20, color=C['ink2'], lw=0.6, ls='--'); ax.text(0, 4.27, 'paper: "up to £4.20"', fontsize=6.5, color=C['ink2'])
ax.set_ylim(0, 4.6); ax.set_xlabel('participant (sorted)'); ax.set_ylabel('bonus (£) = 0.0005 × total score')
ax.set_title('Total bonus per participant')
panel_label(ax, 'b')
ax = axs[2]
oc = R.groupby('sub').points.value_counts(normalize=True).unstack().fillna(0)[[10, 5, -10]]
oc = oc.sort_values(10)
left = np.zeros(30)
for col, lab, c in [(10, 'small hit +10', C['small']), (5, 'large hit +5', C['large']), (-10, 'miss −10', C['grey'])]:
    ax.barh(np.arange(30), oc[col] * 100, left=left, color=c, height=0.8, label=lab); left += oc[col].values * 100
ax.set_xlim(0, 100); ax.set_yticks([]); ax.set_xlabel('% of 1,500 trials'); ax.set_ylabel('participant (sorted)')
ax.set_title('Outcome split per participant'); ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=6.3,
                                                         handlelength=1, columnspacing=0.6)
ax.grid(False)
panel_label(ax, 'c')
save(fig, f'{FIG}/fig03_rewards')

# ---------------------------------------------------------------- 4. integrity / timing checks
LG = pd.read_csv(f'{OUT}/tables/timing_obs_hmean_lag.csv')
fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 4.3))
ax = axs[0, 0]
for reg, c, lab in [('low', C['lo'], 'hsd[t] = 10'), ('high', C['hi'], 'hsd[t] = 30')]:
    x = LG[LG.regime.str.startswith(reg)]
    ax.plot(x.lag, x.sd, 'o-', color=c, ms=4, label=lab)
    ax.axhline(10 if reg == 'low' else 30, color=c, lw=0.6, ls='--')
ax.set_xlabel('lag k'); ax.set_ylabel('RMS of obs[t] − hmean[t+k] (deg)')
ax.set_title('obs[t] is centred on hmean[t] (k = 0)'); ax.legend(loc='lower right'); ax.set_ylim(0, 45)
panel_label(ax, 'a')
ax = axs[0, 1]
gg = R.groupby(['sub', 'block'])
m = (R.trial >= 3) & (R.trial <= 96)
ks = [-3, -2, -1, 0, 1]
P = np.array([pd.Series(np.abs(cdiff(R.bl, gg.obs.shift(-k)))[m]).groupby(R['sub'][m].values).median().values for k in ks]).T
for p in P: ax.plot(ks, p, color=C['human'], lw=0.4, alpha=0.35)
ax.plot(ks, P.mean(0), 'o-', color=C['human'], lw=1.6, ms=4, label='mean of 30 participants')
ax.set_xticks(ks); ax.set_xticklabels(['t−3', 't−2', 't−1', 't', 't+1'])
ax.set_xlabel('beam obs[·] compared with paddle betloc[t]'); ax.set_ylabel('median |betloc[t] − obs| (deg)')
ax.set_title('Paddle on trial t sits nearest obs[t−1]'); ax.legend(loc='upper left')
panel_label(ax, 'b')
ax = axs[1, 0]
f0 = R[R.trial == 0]
v = cdiff(f0.bl, 0)
ax.hist(v[v != 0], bins=np.arange(-180, 181, 10), color=C['grey'], label=f'moved (n={int((v!=0).sum())})')
ax.bar(0, (v == 0).sum(), width=4, color=C['human'], label=f'left at 0 (n={int((v==0).sum())})')
ax.set_xlabel('betloc at trial 0, wrapped to [−180, 180) (deg)'); ax.set_ylabel('blocks')
ax.set_title('Block-start paddle sits at or near 0°'); ax.legend(loc='upper left', fontsize=6.5); ax.set_xticks([-180, -90, 0, 90, 180])
panel_label(ax, 'c')
ax = axs[1, 1]
mg = R.margin.values
for wv, c, lab in [(60, C['small'], 'small paddle'), (120, C['large'], 'large paddle')]:
    x = mg[R.betwid.round().values == wv]
    ax.hist(x[np.abs(x) < 6], bins=np.arange(-6, 6.01, 0.25), histtype='step', color=c, lw=1.2, label=lab)
ax.axvline(0, color=C['ink2'], lw=0.6, ls='--')
ax.set_xlabel('|pe| − width/2 (deg; < 0 = captured)'); ax.set_ylabel('trials per 0.25° bin')
ax.set_title('Beam landing points around the paddle edge'); ax.set_ylim(0, 165); ax.legend(handles=[Line2D([], [], color=C['small'], label='small paddle'), Line2D([], [], color=C['large'], label='large paddle')], loc='upper right', ncol=2)
panel_label(ax, 'd')
save(fig, f'{FIG}/fig04_integrity_checks')
