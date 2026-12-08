import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from matplotlib.colors import ListedColormap
T, B = load()
SEQ_ID = int(sys.argv[1]) if len(sys.argv) > 1 else 30
d = T[T.seq == SEQ_ID].sort_values(['sub', 'trial'])
subs = d.groupby('sub').large.mean().sort_values().index.tolist()
one = d[d['sub'] == subs[0]]
mu = one.hmean.values.astype(float); mu_u = mu[0] + np.r_[0, np.cumsum(cdiff(mu[1:], mu[:-1]))]
obs_u = mu_u + cdiff(one.obs.values, mu)
fig = plt.figure(figsize=(FULL_W, 3.3))
gs = fig.add_gridspec(2, 1, height_ratios=[2.25, 1.0], hspace=0.05)
ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax)
hi = one.hi.values
for t in range(100):
    if hi[t]: ax.axvspan(t - 0.5, t + 0.5, color=C['hi'], alpha=0.10, lw=0)
for s in subs:
    g = d[d['sub'] == s]; y = mu_u + cdiff(g.betloc.values, mu)
    ax.plot(g.trial.values[1:], y[1:], color=C['human'], lw=0.6, alpha=0.45)
ax.plot(range(100), mu_u, color=C['hmean'], lw=1.6, label='generative mean')
ax.scatter(range(100), obs_u, s=7, color=C['obs'], zorder=3, label='beam', linewidths=0)
ax.plot([], [], color=C['human'], lw=0.8, alpha=0.6, label=f'paddle centre, {len(subs)} participants')
ax.set_ylabel('angle (deg, unwrapped)'); ax.legend(loc='best', ncol=3, fontsize=7)
ax.set_title(f'Sequence {SEQ_ID}: {len(subs)} participants on identical beams (shading = high-variance regime)')
plt.setp(ax.get_xticklabels(), visible=False)
M = np.vstack([d[d['sub'] == s].large.values for s in subs])
ax2.imshow(M, aspect='auto', cmap=ListedColormap([C['small'], C['large']]), interpolation='nearest', extent=(-0.5, 99.5, len(subs) - 0.5, -0.5), vmin=0, vmax=1)
for k in range(1, len(subs)): ax2.axhline(k - 0.5, color='white', lw=1.0)
ax2.set_yticks(range(len(subs))); ax2.set_yticklabels([f'P{s}' for s in subs], fontsize=6)
ax2.grid(False); ax2.set_xlabel('trial in block'); ax2.set_ylabel('chosen width')
sw = np.flatnonzero(np.diff(hi) != 0) + 1
for x in sw: ax2.axvline(x - 0.5, color='white', lw=0.9, ls=(0, (2, 2)))
ax.set_xlim(-0.5, 99.5)
save(fig, f'overlay_seq{SEQ_ID}')
sc = B[B.seq == SEQ_ID].set_index('sub').score.reindex(subs)
print(SEQ_ID, len(subs), 'scores', sc.values, 'P(large)', d.groupby('sub').large.mean().reindex(subs).round(2).values, 'frac hi', hi.mean())
