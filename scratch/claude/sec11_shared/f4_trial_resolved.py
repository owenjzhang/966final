"""Where in a sequence people agree: event-locked pairwise disagreement."""
from core import *

res = np.load(f'{HERE}/tables/trial_resolved.npy', allow_pickle=True).item()
def band(ax, x, Y, col, lab=None, mk=None):
    m, s = np.nanmean(Y, 1), sem(Y, axis=1)
    ax.fill_between(x, m - s, m + s, color=col, alpha=0.2, lw=0)
    ax.plot(x, m, color=col, lw=1.2, label=lab, marker=mk, ms=3)

fig, axs = plt.subplots(2, 3, figsize=(FULL_W, 3.9), sharey='row', gridspec_kw=dict(width_ratios=[1.3, 1.1, 1]))
for row, key, yl in [(0, 'l', 'mean |paddle A − B| (deg)'), (1, 'w', 'P(widths differ)')]:
    ax = axs[row, 0]
    band(ax, res['trial']['x'], res['trial'][key], C['human'])
    ax.set_xlabel('trial in block'); ax.set_ylabel(yl)
    if row == 0: ax.set_title('Across the block'); ax.set_ylim(10, 60)
    ax = axs[row, 1]
    band(ax, res['lo2hi']['x'], res['lo2hi'][key], C['hi'], 'switch low to high')
    band(ax, res['hi2lo']['x'], res['hi2lo'][key], C['lo'], 'switch high to low')
    ax.axvline(0, color=C['grey'], lw=0.7, ls=':')
    ax.set_xlabel('trials since variance switch')
    if row == 0: ax.set_title('Around variance switches'); ax.legend(loc='upper right', fontsize=6.3)
    ax = axs[row, 2]
    x = np.arange(len(res['surprise']['x']))
    band(ax, x, res['surprise'][key], C['ink'], mk='o')
    ed = res['surprise']['edges']
    ax.set_xticks(x); ax.set_xticklabels([f'{a}–{b}' for a, b in zip(ed[:-1], ed[1:])], rotation=45, fontsize=6.2)
    ax.set_xlabel('surprise of last beam (deg)')
    if row == 0: ax.set_title('After a surprising beam')
axs[1, 0].set_ylim(0.35, 0.56)
for a, l in zip(axs.ravel(), 'abcdef'): panel_label(a, l)
save(fig, f'{HERE}/figs/agreement_trial_resolved')
