"""The whole dataset at a glance (figs/overview_heatmaps): participant (sorted by mean block score, best on top)
x trial-in-session (15 blocks x 100 trials) heat maps of the generative regime, chosen width, tracking error
|paddle - mean| and misses. Also figs/overview_block_tiles: 30 x 15 tiles of block score / P(large)."""
from gallib import *
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

T, B = load()
order = B.groupby('sub')['score'].mean().sort_values(ascending=False)
subs = order.index.to_list()
og = T.groupby('sub')['on_grid'].mean()


def row_labels(ax, ypos, labels, fs=5.8):
    """Alternate row labels left (even rows) and right (odd rows) so 30 rows stay legible at >=5.8 pt."""
    ax.set_yticks(ypos[0::2]); ax.set_yticklabels(labels[0::2], fontsize=fs, family='monospace')
    ax2 = ax.twinx(); ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(ypos[1::2]); ax2.set_yticklabels(labels[1::2], fontsize=fs, family='monospace')
    ax2.tick_params(axis='y', length=0, pad=1.5); ax2.grid(False)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    return ax2


def mat(col):
    M = T.pivot_table(index='sub', columns='gtrial', values=col).loc[subs]
    return M.to_numpy(float)


panels = [
    ('Generative regime (SD)', mat('hi'), ListedColormap([C['lo'], C['hi']]), None, [('SD 10', C['lo']), ('SD 30', C['hi'])]),
    ('Chosen paddle width', mat('large'), ListedColormap([C['small'], C['large']]), None, [('small (60°)', C['small']), ('large (120°)', C['large'])]),
    ('Tracking error |paddle centre − generative mean| (deg)', np.minimum(np.abs(mat('err_mean')), 90), SEQ, (0, 90), None),
    ('Misses', 1 - mat('hit'), ListedColormap(['#f4f3ef', C['bad']]), None, [('hit', '#e4e3de'), ('miss', C['bad'])]),
]
fig, axes = plt.subplots(4, 1, figsize=(FULL_W, 8.0))
ylab = [f'P{s} {"K" if og[s] > 0.5 else "M"}' for s in subs]
for i, (ax, (title, M, cmap, lim, leg)) in enumerate(zip(axes, panels)):
    kw = dict(vmin=lim[0], vmax=lim[1]) if lim else dict(vmin=0, vmax=1)
    im = ax.imshow(M, aspect='auto', interpolation='nearest', cmap=cmap, extent=(-0.5, 1499.5, 29.5, -0.5), **kw)
    for b in range(1, 15):
        ax.axvline(100 * b - 0.5, color='white', lw=0.35)
    row_labels(ax, np.arange(30), ylab)
    ax.set_xticks(np.arange(50, 1500, 100)); ax.set_xticklabels([str(b) for b in range(15)], fontsize=6.5)
    ax.tick_params(axis='both', length=0, pad=1.5); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=8)
    panel_label(ax, 'abcd'[i], dx=-0.075, dy=1.01)
    if leg:
        ax.legend(handles=[mpatches.Patch(color=c, label=l) for l, c in leg], ncol=len(leg), loc='lower right',
                  bbox_to_anchor=(1.0, 1.0), fontsize=6.3, handlelength=1.0, borderaxespad=0.1, columnspacing=0.8)
    else:
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.045, aspect=12)
        cb.set_ticks([0, 30, 60, 90]); cb.set_ticklabels(['0', '30', '60', '≥90']); cb.ax.tick_params(labelsize=6, length=2)
        cb.outline.set_visible(False)
axes[-1].set_xlabel('block (each = 100 trials, left to right in session order)')
fig.supylabel('participant (sorted by mean block score, best on top); K = keyboard, M = mouse', fontsize=7)
save(fig, f'{SEC}/figs/overview_heatmaps')

# zoom: regime (thin row) directly above chosen width (thick row) for each participant, first and last 3 blocks
REG, WID = mat('hi'), mat('large')
cm5 = ListedColormap([C['lo'], C['hi'], C['small'], C['large'], 'white'])
def interleave(cols):
    rows = []
    for k in range(30):
        rows += [REG[k, cols], WID[k, cols] + 2, WID[k, cols] + 2, np.full(len(cols), 4.0)]
    return np.array(rows[:-1])
fig, axes = plt.subplots(2, 1, figsize=(FULL_W, 7.4))
for ax, (b0, lab) in zip(axes, [(0, 'a'), (12, 'b')]):
    cols = np.arange(100 * b0, 100 * b0 + 300)
    M = interleave(cols)
    ax.imshow(M, aspect='auto', interpolation='nearest', cmap=cm5, vmin=-0.5, vmax=4.5,
              extent=(cols[0] - 0.5, cols[-1] + 0.5, M.shape[0] - 0.5, -0.5))
    for b in (b0 + 1, b0 + 2):
        ax.axvline(100 * b - 0.5, color=C['ink'], lw=0.6)
    ax.set_ylim(M.shape[0] - 0.5, -0.5)
    row_labels(ax, np.arange(30) * 4 + 1.0, ylab)
    ax.set_xticks(np.arange(100 * b0, 100 * b0 + 301, 25))
    ax.set_xticklabels([str(x % 100) if x % 100 else f'|b{x // 100}' for x in np.arange(100 * b0, 100 * b0 + 301, 25)], fontsize=6)
    ax.tick_params(axis='both', length=0, pad=1.5); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f'Blocks {b0}–{b0 + 2}: regime (thin row) above chosen width (thick row), per participant', fontsize=8)
    panel_label(ax, lab, dx=-0.075, dy=1.01)
    ax.set_xlabel(f'trial in block (block {b0}, {b0 + 1}, {b0 + 2}; |bN marks the start of block N)', fontsize=7)
fig.legend(handles=[mpatches.Patch(color=c, label=l) for l, c in
                    [('regime SD 10', C['lo']), ('regime SD 30', C['hi']), ('small paddle', C['small']), ('large paddle', C['large'])]],
           ncol=4, loc='outside lower center', fontsize=6.5, handlelength=1.0)
save(fig, f'{SEC}/figs/overview_regime_vs_width')
