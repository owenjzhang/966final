"""Overlay of all participants' paddles on the two most-shared sequences."""
from core import *
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec

seqs = [30, 7]
fig = plt.figure(figsize=(FULL_W, 6.4))
gs = gridspec.GridSpec(4, 1, height_ratios=[3, 1.15, 3, 1.05], figure=fig, hspace=0.08)
x = np.arange(100)
for r, s in enumerate(seqs):
    bl = BY_SEQ[s]; b0 = bl[0]
    hmu = HM[b0][0] + np.r_[0, np.cumsum(cdiff(HM[b0][1:], HM[b0][:-1]))]   # unwrapped generative mean
    ref = hmu - hmu.mean()                                                  # centre the trace
    ax = fig.add_subplot(gs[2 * r])
    hi = HI[b0]
    for t in range(100):
        if hi[t]: ax.axvspan(t - 0.5, t + 0.5, color=C['hi'], alpha=0.10, lw=0)
    for b in bl:
        ax.plot(x, ref + E[b], color=C['grey'], lw=0.6, alpha=0.7)
    ax.plot(x, ref + cdiff(circmean(L[bl], 0), HM[b0]), color=C['ink'], lw=1.5, label='circular mean of paddles')
    ax.plot(x, ref, color=C['hmean'], lw=1.3, label='generative mean')
    ax.scatter(x, ref + NOISE[b0], s=5, color=C['obs'], zorder=3, label='beam', lw=0)
    ax.plot([], [], color=C['grey'], lw=0.8, label='each participant\'s paddle centre')
    ax.fill_between([], [], color=C['hi'], alpha=0.2, label='high-variance regime (SD 30)')
    ax.set_xlim(-0.5, 99.5); ax.set_ylabel('angle, relative (deg)')
    ax.set_xticklabels([])
    sc = SCORE[bl]
    ax.set_title(f'Sequence {s}: {len(bl)} participants; block scores {sc.min():.0f}–{sc.max():.0f} (mean {sc.mean():.0f})')
    lo, hi_ = np.nanpercentile(np.r_[ref + NOISE[b0], (ref[3:] + E[bl][:, 3:]).ravel()], [0.5, 99.5])
    ax.set_ylim(lo - 10, hi_ + 10)
    if r == 0:
        h, lab = ax.get_legend_handles_labels()
        fig.legend(h, lab, ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.5, handlelength=1.4, columnspacing=1.0)
    panel_label(ax, 'ab'[r])
    # width strip
    axw = fig.add_subplot(gs[2 * r + 1])
    order = np.argsort(-W[bl].mean(1))
    axw.imshow(W[bl][order], aspect='auto', cmap=ListedColormap([C['small'], C['large']]), vmin=0, vmax=1,
               interpolation='nearest', extent=(-0.5, 99.5, len(bl) - 0.5, -0.5))
    axw.set_yticks(range(len(bl))); axw.set_yticklabels([f'{BLK[bl][o]}' for o in order], fontsize=5.5)
    axw.set_ylabel('block #\n(row = person)', fontsize=6.5)
    axw.grid(False)
    for t in range(1, 100):
        if hi[t] != hi[t - 1]: axw.axvline(t - 0.5, color=C['ink'], lw=0.8)
    if r == 1: axw.set_xlabel('trial')
    else: axw.set_xticklabels([])
    axw.text(1.005, 0.75, 'large', color=C['large'], transform=axw.transAxes, fontsize=6.5, fontweight='bold')
    axw.text(1.005, 0.25, 'small', color=C['small'], transform=axw.transAxes, fontsize=6.5, fontweight='bold')
save(fig, f'{HERE}/figs/overlay_shared_sequences')
