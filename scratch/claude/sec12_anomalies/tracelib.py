"""Raw-trace plotting helper (beams = grey dots, generative mean = violet line, paddle = orange band)."""
import sys
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *


def trace(ax, T, sub, block, t0, t1, mark=None, legend=False, ref=None):
    d = T[(T['sub'] == sub) & (T.block == block) & (T.trial >= t0) & (T.trial <= t1)]
    # unwrap the generative mean, then place every other angle at its shortest distance from the mean
    hm = d.hmean.values.astype(float)
    hu = hm[0] + np.r_[0, np.cumsum(cdiff(hm[1:], hm[:-1]))]
    un = lambda v: hu + cdiff(v, hm)
    t = d.trial.values; pl = un(d.betloc.values); hw = d.betwid.values / 2
    for ti, p, h, miss in zip(t, pl, hw, d.hit.values == 0):
        ax.add_patch(plt.Rectangle((ti - 0.42, p - h), 0.84, 2 * h, color=C['paddle'], alpha=0.28, lw=0))
    ax.plot(t, pl, '-', color=C['paddle'], lw=0.8, label='paddle centre ± width/2')
    ax.plot(t, un(d.hmean.values), '-', color=C['hmean'], lw=1.2, label='generative mean')
    ax.plot(t, un(d.obs.values), 'o', color=C['obs'], ms=2.6, mew=0, label='beam')
    miss = d.hit.values == 0
    ax.plot(t[miss], un(d.obs.values)[miss], 'x', color=C['bad'], ms=3, mew=0.8, label='miss')
    if mark is not None:
        ax.axvspan(mark[0] - 0.5, mark[1] + 0.5, color=C['light'], alpha=0.6, lw=0, zorder=0)
    ax.set_xlim(t0 - 0.6, t1 + 0.6)
    ax.set_xlabel('trial in block'); ax.set_ylabel('angle (deg)')
    if legend:
        ax.legend(loc='best', fontsize=6, handlelength=1.2)
    return d
