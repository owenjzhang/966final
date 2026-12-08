"""Canonical block-trace plot for the random-walk data (section 13: gallery).

plot_block(ax, d, ...) draws one block (or a trial window of it):
  * x = trial in block; y = angle in degrees, UNWRAPPED around the generative mean's continuous path
    (hmean is unwrapped by cumulating circular steps; beams and paddle are put on the branch nearest
    the unwrapped mean, i.e. y = hmean_u + cdiff(value, hmean)).
  * violet line = generative mean, grey dots = beams (hits), red open ring on the beam = miss,
    orange bar per trial = paddle (centre +- width/2, so bar length is 60 or 120 deg),
  * two thin strips above the axis: generative regime (blue = SD 10, orange = SD 30) and chosen
    width (green = small 60, magenta = large 120),
  * dotted horizontal lines at multiples of 360 deg = where the 0/360 seam of the ring lies.
"""
import sys
sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *  # noqa
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

SEC = '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/sec13_gallery'


def unwrap_block(d):
    """d: rows of one block sorted by trial. Returns dict of unwrapped arrays."""
    d = d.sort_values('trial')
    hm = d['hmean'].to_numpy(float)
    step = np.r_[0.0, cdiff(hm[1:], hm[:-1])]
    hm_u = hm[0] + np.cumsum(step)
    # put the whole block on the branch whose mean centre lies in [0, 360) -> keep it as is
    obs_u = hm_u + cdiff(d['obs'].to_numpy(float), hm)
    pad_u = hm_u + cdiff(d['betloc'].to_numpy(float), hm)
    return dict(t=d['trial'].to_numpy(), hm=hm_u, obs=obs_u, pad=pad_u,
                wid=d['betwid'].to_numpy(float), hit=d['hit'].to_numpy().astype(bool),
                hi=d['hi'].to_numpy().astype(bool), large=d['large'].to_numpy().astype(bool))


def _runs(mask_bool, t):
    """Contiguous runs of True in mask -> list of (start, length) in trial units."""
    out = []; i = 0; n = len(mask_bool)
    while i < n:
        if mask_bool[i]:
            j = i
            while j + 1 < n and mask_bool[j + 1]:
                j += 1
            out.append((t[i] - 0.5, t[j] - t[i] + 1)); i = j + 1
        else:
            i += 1
    return out


def plot_block(ax, d, t0=0, t1=99, strips=True, ylim=None, bar_w=0.8, dot_s=7, ring_s=22,
               label=None, xlabel=True, ylabel=True, strip_h=0.06, strip_gap=0.018, seam=True,
               lw_mean=1.1, pad_alpha=0.42, strip_labels=True):
    u = unwrap_block(d)
    m = (u['t'] >= t0) & (u['t'] <= t1)
    t = u['t'][m]; hm = u['hm'][m]; ob = u['obs'][m]; pd_ = u['pad'][m]; wd = u['wid'][m]
    hit = u['hit'][m]; hi = u['hi'][m]; lg = u['large'][m]
    # paddle bars
    ax.bar(t, wd, bottom=pd_ - wd / 2, width=bar_w, color=C['paddle'], alpha=pad_alpha, lw=0, zorder=1)
    # generative mean
    ax.plot(t, hm, color=C['hmean'], lw=lw_mean, zorder=3, solid_capstyle='round')
    # beams
    ax.scatter(t[hit], ob[hit], s=dot_s, color=C['obs'], lw=0, zorder=4)
    ax.scatter(t[~hit], ob[~hit], s=dot_s, color=C['obs'], lw=0, zorder=4)
    ax.scatter(t[~hit], ob[~hit], s=ring_s, facecolor='none', edgecolor=C['bad'], lw=0.8, zorder=5)
    ax.set_xlim(t0 - 0.9, t1 + 0.9)
    if ylim is None:
        lo = min(np.min(ob), np.min(pd_ - wd / 2), np.min(hm)); hi_ = max(np.max(ob), np.max(pd_ + wd / 2), np.max(hm))
        padv = 0.04 * (hi_ - lo)
        ylim = (lo - padv, hi_ + padv)
    ax.set_ylim(*ylim)
    if seam:
        k0, k1 = int(np.floor(ylim[0] / 360)), int(np.ceil(ylim[1] / 360))
        for k in range(k0, k1 + 1):
            if ylim[0] < 360 * k < ylim[1]:
                ax.axhline(360 * k, color=C['grey'], lw=0.6, ls=(0, (1, 2)), zorder=0.5)
    if strips:
        tr = ax.get_xaxis_transform()
        y1 = 1 + strip_gap; y2 = y1 + strip_h + strip_gap
        for (s, l) in _runs(~hi, t):
            ax.add_patch(mpatches.Rectangle((s, y1), l, strip_h, transform=tr, color=C['lo'], clip_on=False, lw=0))
        for (s, l) in _runs(hi, t):
            ax.add_patch(mpatches.Rectangle((s, y1), l, strip_h, transform=tr, color=C['hi'], clip_on=False, lw=0))
        for (s, l) in _runs(~lg, t):
            ax.add_patch(mpatches.Rectangle((s, y2), l, strip_h, transform=tr, color=C['small'], clip_on=False, lw=0))
        for (s, l) in _runs(lg, t):
            ax.add_patch(mpatches.Rectangle((s, y2), l, strip_h, transform=tr, color=C['large'], clip_on=False, lw=0))
        if strip_labels:
            ax.text(1.006, y1 - 0.01, 'SD', transform=ax.transAxes, fontsize=5.3, va='bottom', ha='left', color=C['ink2'])
            ax.text(1.006, y2 + 0.01, 'width', transform=ax.transAxes, fontsize=5.3, va='bottom', ha='left', color=C['ink2'])
    if xlabel:
        ax.set_xlabel('trial in block')
    if ylabel:
        ax.set_ylabel('angle (deg, unwrapped)')
    if label is not None:
        top = 1 + 2 * (strip_h + strip_gap) + 0.02 if strips else 1.02
        ax.text(0, top, label, transform=ax.transAxes, fontsize=7.5, ha='left', va='bottom')
    return u


def legend_handles(include_strips=True):
    h = [Line2D([], [], color=C['hmean'], lw=1.2, label='generative mean'),
         Line2D([], [], ls='', marker='o', ms=3.2, color=C['obs'], label='beam'),
         Line2D([], [], ls='', marker='o', ms=5.5, mfc='none', mec=C['bad'], mew=0.9, label='miss'),
         mpatches.Patch(color=C['paddle'], alpha=0.45, label='paddle (centre ± width/2)')]
    if include_strips:
        h += [mpatches.Patch(color=C['lo'], label='strip: SD 10'), mpatches.Patch(color=C['hi'], label='strip: SD 30'),
              mpatches.Patch(color=C['small'], label='strip: small'), mpatches.Patch(color=C['large'], label='strip: large')]
    return h


def get_block(T, sub, block):
    return T[(T['sub'] == sub) & (T['block'] == block)].sort_values('trial')
