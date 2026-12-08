"""Zoomed episodes (figs/episodes). Each episode is found by a stated rule over all 450 blocks;
rules + choices -> tables/episode_selection.csv."""
from gallib import *
from matplotlib.ticker import MultipleLocator
import stats_select as ss

T, B, S = ss.T, ss.B, ss.S
W0, W1 = 10, 17          # window: event trial - W0 ... event trial + W1  (28 trials)
blocks = {k: g.reset_index(drop=True) for k, g in T.groupby(['sub', 'block'])}
sel = []


def lag_to(d, t, want_large, maxlag=20):
    lg = d.large.to_numpy()
    for k in range(t, min(100, t + maxlag)):
        if lg[k] == want_large:
            return k - t
    return np.nan


# a/b: regime switches with >=12 trials of the old regime before and >=12 of the new after
rows = []
for (s, b), d in blocks.items():
    hi = d.hi.to_numpy(); lg = d.large.to_numpy()
    for t in range(12, 88):
        if hi[t] != hi[t - 1] and (hi[t - 12:t] == hi[t - 1]).all() and (hi[t:t + 12] == hi[t]).all():
            new_large = bool(hi[t])
            if (lg[t - 3:t] == (not new_large)).all():  # was using the 'old-regime' width just before the switch
                rows.append(dict(sub=s, block=b, t=t, dir='lo->hi' if hi[t] else 'hi->lo', lag=lag_to(d, t, new_large)))
SW = pd.DataFrame(rows)
for dr, title in [('lo->hi', 'SD 10 to 30 switch'), ('hi->lo', 'SD 30 to 10 switch')]:
    x = SW[(SW.dir == dr) & SW.lag.notna()]
    med = x.lag.median()
    # the episode whose lag equals the median lag; among ties the one whose participant score is nearest the median participant
    xx = x[x.lag == np.round(med)].copy(); xx['ds'] = (S.loc[xx['sub'], 'score'].to_numpy() - S.score.median()).__abs__()
    r = xx.sort_values('ds').iloc[0]
    sel.append(dict(name=title, sub=int(r['sub']), block=int(r['block']), t=int(r['t']),
                    rule=f'{dr} switch with >=12 trials of each regime around it, old-regime width on the 3 trials before; '
                         f'width-change lag = median over {len(x)} such episodes ({med:.0f} trials); participant score nearest median',
                    note=f'width follows after {int(r.lag)} trials (median of {len(x)} episodes)'))

# c: fastest drift of the mean: largest |hmean_u[t+6] - hmean_u[t]| over all sequences
best = (0, None)
for (s, b), d in blocks.items():
    u = unwrap_block(d)['hm']
    dd = np.abs(u[6:] - u[:-6])
    if dd.max() > best[0]:
        best = (dd.max(), (s, b, int(np.argmax(dd))))
seq = int(blocks[best[1][:2]].seq[0])
bb = B[B.seq == seq].sort_values('score').reset_index(drop=True); r = bb.iloc[(len(bb) - 1) // 2]
sel.append(dict(name=f'Fast drift: mean moves {best[0]:.0f}° in 6 trials', sub=int(r['sub']), block=int(r['block']), t=best[1][2] + 3,
                rule='largest 6-trial displacement of the unwrapped mean in the dataset; participant with median score on that sequence',
                note=f'{len(bb)} participants saw this sequence'))

# d: wrap: window with the most crossings of the 0/360 seam by the generative mean
best = (0, None)
for (s, b), d in blocks.items():
    if s != d['sub'][0]:
        continue
    hm = d.hmean.to_numpy(float)
    cross = np.abs(np.diff(hm)) > 180
    c = np.convolve(cross, np.ones(25), 'valid')
    if c.max() > best[0]:
        best = (c.max(), (s, b, int(np.argmax(c)) + 12))
seq = int(blocks[best[1][:2]].seq[0])
bb = B[B.seq == seq].sort_values('score').reset_index(drop=True); r = bb.iloc[(len(bb) - 1) // 2]
for nm in ['Wrap, raw 0–360 coordinates', 'Same wrap, unwrapped (as everywhere else)']:
    sel.append(dict(name=nm, sub=int(r['sub']), block=int(r['block']), t=best[1][2],
                    rule='25-trial window with the most crossings of the 0/360 seam by the mean; participant with median score on that sequence',
                    note=f'{int(best[0])} seam crossings by the mean in 25 trials'))

# e: longest run of consecutive misses (excluding runs that start at trial 0)
best = (0, None)
for (s, b), d in blocks.items():
    h = d.hit.to_numpy(); cur = 0
    for t in range(1, 100):
        cur = cur + 1 if h[t] == 0 else 0
        if cur > best[0]:
            best = (cur, (s, b, t - cur + 1))
s, b, t = best[1]
sel.append(dict(name=f'Longest run of misses ({best[0]})', sub=s, block=b, t=t,
                rule='longest run of consecutive misses in the dataset (runs starting at trial 0 excluded)', note=''))

# f: outlier beams in a calm stretch: SD-10 trial preceded by >=6 SD-10 trials, |noise| >= 30 (3 SD), small paddle
rows = []
for (s, b), d in blocks.items():
    hi = d.hi.to_numpy(); nz = d.noise.to_numpy(); lg = d.large.to_numpy()
    for t in range(6, 95):
        if not hi[t - 6:t + 1].any() and abs(nz[t]) >= 30 and not lg[t] and not hi[t + 1]:
            rows.append(dict(sub=s, block=b, t=t, noise=nz[t], lr=d.upd_c[t] / d.pe[t], pe=d.pe[t]))
OU = pd.DataFrame(rows)
ch = OU[OU.lr >= 0.8].sort_values('noise', key=np.abs).iloc[-1]
ig = OU[OU.lr.abs() <= 0.2].sort_values('noise', key=np.abs).iloc[-1]
frac_ch = np.mean(OU.lr >= 0.8); frac_ig = np.mean(OU.lr.abs() <= 0.2)
for r, nm in [(ch, 'Outlier beam chased'), (ig, 'Outlier beam ignored')]:
    sel.append(dict(name=f'{nm} (noise {r.noise:+.0f}°, LR {r.lr:.2f})', sub=int(r['sub']), block=int(r['block']), t=int(r.t),
                    rule=f'SD-10 trial after >=6 SD-10 trials, |noise|>=30 (3 SD), small paddle; largest |noise| with LR>=0.8 (chased) or |LR|<=0.2 (ignored). '
                         f'Of {len(OU)} such outliers, {100*frac_ch:.0f}% chased (LR>=0.8), {100*frac_ig:.0f}% ignored (|LR|<=0.2)',
                    note=''))

ES = pd.DataFrame(sel)
ES.to_csv(f'{SEC}/tables/episode_selection.csv', index=False)
print(ES[['name', 'sub', 'block', 't', 'note']].to_string()); print(ES.rule.iloc[-1])


def plot_raw(ax, d, t0, t1):
    d = d[(d.trial >= t0) & (d.trial <= t1)]
    t = d.trial.to_numpy()
    for k in (-360, 0, 360):
        ax.bar(t, d.betwid, bottom=d.betloc - d.betwid / 2 + k, width=0.8, color=C['paddle'], alpha=0.42, lw=0)
    hm = d.hmean.to_numpy(float).copy(); hmp = hm.copy()
    jumps = np.where(np.abs(np.diff(hm)) > 180)[0]
    tt = t.astype(float)
    hm_plot = np.insert(hm, jumps + 1, np.nan); t_plot = np.insert(tt, jumps + 1, np.nan)
    ax.plot(t_plot, hm_plot, color=C['hmean'], lw=1.1)
    h = d.hit.to_numpy().astype(bool)
    ax.scatter(t, d.obs, s=7, color=C['obs'], lw=0, zorder=4)
    ax.scatter(t[~h], d.obs[~h], s=22, facecolor='none', edgecolor=C['bad'], lw=0.8, zorder=5)
    ax.set_ylim(0, 360); ax.set_xlim(t0 - 0.9, t1 + 0.9)
    ax.yaxis.set_major_locator(MultipleLocator(90))


order = [0, 1, 2, 5, 3, 4, 6, 7]   # put the two wrap panels side by side
sel = [sel[k] for k in order]
fig, axes = plt.subplots(4, 2, figsize=(FULL_W, 7.9))
for i, (ax, r) in enumerate(zip(axes.flat, sel)):
    d = blocks[(r['sub'], r['block'])]
    t0 = max(0, r['t'] - W0); t1 = min(99, t0 + W0 + W1)
    t0 = t1 - (W0 + W1)
    if r['name'].startswith('Wrap, raw'):
        plot_raw(ax, d, t0, t1)
        ax.set_ylabel('')
    else:
        u = plot_block(ax, d, t0=t0, t1=t1, xlabel=False, ylabel=False, dot_s=8, ring_s=24, strip_labels=(i % 2 == 1))
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        ax.yaxis.set_major_locator(MultipleLocator(45 if span < 220 else 90))
    if r['name'].startswith('Fast drift'):
        ax.axvspan(r['t'] - 3 - 0.5, r['t'] + 3 - 0.5, color=C['light'], alpha=0.6, lw=0, zorder=0.3)
    elif r['name'].startswith('Longest run'):
        ax.axvspan(r['t'] - 0.5, r['t'] + int(r['name'].split('(')[1].rstrip(')')) - 0.5, color=C['light'], alpha=0.6, lw=0, zorder=0.3)
    elif not r['name'].startswith('Wrap, raw') and not r['name'].startswith('Same wrap'):
        ax.axvline(r['t'] - 0.5, color=C['ink2'], lw=0.6, ls=(0, (3, 2)), zorder=0.5)
    sc = int(B[(B['sub'] == r['sub']) & (B.block == r['block'])].score.iloc[0])
    raw = r['name'].startswith('Wrap, raw')
    ax.text(0.0, 1.02 if raw else 1.18, r['name'], transform=ax.transAxes, fontsize=7.6, fontweight='bold', va='bottom')
    ax.text(0.0, -0.13, f"P{r['sub']} block {r['block']}, trials {t0}–{t1}", transform=ax.transAxes, fontsize=6.2,
            color=C['ink2'], va='top')
    panel_label(ax, 'abcdefgh'[i], dy=1.02 if raw else 1.18)
    ax.tick_params(labelsize=6.5)
fig.supylabel('angle (deg, unwrapped around the generative mean unless stated)', fontsize=7.5)
fig.legend(handles=legend_handles(), ncol=8, loc='outside lower center', fontsize=6.2, handlelength=1.2,
           columnspacing=0.9, handletextpad=0.4)
save(fig, f'{SEC}/figs/episodes')
