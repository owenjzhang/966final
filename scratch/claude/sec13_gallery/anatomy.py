"""Annotated 'how to read a block trace' figure (figs/anatomy_block).
Selection rule: participant = among those with regime adaptivity P(L|SD30)-P(L|SD10) >= 0.15 and 0.1 < P(large) < 0.9,
the one whose mean block score is closest to the median participant's; block = among that participant's blocks not already in the gallery that
contain a low->high switch preceded by >= 10 low-SD trials and followed by a change to the large paddle within 15 trials,
a high->low switch, at least one miss and at least one no-move trial after |pe| > 8 deg, the one with score closest
to the participant's median score."""
from gallib import *
import stats_select as ss

S, T, B = ss.S, ss.T, ss.B
c = S[(S.adapt >= 0.15) & (S.large > 0.1) & (S.large < 0.9)]
sub = int((c.score - S.score.median()).abs().idxmin())


def episodes(d):
    hi = d.hi.to_numpy(); lg = d.large.to_numpy(); n = len(d)
    lohi = []
    for t in range(10, n - 5):
        if hi[t] and not hi[t - 1] and not hi[t - 10:t].any():
            later = np.where(lg[t:min(n, t + 16)])[0]
            if len(later) and not lg[t - 1]:
                lohi.append((t, t + int(later[0])))
    hilo = [t for t in range(1, n) if (not hi[t]) and hi[t - 1]]
    return lohi, hilo


used = pd.read_csv(f'{SEC}/tables/gallery_selection.csv')
used = set(zip(used['sub'], used['block']))
cands = []
for b in range(15):
    if (sub, b) in used:
        continue
    d = get_block(T, sub, b).reset_index(drop=True)
    lohi, hilo = episodes(d)
    nomove = d[(np.abs(d.upd_c) < 0.01) & (np.abs(d.pe) > 8)]
    if lohi and hilo and (d.hit == 0).any() and len(nomove):
        sc = int(B[(B['sub'] == sub) & (B.block == b)].score.iloc[0])
        cands.append((abs(sc - B[B['sub'] == sub].score.median()), b))
block = sorted(cands)[0][1]
d = get_block(T, sub, block).reset_index(drop=True)
lohi, hilo = episodes(d)
sc = int(B[(B['sub'] == sub) & (B.block == block)].score.iloc[0])
print('anatomy: sub', sub, 'block', block, 'score', sc, 'lohi', lohi, 'hilo', hilo)

fig, ax = plt.subplots(figsize=(FULL_W, 3.3))
u = plot_block(ax, d, dot_s=9, ring_s=26, bar_w=0.8,
               label=f'P{sub} block {block} · seq {int(d.seq[0])} · score {sc} · hits {100*d.hit.mean():.0f}% · large {100*d.large.mean():.0f}%')
y0, y1 = ax.get_ylim(); span = y1 - y0; ax.set_ylim(y0 - 0.36 * span, y1 + 0.30 * span)
hm, pad, ob = u['hm'], u['pad'], u['obs']
box = dict(boxstyle='round,pad=0.25', fc='white', ec=C['grey'], lw=0.5)
arr = dict(arrowstyle='-|>', color=C['ink'], lw=0.7, shrinkA=1, shrinkB=2, mutation_scale=7)
notes = []


def note(n, xy, xytext, text, ha='center'):
    ax.annotate('', xy=xy, xytext=xytext, arrowprops=arr, zorder=8)
    ax.text(*xytext, f'{n}  {text}', fontsize=6.6, ha=ha, va='center', bbox=box, zorder=9)


top = y1 + 0.16 * span; bot = y0 - 0.21 * span
# 1 start-of-block guess
note(1, (0, pad[0] - d.betwid[0] / 2), (1.5, bot), f'trial 0: placed before any beam;\nhere {abs(d.err_mean[0]):.0f}° from the mean', ha='left')
# 2 low-variance stretch tracked with small paddle: longest run of (low & small)
ls = (~u['hi']) & (~u['large']); best = (0, 0); cur = 0
for i, z in enumerate(ls):
    cur = cur + 1 if z else 0
    if cur > best[1]:
        best = (i - cur + 1, cur)
s0, L = best; mid = s0 + L // 2
yb = max((pad + d.betwid / 2)[s0:s0 + L].max(), ob[s0:s0 + L].max()) + 0.03 * span
ax.annotate('', xy=(s0 - 0.4, yb), xytext=(s0 + L - 0.6, yb),
            arrowprops=dict(arrowstyle='|-|', color=C['lo'], lw=0.9, mutation_scale=2.5))
note(2, (mid, yb + 0.01 * span), (mid, top), f'SD 10 stretch, trials {s0}-{s0 + L - 1}: small paddle\nhugs the mean, most beams inside')
# 3 low->high switch and delayed width change
ts, tw = max(lohi, key=lambda p: p[1] - p[0])   # the most delayed width change
ax.axvline(ts - 0.5, color=C['hi'], lw=0.8, ls='--', zorder=0.6)
ax.axvline(tw - 0.5, color=C['large'], lw=0.8, ls='--', zorder=0.6)
yb3 = y1 + 0.02 * span
ax.annotate('', xy=(ts - 0.5, yb3), xytext=(tw - 0.5, yb3), arrowprops=dict(arrowstyle='<->', color=C['ink'], lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=0))
note(3, ((ts + tw) / 2 - 0.5, yb3 + 0.01 * span), (max(tw + 12, 60), top),
     f'SD switches 10 to 30 at trial {ts} (orange dash);\nlarge paddle from trial {tw} (pink dash), {tw - ts} trials later')
# 4 a miss and the following update: largest |pe| miss followed by a move
miss = [t for t in range(1, 98) if not u['hit'][t] and abs(d.upd_c[t]) > 5 and abs(d.pe[t]) <= 90 and abs(t - ts) > 6 and abs(t - mid) > 6]
tm = max(miss, key=lambda t: abs(d.pe[t]))
ax.annotate('', xy=(tm + 1, pad[tm + 1]), xytext=(tm, pad[tm]),
            arrowprops=dict(arrowstyle='-|>', color=C['bad'], lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=7)
note(4, (tm, ob[tm] - 0.03 * span), (tm + 11, bot), f'miss at trial {tm} (pe {d.pe[tm]:+.0f}°); next paddle\nmoves {d.upd_c[tm]:+.0f}° toward it (red arrow)')
# 5 a no-move trial: the largest |pe| that was followed by no paddle move
nm = [t for t in range(1, 98) if abs(d.upd_c[t]) < 0.01 and abs(t - tm) > 5 and abs(t - ts) > 4 and abs(t - mid) > 4]
tn = max(nm, key=lambda t: abs(d.pe[t]))
note(5, (tn + 0.5, pad[tn] - d.betwid[tn] / 2 - 0.02 * span), (tn - 4, bot),
     f'no move after trial {tn} despite\npe {d.pe[tn]:+.0f}°: same paddle twice')
fig.legend(handles=legend_handles(), ncol=8, loc='outside lower center', fontsize=6.2, handlelength=1.2, columnspacing=0.9, handletextpad=0.4)
save(fig, f'{SEC}/figs/anatomy_block')
open(f'{SEC}/tables/anatomy_selection.txt', 'w').write(
    f'sub {sub} block {block} score {sc}; lo->hi {lohi}; hi->lo {hilo}; SD10 small run start {s0} len {L}; '
    f'miss {tm} pe {d.pe[tm]:.1f} upd {d.upd_c[tm]:.1f}; nomove {tn} pe {d.pe[tn]:.1f}\n' + __doc__)
