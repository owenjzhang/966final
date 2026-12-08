"""Stratified gallery of whole blocks (figs/gallery_1..4). Every example is chosen by a stated rule;
the rules and the chosen (sub, block) are written to tables/gallery_selection.csv."""
from gallib import *
from matplotlib.ticker import MultipleLocator
import stats_select as ss

T, B, S, BS, SQ = ss.T, ss.B, ss.S, ss.BS, ss.SQ
Bi = B.set_index(['sub', 'block'])
sel = []


def median_block(sub):
    """Participant's block with the median score (lower median, rank 8 of 15 when sorted ascending)."""
    b = B[B['sub'] == sub].sort_values(['score', 'block'])
    return int(b.iloc[7]['block'])


def add(fig_id, role, sub, block, rule, stat=''):
    sel.append(dict(fig=fig_id, role=role, sub=sub, block=block, seq=int(Bi.loc[(sub, block), 'seq']),
                    score=int(Bi.loc[(sub, block), 'score']), rule=rule, stat=stat))


def label_for(r):
    d = get_block(T, r['sub'], r['block'])
    role = r['role'].replace(' ', '\\ ')
    return (f"$\\bf{{{role}}}$ — P{r['sub']} block {r['block']} · seq {r['seq']} · score {r['score']} · "
            f"hits {100*d['hit'].mean():.0f}% · large {100*d['large'].mean():.0f}%"
            + (f" · {r['stat']}" if r['stat'] else ''))


def draw(fig_id, name, h_each=1.13):
    rows = [r for r in sel if r['fig'] == fig_id]
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(FULL_W, h_each * n + 0.45))
    yl = {}
    if fig_id == 2:   # same sequence -> same y range so the panels can be compared directly
        for r in rows:
            u = unwrap_block(get_block(T, r['sub'], r['block']))
            lo, hi_ = min(u['obs'].min(), (u['pad'] - u['wid'] / 2).min()), max(u['obs'].max(), (u['pad'] + u['wid'] / 2).max())
            a, b = yl.get(r['seq'], (np.inf, -np.inf)); yl[r['seq']] = (min(a, lo), max(b, hi_))
        yl = {k: (a - 0.03 * (b - a), b + 0.03 * (b - a)) for k, (a, b) in yl.items()}
    for i, (ax, r) in enumerate(zip(axes, rows)):
        u = plot_block(ax, get_block(T, r['sub'], r['block']), label=label_for(r), ylim=yl.get(r['seq']),
                       xlabel=(i == n - 1), ylabel=False, dot_s=5, ring_s=16, bar_w=0.78)
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        ax.yaxis.set_major_locator(MultipleLocator(90 if span < 420 else 180))
        ax.tick_params(labelsize=6.5)
        if i < n - 1:
            ax.set_xticklabels([])
    fig.supylabel('angle (deg, unwrapped around the generative mean)', fontsize=7.5)
    fig.legend(handles=legend_handles(), ncol=8, loc='outside lower center', fontsize=6.2,
               handlelength=1.2, columnspacing=0.9, handletextpad=0.4)
    fig.get_layout_engine().set(h_pad=0.06, hspace=0.04)
    save(fig, f'{SEC}/figs/{name}')


# ---------------- gallery 1: extremes, easy vs hard, early vs late ----------------
best = BS['score'].idxmax(); worst = BS['score'].idxmin()
add(1, 'Best block', *best, 'highest block score of all 450 blocks')
add(1, 'Worst block', *worst, 'lowest block score of all 450 blocks')
add(1, 'Same participant, block 14', worst[0], 14, 'last block of the participant who produced the worst block')
d = B.pivot(index='sub', columns='block', values='score'); imp = (d[14] - d[0])
jumpy = BS['large'].unstack().diff(axis=1).abs().max(axis=1)
policy_switchers = list(jumpy[jumpy > 0.8].index)   # one-step width-policy change between consecutive blocks
typ = (imp - imp.median()).abs().drop([worst[0]] + policy_switchers).idxmin()
add(1, 'Typical learner, block 0', typ, 0, f'excluding the worst-block participant and participants with a block-to-block change in P(large) > 0.8 ({policy_switchers}), the participant whose block14-block0 score change is closest to the median change ({imp.median():.0f} pts)')
add(1, 'Typical learner, block 14', typ, 14, 'same participant, last block')
SQm = SQ[SQ['n_sub'] >= 3]
easy = SQm.sort_values(['frac_hi', 'drift']).index[0]; hard = SQm.sort_values(['frac_hi', 'drift']).index[-1]
for role, sq in [('Easy sequence', easy), ('Hard sequence', hard)]:
    bb = B[B['seq'] == sq].sort_values('score').reset_index(drop=True)
    r = bb.iloc[(len(bb) - 1) // 2]
    add(1, role, int(r['sub']), int(r['block']),
        f"{'lowest' if role.startswith('Easy') else 'highest'} fraction of SD-30 trials among sequences seen by >=3 participants; participant with the median score on it",
        f"SD 30 on {100*SQ.loc[sq,'frac_hi']:.0f}% of trials, seq mean score {SQ.loc[sq,'mean_score']:.0f}")

# ---------------- gallery 2: same sequence, different participants ----------------
for sq in B.groupby('seq').size().sort_values(ascending=False).index[:2]:
    bb = B[B['seq'] == sq].sort_values('score').reset_index(drop=True)
    for role, k in [('Top', len(bb) - 1), ('Median', (len(bb) - 1) // 2), ('Bottom', 0)]:
        r = bb.iloc[k]
        add(2, f'Seq {sq}, {role.lower()} of {len(bb)}', int(r['sub']), int(r['block']),
            f'the two sequences seen by most participants; highest / median / lowest score on that sequence')

# ---------------- gallery 3: input device and update style ----------------
gm = S['score'].median()
Smid = S[(S.large > 0.1) & (S.large < 0.9)]   # keep width-extreme participants out of the device/update contrasts
r_sub = S['nomove'].idxmax()
kb = Smid[Smid.on_grid > 0.9].drop(r_sub, errors='ignore'); ms = Smid[Smid.on_grid < 0.1].drop(r_sub, errors='ignore')
k_sub = (kb['score'] - gm).abs().idxmin(); m_sub = (ms['score'] - gm).abs().idxmin()
add(3, 'Keyboard user', k_sub, median_block(k_sub), 'on_grid > 0.9, 0.1<P(large)<0.9, not the rare mover, participant score closest to the median participant; their median-score block',
    f"on-grid {S.loc[k_sub,'on_grid']:.2f}")
add(3, 'Mouse user', m_sub, median_block(m_sub), 'on_grid < 0.1, 0.1<P(large)<0.9, not the rare mover, participant score closest to the median participant; their median-score block',
    f"on-grid {S.loc[m_sub,'on_grid']:.2f}")
j_sub = S['lr_med'].idxmax()
add(3, 'Big updater', j_sub, median_block(j_sub), 'highest median learning rate upd_c/pe (|pe|>5)',
    f"median LR {S.loc[j_sub,'lr_med']:.2f}, no-move {100*S.loc[j_sub,'nomove']:.0f}%")
cand = Smid[Smid.nomove < 0.25]
p_sub = (cand['lr_med'] - 0.45).abs().idxmin()
add(3, 'Partial updater', p_sub, median_block(p_sub), '0.1<P(large)<0.9, no-move < 25% of trials and median LR closest to 0.45',
    f"median LR {S.loc[p_sub,'lr_med']:.2f}, no-move {100*S.loc[p_sub,'nomove']:.0f}%")
r_sub = S['nomove'].idxmax()
add(3, 'Rare mover', r_sub, median_block(r_sub), 'highest fraction of no-move trials (|upd_c| < 0.01 deg)',
    f"no-move {100*S.loc[r_sub,'nomove']:.0f}%, median LR {S.loc[r_sub,'lr_med']:.2f}")
l_sub = S['lapse'].idxmax()
l_blk = int(BS.loc[l_sub].assign(n=lambda x: x['abserr_med']).sort_values('n').index[-1])
add(3, 'Most lapses', l_sub, l_blk, 'highest fraction of trials with |paddle - mean| > 90 deg; their block with the largest median tracking error',
    f"lapse trials {100*S.loc[l_sub,'lapse']:.1f}%")

# ---------------- gallery 4: paddle-width strategy ----------------
add(4, 'Almost always large', S['large'].idxmax(), median_block(S['large'].idxmax()), 'highest overall P(large)',
    f"all blocks {100*S['large'].max():.0f}% large")
add(4, 'Almost always small', S['large'].idxmin(), median_block(S['large'].idxmin()), 'lowest overall P(large)',
    f"all blocks {100*S['large'].min():.1f}% large")
a_sub = S['adapt'].idxmax()
add(4, 'Most regime adaptive', a_sub, median_block(a_sub), 'largest P(large|SD30) - P(large|SD10)',
    f"P(L|SD30)−P(L|SD10) = {S.loc[a_sub,'adapt']:.2f}")
w_sub = S['wswitch'].idxmax()
add(4, 'Most frequent switcher', w_sub, median_block(w_sub), 'highest rate of width changes between consecutive trials',
    f"switches on {100*S.loc[w_sub,'wswitch']:.0f}% of trials")
mid = S[(S.large > 0.3) & (S.large < 0.7)]
n_sub = mid['adapt'].abs().idxmin()
pl = BS.loc[n_sub]['large']; jump_b = int(pl.diff().abs().idxmax())   # block with the biggest change in P(large)
for b, nm in [(jump_b - 1, 'before'), (jump_b, 'after')]:
    add(4, f'Width set per block ({nm})', n_sub, b,
        '0.3 < P(large) < 0.7 overall and smallest |adaptivity|; the two blocks around their largest block-to-block change in P(large)',
        f"all blocks {100*S.loc[n_sub,'large']:.0f}% large")

if __name__ == '__main__':
    pd.DataFrame(sel).to_csv(f'{SEC}/tables/gallery_selection.csv', index=False)
    print(pd.DataFrame(sel)[['fig', 'role', 'sub', 'block', 'seq', 'score', 'stat']].to_string())
    for f, nm in [(1, 'gallery_1_extremes'), (2, 'gallery_2_same_sequence'), (3, 'gallery_3_input_update'), (4, 'gallery_4_width')]:
        draw(f, nm)
