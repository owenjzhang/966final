import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
OUT = f'{WORK}/sec02_session'
E = load_events(); T, B = load(); sid2sub = T.drop_duplicates('sub').set_index('sub_id')['sub'].to_dict()
BL = pd.read_csv(f'{OUT}/tables/blocks_timing_behaviour.csv')
P = pd.read_csv(f'{OUT}/tables/participant_timeline.csv')
SP = pd.read_csv(f'{OUT}/tables/participant_summary.csv', index_col=0)
QA = pd.read_csv(f'{OUT}/tables/quiz_attempts.csv').fillna('')
KEY = 'DDAC'
kbd = SP.kbd

# ---------- Fig 1: session Gantt ----------
fig, ax = plt.subplots(figsize=(FULL_W, 5.2))
orderP = P.sort_values('session')['sub_id'].tolist()
cI, cR, cP = '#b9b7b0', '#e0c58a', '#8fb8e8'
for y, s in enumerate(orderP):
    e = E[s]; m = lambda t: t / 60000
    t0, acc, si = e['startConsent'][0][0], e['didAcceptConsent'][0][0], e['startInstructions'][0][0]
    q = [t for t, _ in e['submitQuizAnswers']]; sb = [t for t, _ in e['startBlock']]; fb = [t for t, _ in e['finishBlock']]
    h = 0.72
    ax.barh(y, m(acc - t0), left=m(t0), height=h, color=C['light'], lw=0)
    ax.barh(y, m(q[0] - si), left=m(si), height=h, color=cI, lw=0)
    if len(q) > 1: ax.barh(y, m(q[-1] - q[0]), left=m(q[0]), height=h, color=cR, lw=0)
    ax.barh(y, m(sb[0] - q[-1]), left=m(q[-1]), height=h, color=cP, lw=0)
    for i in range(15):
        ax.barh(y, m(fb[i] - sb[i]), left=m(sb[i]), height=h, color=C['human'] if i % 2 == 0 else C['ink2'], lw=0)
    for k, tq in enumerate(q):
        ok = k == len(q) - 1
        ax.plot(m(tq), y, marker='|' , ms=6, mew=1.1, color=C['good'] if ok else C['bad'])
    dev = 'K' if kbd[sid2sub[s]] else 'M'
    ax.text(-0.6, y, f"P{sid2sub[s]} {dev}", ha='right', va='center', fontsize=5.5, color=C['kbd'] if dev == 'K' else C['mouse'])
ax.set_yticks([]); ax.set_ylim(-0.7, 29.7); ax.set_xlim(-6.5, 114)
ax.set_xlabel('time since page load (min)'); ax.grid(axis='y', visible=False)
ax.set_title('Session timeline per participant (sorted by total duration)')
leg = [Patch(color=C['light'], label='consent'), Patch(color=cI, label='instructions (1st pass)'),
       Patch(color=cR, label='instruction re-reads after failed quiz'), Patch(color=cP, label='post-quiz pages'),
       Patch(color=C['human'], label='task blocks (alternating shade)'),
       Line2D([], [], color=C['bad'], marker='|', ls='', ms=6, mew=1.1, label='quiz failed'),
       Line2D([], [], color=C['good'], marker='|', ls='', ms=6, mew=1.1, label='quiz passed')]
ax.legend(handles=leg, loc='lower right', fontsize=6.5, ncol=1)
EV = {sid2sub[k]: v for k, v in E.items()}
rowy = lambda sub: orderP.index(P.set_index('sub').sub_id[sub])
# labels placed directly on/next to their targets (no leader lines)
b = EV[25]; g0, g1 = b['finishBlock'][11][0] / 60000, b['startBlock'][12][0] / 60000
ax.text((g0 + g1) / 2, rowy(25), '17.8-min break', fontsize=6, ha='center', va='center')
b = EV[29]; ax.text(P.set_index('sub').session[29] / 60 + 1.5, rowy(29), '13 quiz submissions (red/green ticks)', fontsize=6.3, va='center')
cs = int(P.loc[P.consent.idxmax(), 'sub']); b = EV[cs]
ax.text((b['startConsent'][0][0] + b['didAcceptConsent'][0][0]) / 120000, rowy(cs), f'{P.consent.max()/60:.0f} min on consent page', fontsize=6, ha='center', va='center')
b = EV[14]
ax.text((b['startBlock'][13][0] + b['finishBlock'][13][0]) / 120000, rowy(14) + 0.55, 'block 13: 14.8 min', fontsize=6.3, ha='center', va='bottom')
ax.set_ylim(-0.7, 30.3)
save(fig, f'{OUT}/figs/session_gantt')

# ---------- Fig 2: pace across blocks + breaks ----------
fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.7), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]
piv = BL.pivot(index='sub', columns='block', values='spt')
for s, r in piv.iterrows():
    ax.plot(np.arange(15), r.values, color=C['kbd'] if kbd[s] else C['mouse'], lw=0.5, alpha=0.55)
ax.plot(np.arange(15), piv.median(), color=C['human'], lw=2, label='median over participants')
ax.plot(np.arange(15), piv.mean(), color=C['human'], lw=1.2, ls='--', label='mean')
ax.set_yscale('log'); ax.set_yticks([1, 1.5, 2, 3, 5, 9]); ax.set_yticklabels(['1', '1.5', '2', '3', '5', '9'])
ax.minorticks_off(); ax.set_ylim(1.0, 9.5); ax.set_xticks(range(0, 15, 2))
ax.set_xlabel('block (0-based)'); ax.set_ylabel('block duration / 100 (s per trial)')
ax.set_title('Pace across blocks')
ax.legend(handles=[Line2D([], [], color=C['human'], lw=2, label='median'), Line2D([], [], color=C['human'], lw=1.2, ls='--', label='mean'),
                   Line2D([], [], color=C['kbd'], lw=0.8, label='keyboard participant'), Line2D([], [], color=C['mouse'], lw=0.8, label='mouse participant')],
          loc='upper right', fontsize=6.5)
panel_label(ax, 'a')
ax = axs[1]
br = BL.brk_before.dropna()
bins = np.logspace(np.log10(1), np.log10(1200), 30)
ax.hist(br, bins=bins, color=C['grey'])
ax.set_xscale('log'); ax.set_xlabel('break between blocks (s)'); ax.set_ylabel('count (of 420 breaks)')
ax.axvline(br.median(), color=C['human'], lw=1); ax.text(br.median() * 1.1, ax.get_ylim()[1] * 0.9, f'median {br.median():.1f} s', fontsize=6.5)
ax.set_title('Breaks between blocks'); panel_label(ax, 'b')
save(fig, f'{OUT}/figs/pace_blocks_breaks')

# ---------- Fig 3: pace vs performance ----------
R = pd.read_csv(f'{OUT}/tables/within_sub_pace_rho.csv', index_col=0)
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
for ax, y, lab, tit in [(axs[0], 'score', 'mean block score (points)', 'Slower participants score less'),
                        (axs[1], 'abserr', 'mean |paddle − generative mean| (deg)', 'and track the mean worse')]:
    for g, col, nm in [(1, C['kbd'], 'keyboard'), (0, C['mouse'], 'mouse')]:
        d = SP[SP.kbd == g]; ax.scatter(d.spt, d[y], s=12, color=col, label=f'{nm} (n={len(d)})', lw=0)
    ax.set_xscale('log'); ax.set_xticks([1.2, 1.5, 2, 2.5]); ax.set_xticklabels(['1.2', '1.5', '2', '2.5']); ax.minorticks_off()
    ax.set_xlabel('mean s per trial'); ax.set_ylabel(lab); ax.set_title(tit)
axs[0].legend(loc='lower left', fontsize=6.5)
panel_label(axs[0], 'a'); panel_label(axs[1], 'b')
ax = axs[2]
cols = [('absupd', 'mean |update|'), ('still', 'frac. no move'), ('score', 'score'), ('hit', 'hit rate'), ('large', 'frac. large')]
rng = np.random.default_rng(1)
for i, (c, nm) in enumerate(cols):
    ax.scatter(np.full(30, i) + rng.uniform(-.15, .15, 30), R[c], s=6, color=C['grey'], lw=0)
    ci = boot_ci(R[c].values); ax.errorbar(i, R[c].mean(), yerr=[[R[c].mean() - ci[0]], [ci[1] - R[c].mean()]], fmt='o', color=C['human'], ms=4, capsize=0, lw=1.2)
ax.axhline(0, color=C['ink2'], lw=0.7)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([n for _, n in cols], rotation=35, ha='right')
ax.set_ylabel('within-participant Spearman ρ\n(block pace vs measure)'); ax.set_title('Within participant'); panel_label(ax, 'c')
save(fig, f'{OUT}/figs/pace_vs_performance')

# ---------- Fig 4: instructions and quiz ----------
PG = pd.read_csv(f'{OUT}/tables/page_dwell.csv', index_col=0)
fig = plt.figure(figsize=(FULL_W, 4.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1, 1.3])
ax = fig.add_subplot(gs[0, 0])
vc = P.n_quiz.value_counts().sort_index()
xs = [str(i) for i in vc.index]; ax.bar(xs, vc.values, color=C['grey'])
ax.set_xlabel('quiz submissions until pass'); ax.set_ylabel('participants'); ax.set_title('Quiz attempts'); ax.grid(axis='x', visible=False)
panel_label(ax, 'a')
ax = fig.add_subplot(gs[0, 1])
first = QA[QA.attempt == 1]
fails = QA[QA.answers != KEY]
wr1 = [(first[f'q{j+1}'] != KEY[j]).sum() for j in range(4)]
ever = [fails[fails[f'q{j+1}'] != KEY[j]]['sub'].nunique() for j in range(4)]
x = np.arange(4)
ax.bar(x - .2, wr1, .4, color=C['bad'], label='wrong on 1st attempt')
ax.bar(x + .2, ever, .4, color=C['grey'], label='ever wrong')
ax.set_xticks(x); ax.set_xticklabels([f'Q{j+1}\n(key {KEY[j]})' for j in range(4)])
ax.set_ylabel('participants (of 30)'); ax.set_title('Which questions were failed'); ax.legend(fontsize=6.5, loc='upper right', bbox_to_anchor=(1.0, 1.0)); ax.set_ylim(0, 21); ax.set_yticks([0, 5, 10, 15, 20]); ax.grid(axis='x', visible=False)
panel_label(ax, 'b')
ax = fig.add_subplot(gs[:, 2])
d = QA[QA['sub'] == 29].reset_index(drop=True)
for i, r in d.iterrows():
    for j in range(4):
        a = r[f'q{j+1}']; ok = a == KEY[j]
        ax.add_patch(plt.Rectangle((j, i), 0.92, 0.85, color=C['good'] if ok else C['bad'], alpha=0.25 if ok else 0.55, lw=0))
        ax.text(j + .46, i + .43, a, ha='center', va='center', fontsize=7)
ax.set_xlim(-0.1, 4); ax.set_ylim(len(d), -0.2); ax.set_xticks(np.arange(4) + .46); ax.set_xticklabels([f'Q{j+1}' for j in range(4)])
ax.set_yticks(np.arange(len(d)) + .43); ax.set_yticklabels(range(1, len(d) + 1)); ax.set_ylabel('submission'); ax.grid(False)
ax.spines['left'].set_visible(False); ax.spines['bottom'].set_visible(False); ax.tick_params(length=0)
ax.set_title('Participant 29: 13 submissions\n(green = correct, red = wrong)'); panel_label(ax, 'd')
ax = fig.add_subplot(gs[1, :2])
PGV = pd.read_csv(f'{OUT}/tables/instruction_page_visits.csv'); PGV['visit'] = (~PGV.rep).cumsum()
V = PGV.groupby(['sub', 'visit']).agg(page=('page', 'first'), dwell=('dwell', 'sum'), attempt=('attempt', 'first')).reset_index()
fp = V[V.attempt == 0].groupby(['sub', 'page']).dwell.sum().unstack()
post = V[V.page >= 13].groupby(['sub', 'page']).dwell.sum().unstack()
fp = pd.concat([fp.loc[:, :12], post], axis=1)
for p in fp.columns:
    vals = fp[p].dropna()
    ax.scatter(np.full(len(vals), p) + rng.uniform(-.2, .2, len(vals)), vals, s=4, color=C['grey'], lw=0)
    ax.plot([p - .3, p + .3], [vals.median()] * 2, color=C['human'], lw=1.5)
ax.set_yscale('log'); ax.set_xticks(range(15)); ax.set_xticklabels([str(p) if p < 12 else {12: '12\nquiz', 13: '13', 14: '14'}[p] for p in range(15)])
ax.set_xlabel('instruction page index (0 = startInstructions; 13–14 shown only after passing)')
ax.set_ylabel('time on page, 1st pass (s)'); ax.set_title('Time per instruction page (bar = median)')
ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(['1', '3', '10', '30', '100', '300']); ax.minorticks_off()
panel_label(ax, 'c')
save(fig, f'{OUT}/figs/instructions_quiz')
