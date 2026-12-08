"""Section 03 figures. Run after analysis.py (reads tables/)."""
from seqlib import *
from matplotlib.ticker import FuncFormatter, MultipleLocator

rng = np.random.default_rng(5)
S, T, B = seqs()
HM, U, H, O = arrays(S)
SQ = pd.read_csv(f'{SEC}/tables/per_sequence.csv')
FIG = f'{SEC}/figs'
nz = cdiff(O, HM)
Uobs = U + nz  # beams placed on the unwrapped axis next to the mean
lo_hi = lambda r: C['lo'] if r == RLO else C['hi']


def shade(ax, h):
    ch = np.r_[0, np.flatnonzero(np.diff(h)) + 1, len(h)]
    for a, b in zip(ch[:-1], ch[1:]):
        if h[a] == RHI:
            ax.axvspan(a - .5, b - .5, color=C['hi'], alpha=.13, lw=0, zorder=0)


# ------------------------------------------------------------------ 1. gallery
pick = {}
pick['fewest high-variance trials'] = int(SQ.frac_hi.idxmin())
pick['most high-variance trials'] = int(SQ.frac_hi.idxmax())
pick['most switches'] = int(SQ.n_switch.idxmax())
pick['largest range of the mean'] = int(SQ.range.idxmax())
pick['smallest range of the mean'] = int(SQ.range.idxmin())
med = SQ[(SQ.n_switch == 5)].copy(); med['dist'] = (med.frac_hi - .5).abs() + (med.range - SQ.range.median()).abs() / 400
pick['typical'] = int(med.dist.idxmin())
fig, axs = plt.subplots(3, 2, figsize=(FULL_W, 6.6), sharex=True)
for ax, (lab, k) in zip(axs.ravel(), pick.items()):
    shade(ax, H[k])
    ax.plot(np.arange(NT), Uobs[k], 'o', ms=2.2, color=C['obs'], mew=0, rasterized=True, label='beam (obs)')
    ax.plot(np.arange(NT), U[k], '-', lw=1.3, color=C['hmean'], label='generative mean')
    lo_, hi_ = Uobs[k].min(), Uobs[k].max(); pad = 15
    ax.set_ylim(lo_ - pad, hi_ + pad)
    span = hi_ - lo_
    ax.yaxis.set_major_locator(MultipleLocator(90 if span < 330 else 180))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(round(v)) % 360}'))
    for w in np.arange(-720, 1081, 360):
        if lo_ - pad < w < hi_ + pad:
            ax.axhline(w, color=C['grey'], lw=.6, ls=':', zorder=1)
    r = SQ.loc[k]
    ax.set_title(f'{lab[0].upper() + lab[1:]}\n', fontsize=8)
    ax.text(0, 1.02, f'seq {k} · {r.frac_hi:.0%} high · {int(r.n_switch)} switches · range {int(r.range)}°',
            transform=ax.transAxes, fontsize=6.8, va='bottom', ha='left', color=C['ink2'])
for ax in axs[:, 0]: ax.set_ylabel('angle (deg)')
for ax in axs[-1]: ax.set_xlabel('trial')
h1 = axs[0, 0].get_legend_handles_labels()
from matplotlib.patches import Patch
fig.legend(h1[0] + [Patch(color=C['hi'], alpha=.25)], h1[1] + ['high-variance regime (SD 30)'], loc='lower center',
           ncol=3, bbox_to_anchor=(.5, 1.0))
save(fig, f'{FIG}/fig03_1_sequence_gallery')

# ------------------------------------------------------------------ 2. mean walk
d = np.diff(U, axis=1).ravel()
fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 4.6))
ax = axs[0, 0]
bins = np.arange(-60.5, 61, 3)
ax.hist(d, bins=bins, color=C['hmean'], alpha=.75, label=f'realised\n(n = {d.size:,})')
x = np.linspace(-60, 60, 400)
ax.plot(x, d.size * 3 * stats.norm.pdf(x, 0, 15), color=C['ink'], lw=1, label='N(0, 15²)')
ax.set_xlabel('step of the mean, hmean[t] − hmean[t−1] (deg)'); ax.set_ylabel('count per 3° bin')
ax.set_title('Steps are Gaussian, SD 15.0'); ax.legend(loc='upper left', fontsize=6.5, handlelength=1.2); panel_label(ax, 'a')
ax = axs[0, 1]
Dd = np.diff(U, axis=1)
def acf(X, L):
    X = X - X.mean(); v = (X ** 2).mean()
    return np.array([(X[:, :-l] * X[:, l:]).mean() / v for l in L])
L = np.arange(1, 11)
se = 1 / np.sqrt(Dd[:, :-1].size)
ax.axhspan(-2 * se, 2 * se, color=C['light'], alpha=.6, lw=0, label='±2 s.e. (independence)')
ax.plot(L - .1, acf(Dd.astype(float), L), 'o-', color=C['hmean'], ms=3, lw=1, label='step')
ax.plot(L + .1, acf(np.abs(Dd).astype(float), L), 's-', color=C['grey'], ms=3, lw=1, label='|step|')
ax.set_ylim(-.06, .06); ax.set_xlabel('lag (trials)'); ax.set_ylabel('autocorrelation')
ax.set_title('Steps are independent'); ax.legend(fontsize=6.8, ncol=3, loc='upper center'); panel_label(ax, 'b')
ax = axs[1, 0]
M = pd.read_csv(f'{SEC}/tables/msd_vs_lag.csv')
ax.fill_between(M.lag, M.sim_lo, M.sim_hi, color=C['light'], lw=0, label='95% band, simulated 100-seq sets')
ax.plot(M.lag, M.theory, color=C['ink'], lw=1, ls='--', label='15²·lag')
ax.plot(M.lag, M.msd, color=C['hmean'], lw=1.4, label='realised (unwrapped mean)')
ax.set_xlabel('lag (trials)'); ax.set_ylabel('mean squared displacement (deg²)')
ax.set_title('Diffusion matches 15²·lag'); ax.legend(fontsize=6.8, loc='upper left'); panel_label(ax, 'c')
ax = axs[1, 1]
rs = np.concatenate([(lambda u: u.max(1) - u.min(1))(sim_walk(100, rng)) for _ in range(200)])
b2 = np.arange(80, 541, 20)
ax.hist(SQ.range, bins=b2, color=C['hmean'], alpha=.75, label='realised (100 seqs)')
hs, _ = np.histogram(rs, b2)
ax.step(b2[:-1], hs / 200, where='post', color=C['ink'], lw=1, label='simulated walk')
ax.axvline(360, color=C['grey'], ls=':', lw=.8); ax.text(365, ax.get_ylim()[1] * .9, 'full circle', fontsize=6.8, color=C['ink2'])
ax.set_xlabel('range covered by the mean in a block, max − min (deg)'); ax.set_ylabel('sequences')
ax.set_title('How far the mean travels'); ax.legend(fontsize=6.5, loc='upper right', bbox_to_anchor=(1.0, .8)); panel_label(ax, 'd')
save(fig, f'{FIG}/fig03_2_mean_walk')

# ------------------------------------------------------------------ 3. variance regime process
RT = pd.read_csv(f'{SEC}/tables/runs.csv'); hz = pd.read_csv(f'{SEC}/tables/hazard.csv')
simA = sim_regimes(5000, rng); simG = sim_regimes(5000, rng, lmin=1, lmax=None)
def complete_runs(Hx):
    out = []
    for h in Hx:
        out += [L for (_, L, f, l) in runs_of(h) if not l]
    return np.array(out)
cA, cG = complete_runs(simA), complete_runs(simG)
comp = RT[~RT['last']].len.values
fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 4.6))
ax = axs[0, 0]
bb = np.arange(.5, 61.5, 1)
ax.hist(comp, bins=bb, color=C['grey'], alpha=.8, label=f'realised complete runs (n = {len(comp)})')
for arr, col, ls, lab in [(cA, C['ink'], '-', 'min 5, hazard 1/16, forced at 40'), (cG, C['alt'], '--', 'textbook geometric(1/16)')]:
    hh, _ = np.histogram(arr, bb)
    ax.step(bb[:-1] + .5, hh / len(arr) * len(comp), where='mid', color=col, lw=.9, ls=ls, label=lab)
ax.set_xlim(0, 50); ax.set_xlabel('run length (trials)'); ax.set_ylabel('runs')
ax.set_title('Run lengths: 5–40 with a spike at 40'); ax.legend(fontsize=6.5, loc='center right', bbox_to_anchor=(.97, .6)); panel_label(ax, 'a')
ax = axs[0, 1]
ok = hz.at_risk > 0
lo_ci, hi_ci = [], []
for e, n in zip(hz.events, hz.at_risk):
    ci = stats.binomtest(int(e), int(n)).proportion_ci(); lo_ci.append(ci.low); hi_ci.append(ci.high)
ax.vlines(hz.age, lo_ci, hi_ci, color=C['grey'], lw=.7)
ax.plot(hz.age, hz.hazard, 'o', color=C['ink'], ms=2.8, label='realised (last runs censored)')
ax.step(hz.age, hz.hazA, where='mid', color=C['ink'], lw=.9, alpha=.6, label='constrained process')
ax.axhline(1 / 16, color=C['alt'], ls='--', lw=.9, label='flat 1/16')
ax.set_yscale('symlog', linthresh=.1); ax.set_ylim(-.005, 1.3)
ax.set_yticks([0, .05, .1, .5, 1]); ax.set_yticklabels(['0', '0.05', '0.1', '0.5', '1'])
ax.set_xlabel('age of the current run (trials)'); ax.set_ylabel('P(switch after this trial | age)')
ax.set_title('Hazard: 0, then 1/16, then 1'); ax.legend(fontsize=6.5, loc='upper left'); panel_label(ax, 'b')
ax = axs[1, 0]
nsw = SQ.n_switch.values
bsw = np.arange(-.5, 15.5, 1)
ax.hist(nsw, bins=bsw, color=C['grey'], alpha=.8, label='realised (100 seqs)')
for Hx, col, ls, lab in [(simA, C['ink'], '-', 'constrained'), (simG, C['alt'], '--', 'textbook')]:
    sx = (np.diff(Hx, axis=1) != 0).sum(1); hh, _ = np.histogram(sx, bsw)
    ax.step(bsw[:-1] + .5, hh / len(sx) * 100, where='mid', color=col, ls=ls, lw=.9, label=lab)
ax.set_xticks(range(0, 16, 2)); ax.set_xlabel('variance switches per block'); ax.set_ylabel('sequences'); ax.set_title('Switches per block')
ax.legend(fontsize=6.5); panel_label(ax, 'c')
ax = axs[1, 1]
P = pd.read_csv(f'{SEC}/tables/per_participant_stimulus.csv')
jit = lambda n: rng.uniform(-.18, .18, n)
ax.scatter(SQ.frac_hi, 1 + jit(100), s=9, color=C['hi'], alpha=.55, lw=0, label='per sequence (n = 100)')
ax.scatter(P.frac_hi, 0 + jit(30), s=11, color=C['hi'], lw=0, label='per participant, mean of their 15 (n = 30)')
ax.axvline(.5, color=C['grey'], ls=':', lw=.8)
ax.set_yticks([0, 1]); ax.set_yticklabels(['participants', 'sequences']); ax.set_ylim(-.5, 1.5); ax.set_xlim(0, 1)
ax.set_xlabel('fraction of trials in the high-variance regime')
ax.set_title('Exposure to high variance'); panel_label(ax, 'd')
save(fig, f'{FIG}/fig03_3_variance_process')

# ------------------------------------------------------------------ 4. noise and increments
inc = cdiff(O[:, 1:], O[:, :-1]); same = H[:, 1:] == H[:, :-1]
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.5))
ax = axs[0]
bn = np.arange(-120, 121, 4)
for r in (RLO, RHI):
    x = nz[H == r]
    ax.hist(x, bins=bn, histtype='step', color=lo_hi(r), lw=1.1, label=f'SD {int(r)} (n = {x.size:,})')
    xx = np.linspace(-120, 120, 400); ax.plot(xx, x.size * 4 * stats.norm.pdf(xx, 0, r), color=lo_hi(r), lw=.7, ls='--')
ax.hist(nz.ravel(), bins=bn, color=C['light'], alpha=.7, label='pooled mixture', zorder=0)
ax.set_yscale('log'); ax.set_ylim(.7, 3000)
ax.set_xlabel('beam noise, obs − hmean (deg)'); ax.set_ylabel('count per 4° bin'); ax.set_title('Observation noise')
ax.legend(fontsize=6.3, loc='upper left'); panel_label(ax, 'a')
ax = axs[1]
bi = np.arange(-180, 181, 6)
for r in (RLO, RHI):
    x = inc[same & (H[:, 1:] == r)]
    th = np.sqrt(Q ** 2 + 2 * r ** 2)
    ax.hist(x, bins=bi, histtype='step', color=lo_hi(r), lw=1.1, density=True, label=f'{"low" if r == RLO else "high"}: SD {x.std():.1f} (theory {th:.1f})')
    xx = np.linspace(-180, 180, 400); ax.plot(xx, stats.norm.pdf(xx, 0, th), color=lo_hi(r), lw=.7, ls='--')
ax.set_xlabel('beam-to-beam change, obs[t] − obs[t−1] (deg)'); ax.set_ylabel('density'); ax.set_title('What the observer sees')
ax.legend(fontsize=6.3, loc='upper left'); ax.set_ylim(0, .028); panel_label(ax, 'b')
ax = axs[2]
Rj = json.load(open(f'{SEC}/results.json')) if False else None
import json as _j
Rj = _j.load(open(f'{SEC}/results.json'))
for i, (nm, r) in enumerate([('lo', RLO), ('hi', RHI)]):
    ax.bar(np.array([1, 2]) + (i - .5) * .35, [Rj[f'inc_{nm}_acf1'], Rj[f'inc_{nm}_acf2']], width=.33, color=lo_hi(r),
           label=f'{"low" if r == RLO else "high"} regime')
    ax.plot([1 + (i - .5) * .35 - .16, 1 + (i - .5) * .35 + .16], [Rj[f'inc_{nm}_acf1_theory']] * 2, color=C['ink'], lw=1.2)
ax.plot([], [], color=C['ink'], lw=1.2, label='theory −r²/(q+2r²)')
ax.axhline(0, color=C['grey'], lw=.6)
ax.set_xticks([1, 2]); ax.set_xticklabels(['lag 1', 'lag 2']); ax.set_ylabel('autocorrelation of beam changes')
ax.set_xlim(.5, 3.0); ax.set_ylim(-.55, .1); ax.set_title('Changes anticorrelate'); ax.legend(fontsize=6.3, loc='lower right', handlelength=1.2); panel_label(ax, 'c')
save(fig, f'{FIG}/fig03_4_noise_increments')

# ------------------------------------------------------------------ 5. discriminability
DK = pd.read_csv(f'{SEC}/tables/discriminability_vs_window.csv')
AS = pd.read_csv(f'{SEC}/tables/trailing_window_PREDICTIVE_acc_vs_since_switch.csv', index_col=0)
fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.7))
ax = axs[0]
ax.plot(DK.k, DK.auc_theory, '-', color=C['ideal'], lw=1, label='AUC, theory (simulated)')
ax.plot(DK.k, DK.auc_llr, 'o', color=C['ideal'], ms=3.2, label='AUC, realised windows')
ax.plot(DK.k, DK.acc_theory, '-', color=C['ink'], lw=1, label='accuracy (LLR > 0), theory')
ax.plot(DK.k, DK.acc_llr0, 's', color=C['ink'], ms=3, label='accuracy, realised')
ax.axhline(.5, color=C['grey'], lw=.6, ls=':')
ax.set_xlabel('window: k beam-to-beam changes, all in one regime'); ax.set_ylabel('AUC / balanced accuracy')
ax.set_ylim(.45, 1.02); ax.set_title('Regime discriminability vs window'); ax.legend(fontsize=6.3, loc='lower right'); panel_label(ax, 'a')
ax = axs[1]
cols = {1: '#9ec5f4', 3: '#3987e5', 5: C['ideal'], 10: '#1c5cab', 20: '#0d366b'}
for k in AS.columns:
    kk = int(k); s_ = AS[k].dropna()
    ax.plot(s_.index, s_.values, '-o', ms=2, lw=1, color=cols[kk], label=f'k = {kk}')
ax.axhline(.5, color=C['grey'], lw=.6, ls=':')
ax.set_xlabel('trials since switch (0 = first new-regime trial)'); ax.set_ylabel('P(correct call for trial t)')
ax.set_xlim(-.5, 30.5); ax.set_ylim(0, 1.02)
ax.set_title('Predictive window (ends at obs[t-1])'); ax.legend(fontsize=6.3, ncol=2, loc='lower right'); panel_label(ax, 'b')
save(fig, f'{FIG}/fig03_5_discriminability')

# ------------------------------------------------------------------ 6. heterogeneity
P = pd.read_csv(f'{SEC}/tables/per_participant_stimulus.csv')
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1.15, .8]))
ax = axs[0]
ax.scatter(SQ.frac_hi, SQ.kf_score, s=10, color=C['ideal'], alpha=.8, lw=0, label='realised oracle score')
oo = np.argsort(SQ.frac_hi.values)
ax.plot(SQ.frac_hi.values[oo], SQ.kf_ev.values[oo], color=C['ink'], lw=1, label='expected oracle score')
ax.legend(fontsize=6.3, loc='upper right')
ax.set_xlabel('fraction high-variance trials'); ax.set_ylabel('oracle block score (points)')
ax.set_title('Sequence difficulty'); panel_label(ax, 'a')
ax = axs[1]
o = np.argsort(P.kf_ev.values)
ax.plot(np.arange(30), P.kf_ev.values[o], 'o', color=C['human'], ms=3)
# reference: random 15 of the 100 sequences
draws = np.array([SQ.kf_ev.values[rng.choice(100, 15, replace=False)].mean() for _ in range(4000)])
lo_, hi_ = np.percentile(draws, [2.5, 97.5])
ax.axhspan(lo_, hi_, color=C['light'], alpha=.6, lw=0, label='95% range, random 15 of 100')
ax.axhline(SQ.kf_ev.mean(), color=C['grey'], lw=.7, ls=':')
ax.set_xlabel('participant (sorted)'); ax.set_ylabel('mean oracle expected score (points)')
ax.set_title('Difficulty each participant got'); ax.legend(fontsize=6.3, loc='upper left'); panel_label(ax, 'b')
ax = axs[2]
cnt = SQ.n_copies.value_counts().sort_index()
ax.bar(cnt.index, cnt.values, color=C['grey'], width=.8)
ax.yaxis.set_major_locator(MultipleLocator(5)); ax.set_xlabel('participants per sequence'); ax.set_ylabel('sequences'); ax.set_title('Sequence reuse'); panel_label(ax, 'c')
save(fig, f'{FIG}/fig03_6_heterogeneity')
print(pick)
