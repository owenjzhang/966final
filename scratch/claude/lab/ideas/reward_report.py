"""Print every number used in lab/results/ideas_1_2_4.md from the saved fits.

Run from scratch/claude:  python3 -m lab.ideas.reward_report
"""

import numpy as np

from lab import exact, protocol
from lab.ideas.reward_lib import FITS

B = protocol.baselines()
D = protocol.data()
WIDE_SHARE = (D.width > 90).mean(axis=(1, 2))                 # per participant
BOTH = (WIDE_SHARE > 0.05) & (WIDE_SHARE < 0.95)              # used each paddle on at least 5% of trials


def load(label):
    z = np.load(FITS / f"{label}.npz")
    return z["loss"], z["theta"], list(z["names"])


def line(label, against, n_extra_fixed=1):
    loss, theta, names = load(label)
    n = len(names) + n_extra_fixed
    c = protocol.compare(loss, B[against]) if isinstance(against, str) else protocol.compare(loss, against)
    print(f"  {label:<26s} {n:>2d}  {loss.mean():.4f} ± {loss.std(ddof=1) / np.sqrt(30):.4f}   "
          f"{c['mean']:+.4f} ± {c['se']:.4f}   {c['better']:>2d}/{c['worse']:<2d}  wilcoxon p={c['wilcoxon_p']:.3f}  t p={c['t_p']:.3f}")
    return loss


def pair(a, b, text):
    c = protocol.compare(load(a)[0], load(b)[0])
    print(f"  {text}: {c['mean']:+.4f} ± {c['se']:.4f} ({c['better']}/{c['worse']}, wilcoxon p={c['wilcoxon_p']:.3f})")


def weights(label, which, mask=None, scale=1.0):
    loss, theta, names = load(label)
    per = np.median(theta, axis=1)                             # [subject, parameter]: median over folds
    for name in which:
        v = per[:, names.index(name)] * scale
        v = v if mask is None else v[mask]
        fold_sd = np.std(theta[:, :, names.index(name)], axis=1, ddof=1)
        fold_sd = fold_sd if mask is None else fold_sd[mask]
        hit = (np.abs(theta[:, :, names.index(name)]) > 0.999 * np.abs(theta[:, :, names.index(name)]).max()).sum()
        print(f"    {label} {name}: median {np.median(v):+.2f} (quartiles {np.quantile(v, .25):+.2f} to {np.quantile(v, .75):+.2f}); "
              f"positive for {(v > 1e-6).sum()}, negative for {(v < -1e-6).sum()}, zero for {(np.abs(v) <= 1e-6).sum()} of {v.size}; "
              f"SD across a participant's folds {np.median(fold_sd):.2f}; folds at the largest value seen {hit}")
    return per, names


print("=== How the three variables relate (fixed constant_noise learner, all scored responses)")
q = exact.cached()
s_idx = np.arange(30)[:, None, None]
fold_of_block = np.arange(15) % 5
rec = protocol.points_received()[:, :, :99]
exp = q["expected_points"][s_idx, fold_of_block[None, :, None], np.arange(15)[None, :, None], np.arange(99)[None, None, :]]
rpe = rec - exp
caught = D.hit[:, :, :99] == 1
wide = D.width[:, :, :99] > 90
print(f"  trials: narrow catch {np.mean(caught & ~wide):.1%}, wide catch {np.mean(caught & wide):.1%}, miss {np.mean(~caught):.1%}")
print(f"  participants who used each paddle on at least 5% of trials: {BOTH.sum()}; on 20-80%: {((WIDE_SHARE > .2) & (WIDE_SHARE < .8)).sum()}")
print(f"  reward prediction error: positive on {np.mean(rpe[caught] > 0):.1%} of catches, negative on {np.mean(rpe[~caught] < 0):.1%} of misses")
print(f"  correlation of reward prediction error with caught/missed: {np.corrcoef(rpe.ravel(), caught.ravel())[0, 1]:.3f}; with points received: {np.corrcoef(rpe.ravel(), rec.ravel())[0, 1]:.3f}")
for name, m in (("narrow catch", caught & ~wide), ("wide catch", caught & wide), ("miss", ~caught)):
    print(f"  {name}: expected points mean {exp[m].mean():+.2f}, SD {exp[m].std():.2f}; reward prediction error mean {rpe[m].mean():+.2f}, SD {rpe[m].std():.2f}")
tot = rpe.var()
within = sum(rpe[m].var() * m.mean() for m in (caught & ~wide, caught & wide, ~caught))
print(f"  share of the reward prediction error's variance that is within a kind of trial: {within / tot:.1%}")
e = np.abs(protocol.circ_diff(D.obs, D.paddle))[:, :, :99]
r = e / (D.width[:, :, :99] / 2)
print(f"  among catches, correlation of expected points with relative error r: {np.corrcoef(exp[caught], r[caught])[0, 1]:+.3f}; with wide paddle: {np.corrcoef(exp[caught], wide[caught])[0, 1]:+.3f}")

print("\n=== Idea 1, chance of moving (learner fixed; change is from `position`, 3.4295)")
line("m1a_points_added", "position")
line("m1b_points_replace", "position")
pair("m1b_points_replace", "m1a_points_added", "points in place of the split, minus the free version")
weights("m1a_points_added", ["points"], BOTH)
weights("m1b_points_replace", ["points", "const"])
print("  without position terms (change is from `paper`, 3.4854):")
for lab in ("m1c_size", "m1c_size_outcome", "m1c_size_points", "m1c_size_free"):
    line(lab, "paper")
pair("m1c_size_points", "m1c_size_outcome", "error size + points, minus error size + caught/missed")
pair("m1c_size_free", "m1c_size_outcome", "error size + free shifts, minus error size + caught/missed")
pair("m1c_size_free", "m1c_size_points", "error size + free shifts, minus error size + points")
weights("m1c_size_free", ["miss", "wide_catch"], BOTH)

print("\n=== Idea 1, evidence (noise SD refitted; change is from `position_refit`, 3.4294, or `paper_refit`, 3.4853)")
for resp, base in (("position", "position_refit"), ("paper", "paper_refit")):
    print(f"  response formula: {resp}")
    for lab in ("e1_binary", "e1_points", "e1_free", "e1_free3"):
        line(f"{lab}_{resp}", base, 0)
    pair(f"e1_points_{resp}", f"e1_binary_{resp}", "points rule minus miss-only rule")
    pair(f"e1_free_{resp}", f"e1_points_{resp}", "free (2) minus points rule")
    pair(f"e1_free3_{resp}", f"e1_points_{resp}", "free (3) minus points rule")
    pair(f"e1_free3_{resp}", f"e1_free_{resp}", "free (3) minus free (2)")
    weights(f"e1_points_{resp}", ["k_points"])
    per, names = weights(f"e1_free_{resp}", ["k_miss", "k_wide_catch"], BOTH)
    km, kw = per[BOTH, names.index("k_miss")], per[BOTH, names.index("k_wide_catch")]
    between = ((kw > np.minimum(0, km)) & (kw < np.maximum(0, km)))
    print(f"    wide catch's log multiplier lies between a narrow catch's (0) and a miss's for {between.sum()} of {BOTH.sum()} two-paddle participants; "
          f"below both for {((kw < 0) & (kw < km)).sum()}, above both for {((kw > 0) & (kw > km)).sum()}")
    print(f"    median multipliers: miss {np.exp(np.median(km)):.2f}, wide catch {np.exp(np.median(kw)):.2f} (narrow catch = 1)")
    weights(f"e1_free3_{resp}", ["k_miss_narrow", "k_miss_wide", "k_wide_catch"], BOTH)

print("\n=== Idea 2, chance of moving (change is from `position`)")
for lab in ("m2a_rpe_added", "m2a_rpe_capped", "m2a_expected_added", "m2a_points_expected", "m2b_rpe_replace", "m2b_rpe_only"):
    line(lab, "position")
pair("m2a_rpe_added", "m1a_points_added", "plus reward prediction error, minus plus points")
pair("m2a_points_expected", "m2a_rpe_added", "free weights on received and expected, minus the single weight")
pair("m2b_rpe_replace", "m1b_points_replace", "prediction error in place of the split, minus points in place of the split")
weights("m2a_rpe_added", ["rpe"])
weights("m2a_expected_added", ["expected"])
weights("m2a_points_expected", ["points", "expected"], BOTH)
weights("m2b_rpe_replace", ["rpe"])
print("  without position terms (change is from `paper`):")
line("m2c_size_rpe", "paper")
pair("m2c_size_rpe", "m1c_size_outcome", "error size + prediction error, minus error size + caught/missed")
pair("m2c_size_rpe", "m1c_size_points", "error size + prediction error, minus error size + points")

print("\n=== Idea 2, evidence")
for resp, base in (("position", "position_refit"), ("paper", "paper_refit")):
    print(f"  response formula: {resp}")
    for lab in ("e2_rpe", "e2_rpe_miss", "e2_expected"):
        line(f"{lab}_{resp}", base, 0)
    pair(f"e2_rpe_{resp}", f"e1_binary_{resp}", "prediction-error rule minus miss-only rule")
    pair(f"e2_rpe_miss_{resp}", f"e1_binary_{resp}", "miss + prediction error, minus miss only")
    pair(f"e2_rpe_miss_{resp}", f"e1_free3_{resp}", "miss + prediction error, minus free (3) kinds")
    weights(f"e2_rpe_{resp}", ["k_rpe"])
    weights(f"e2_rpe_miss_{resp}", ["k_miss", "k_rpe"])
    weights(f"e2_expected_{resp}", ["k_expected"])

print("\n=== Idea 4, chance of moving (change is from `position`)")
line("m4a_gain_loss_added", "position")
line("m4b_gain_loss_replace", "position")
pair("m4a_gain_loss_added", "m2a_rpe_added", "separate weights minus one weight, added to the best formula")
pair("m4b_gain_loss_replace", "m2b_rpe_replace", "separate weights minus one weight, in place of the split")
pair("m4b_gain_loss_replace", "m1a_points_added", "separate weights in place of the split, minus best formula + points")
weights("m4a_gain_loss_added", ["gain", "loss"])
per, names = weights("m4b_gain_loss_replace", ["gain", "loss", "const"])
g, l = per[:, names.index("gain")], per[:, names.index("loss")]
print(f"    |loss weight| exceeds |gain weight| for {(np.abs(l) > np.abs(g)).sum()} of 30; loss weight positive and gain weight negative for {((l > 0) & (g < 0)).sum()}")
print("  without position terms (change is from `paper`):")
line("m4c_size_gain_loss", "paper")
pair("m4c_size_gain_loss", "m2c_size_rpe", "separate weights minus one weight")
weights("m4c_size_gain_loss", ["gain", "loss"])

print("\n=== Idea 4, evidence")
for resp, base in (("position", "position_refit"), ("paper", "paper_refit")):
    print(f"  response formula: {resp}")
    line(f"e4_gain_loss_{resp}", base, 0)
    pair(f"e4_gain_loss_{resp}", f"e2_rpe_{resp}", "separate weights minus one weight")
    pair(f"e4_gain_loss_{resp}", f"e1_free3_{resp}", "separate weights minus free (3) kinds")
    per, names = weights(f"e4_gain_loss_{resp}", ["k_gain", "k_loss"])
    g, l = per[:, names.index("k_gain")], per[:, names.index("k_loss")]
    print(f"    worse-than-expected raises evidence (k_loss > 0) for {(l > 0).sum()} of 30; better-than-expected lowers it (k_gain < 0) for {(g < 0).sum()}; "
          f"k_loss > |k_gain| for {(l > np.abs(g)).sum()}")
    z = np.load(FITS / f"e4_gain_loss_{resp}.npz")
    print(f"    noise SD: median {np.exp(np.median(np.median(z['theta'][:, :, 0], axis=1))):.1f}")

print("\n=== Prediction error on top of free kinds (response: current best formula; change is from `position_refit`)")
for lab in ("e1_free3_position", "e2_rpe_free3_position", "e4_gain_loss_free3_position"):
    line(lab, "position_refit", 0)
pair("e2_rpe_free3_position", "e1_free3_position", "kinds + prediction error, minus kinds alone")
pair("e4_gain_loss_free3_position", "e1_free3_position", "kinds + separate gain and loss weights, minus kinds alone")
pair("e4_gain_loss_position", "e1_free3_position", "gain and loss weights alone, minus kinds alone")
weights("e2_rpe_free3_position", ["k_rpe"])
weights("e4_gain_loss_free3_position", ["k_gain", "k_loss"])
print("\n=== Engine cross-check of the bell-curve learner (run reward_check.py first)")
for lab in ("e1_free_position", "e1_points_position"):
    eng = np.load(FITS / f"{lab}_engine_loss.npy"); bell = load(lab)[0]
    print(f"  {lab}: bell-curve {bell.mean():.5f}, engine {eng.mean():.5f}, largest participant gap {np.abs(eng - bell).max():.5f}")
print("\n=== Run times (seconds, 2 processes)")
import glob
for f in sorted(glob.glob(str(FITS / "*.npz"))):
    z = np.load(f); print(f"  {f.split('/')[-1][:-4]:<32s} {float(z['seconds']):6.0f}")
