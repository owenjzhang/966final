"""Idea 8, descriptive: where does the paddle land when it moves?

Run from scratch/claude:  python3 -m lab.ideas.landing_describe

For every moved response (the paddle's location changed), with the fixed
constant_noise learner of the fold that held the block out:

  old     the paddle's location before the move
  ideal   the learner's ideal location for the next trial
  beam    where the beam just landed

Three fractions, each a regression slope through the origin within a group
(so that small denominators do not blow up):

  toward the beam   (landing - old) on (beam - old):    how far along the way from the old location to the beam
  learner's         (ideal - old)   on (beam - old):    the same for the learner's ideal location
  past the ideal    (landing - ideal) on (beam - ideal): 0 = lands on the ideal, 1 = lands on the beam,
                                                         negative = short of the ideal (on the far side from the beam)

and the scatter of the landing point around the ideal location.
"""

import numpy as np

from lab import fit, protocol

cd = protocol.circ_diff


def collect():
    d = protocol.data()
    rows = []
    for s in range(len(d.ids)):
        for f in range(protocol.N_FOLDS):
            ft = fit.take(fit.features(s, f), protocol.test_blocks(f))
            keep = ft["moved"] > 0
            rows.append(np.column_stack([
                np.full(keep.sum(), s),
                cd(ft["nxt"], ft["prev"])[keep],        # 1 landing - old
                cd(ft["beam"], ft["prev"])[keep],       # 2 beam - old
                cd(ft["ideal"], ft["prev"])[keep],      # 3 ideal - old
                cd(ft["nxt"], ft["ideal"])[keep],       # 4 landing - ideal
                cd(ft["beam"], ft["ideal"])[keep],      # 5 beam - ideal
                np.abs(ft["z"])[keep],                  # 6 |z|: size of the learner's surprise
                ft["caught"][keep],                     # 7
                ft["r"][keep],                          # 8
                ft["e"][keep],                          # 9
                ft["trial"][keep],                      # 10
                ft["moved_last_time"][keep],            # 11
            ]))
    return np.concatenate(rows)


def slope(y, x):
    return float((x * y).sum() / (x * x).sum())


def within_slope(y, x, subj):
    """Mean and standard error across participants of the per-participant slope (participants with 20+ responses)."""
    vals = [slope(y[subj == s], x[subj == s]) for s in np.unique(subj) if (subj == s).sum() >= 20]
    vals = np.array(vals)
    return vals.mean(), vals.std(ddof=1) / np.sqrt(vals.size), vals


def table(R, title, groups):
    print(f"\n{title}")
    print(f"  {'group':<34s} {'responses':>9s}  {'toward the beam':>16s} {'learner':>8s}  {'past the ideal':>16s}  "
          f"{'SD around ideal':>15s} {'median |miss of ideal|':>22s}")
    out = []
    for label, m in groups:
        r = R[m]
        tb, tb_se, _ = within_slope(r[:, 1], r[:, 2], r[:, 0])
        ln, _, _ = within_slope(r[:, 3], r[:, 2], r[:, 0])
        pi, pi_se, vals = within_slope(r[:, 4], r[:, 5], r[:, 0])
        sd = np.sqrt(np.mean(r[:, 4] ** 2))
        med = np.median(np.abs(r[:, 4]))
        print(f"  {label:<34s} {m.sum():9d}  {tb:9.2f} ± {tb_se:.2f} {ln:8.2f}  {pi:+9.2f} ± {pi_se:.2f}  {sd:15.1f} {med:22.1f}"
              f"   (past-the-ideal slope above 0 for {(vals > 0).sum()} of {vals.size})")
        out.append((label, int(m.sum()), tb, tb_se, ln, pi, pi_se, sd, med, int((vals > 0).sum()), int(vals.size)))
    return out


def main():
    R = collect()
    z, caught, r, e = R[:, 6], R[:, 7] > 0, R[:, 8], R[:, 9]
    first = R[:, 10] == 0
    print(f"moved responses on held-out blocks: {len(R)} (of {30 * 1485}); first response of a block: {first.sum()}")
    R = R[~first]
    z, caught, r, e = R[:, 6], R[:, 7] > 0, R[:, 8], R[:, 9]
    every = np.ones(len(R), bool)
    results = {}
    results["all"] = table(R, "All moved responses (first response of each block left out)", [("all", every)])
    results["outcome"] = table(R, "By outcome", [("beam caught", caught), ("beam missed", ~caught)])
    edges = [0, 0.5, 1, 1.5, 2, 3, 99]
    results["surprise"] = table(R, "By size of the learner's surprise, |beam - expected| / predicted spread",
                                [(f"|z| {a} to {b}" if b < 99 else f"|z| over {a}", (z >= a) & (z < b))
                                 for a, b in zip(edges[:-1], edges[1:])])
    results["surprise_outcome"] = table(
        R, "By surprise and outcome",
        [(f"{name}, |z| {a} to {b}" if b < 99 else f"{name}, |z| over {a}", m & (z >= a) & (z < b))
         for name, m in (("caught", caught), ("missed", ~caught)) for a, b in ((0, 1), (1, 2), (2, 99))])
    edges = [0, 10, 20, 30, 45, 60, 90, 181]
    results["error"] = table(R, "By size of the error (degrees from the old paddle location to the beam)",
                             [(f"{a} to {b} deg", (e >= a) & (e < b)) for a, b in zip(edges[:-1], edges[1:])])

    # Scatter shape: landing - ideal, in units of each participant's own SD of that quantity.
    print("\nShape of the scatter around the ideal location (each participant's own SD as the unit)")
    u = np.concatenate([R[R[:, 0] == s, 4] / R[R[:, 0] == s, 4].std() for s in np.unique(R[:, 0])])
    for k, normal in ((1, 0.3173), (2, 0.0455), (3, 0.0027), (4, 0.00006)):
        print(f"  beyond {k} SD: {np.mean(np.abs(u) > k):.4f}   (bell curve: {normal:.4f})")
    print(f"  excess kurtosis {np.mean(u ** 4) / np.mean(u ** 2) ** 2 - 3:.1f}")
    # Does the size of the scatter grow with the distance the move covers?
    dist = np.abs(R[:, 3])
    print("\nScatter around the ideal location, by how far the ideal location is from the old paddle location")
    for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 181)):
        m = (dist >= a) & (dist < b)
        print(f"  {a:3d} to {b:3d} deg: {m.sum():6d} responses, SD {np.sqrt(np.mean(R[m, 4] ** 2)):5.1f}, "
              f"median |landing - ideal| {np.median(np.abs(R[m, 4])):5.1f}")
    # Landing exactly on (or within a degree of) the beam, or on the ideal?
    to_beam = np.abs(protocol.circ_diff(R[:, 1], R[:, 2]))
    print(f"\nlanding within 2 deg of the beam: {np.mean(to_beam < 2):.3f}; within 5: {np.mean(to_beam < 5):.3f}; "
          f"within 2 deg of the ideal: {np.mean(np.abs(R[:, 4]) < 2):.3f}; within 5: {np.mean(np.abs(R[:, 4]) < 5):.3f}")
    np.save(protocol.CACHE / "landing_rows.npy", R)
    return results


if __name__ == "__main__":
    main()
