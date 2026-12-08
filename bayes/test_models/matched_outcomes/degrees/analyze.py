"""Estimate matched boundary contrasts using factual paddle movements in degrees."""

import os

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg.blas import dgemm

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
sys.path.insert(0, str(BAYES))
from core.engine import circ_diff

ENVS = ("random-walk-env", "change-point-env")
TARGETS = ("first", "second", "step", "change")
DRAWS = 6000


def make_pairs(env):
    """Build a reusable max-bandwidth table. Trial and block indices are zero-based."""
    datadir = BAYES.parent / "data" / env
    with (datadir / "subjects.csv").open() as roster:
        ids = [r["sub_id"] for r in csv.DictReader(roster)]
    sequences = {}
    seen, trials = set(), defaultdict(list)
    for i, sid in enumerate(ids):
        for b in range(15):
            (file,) = (datadir / f"sub-{sid}").glob(f"*_block-{b + 1}.json")
            r = json.loads(file.read_text())
            assert (
                r["trialIdx"] == list(range(100))
                and r["subjectId"] == sid
                and r["blockIdx"] == b
            )
            beam, paddle, width_raw = [
                np.asarray(r[k], float) for k in ("obs", "betloc", "betwid")
            ]
            assert np.isfinite([beam, paddle, width_raw]).all()
            width = np.rint(width_raw).astype(int)
            assert np.allclose(width, width_raw, atol=1e-10, rtol=0) and set(width) <= {
                60,
                120,
            }
            # Use full exact beam vectors as keys. Digest in exported data identifies the same stimulus.
            key = tuple(beam)
            if key not in sequences:
                sequences[key] = len(sequences)
            seq = sequences[key]
            assert (seq, i) not in seen
            seen.add((seq, i))
            error = circ_diff(beam, paddle)
            margin = abs(error) - width / 2
            assert (
                r["score"]
                == 110 + np.where(margin <= 0, np.where(width == 60, 10, 5), -10).sum()
            )
            for t in np.flatnonzero((abs(margin[:-2]) <= 8) & (margin[:-2] != 0)):
                side = int(np.sign(error[t]))
                dist = lambda a, b: float(side * circ_diff(paddle[a], paddle[b]))
                first, second, step = dist(t + 1, t), dist(t + 2, t), dist(t + 2, t + 1)
                trials[(seq, t, width[t], side)].append(
                    dict(
                        person=i,
                        block=b,
                        margin=margin[t],
                        first=first,
                        second=second,
                        step=step,
                        change=second - first,
                        paddle=paddle[t],
                        angle1=paddle[t + 1],
                        angle2=paddle[t + 2],
                        beam=beam[t],
                    )
                )
    digests = {
        seq: hashlib.sha256(np.asarray(key, dtype="<f8").tobytes()).hexdigest()
        for key, seq in sequences.items()
    }
    rows = []
    for (seq, t, width, side), obs in trials.items():
        for miss in (o for o in obs if o["margin"] > 0):
            for catch in (o for o in obs if o["margin"] < 0):
                assert (
                    miss["person"] != catch["person"] and miss["beam"] == catch["beam"]
                )
                row = dict(
                    seq=seq,
                    stimulus_sha256=digests[seq],
                    trial=t,
                    width=width,
                    side=side,
                    beam=miss["beam"],
                )
                for name, p in (("m", miss), ("c", catch)):
                    row.update({name + "_" + k: v for k, v in p.items() if k != "beam"})
                    row[name + "_id"] = ids[p["person"]]
                rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["seq", "trial", "width", "side", "m_person", "c_person"]
    ).reset_index(drop=True), (len(ids), len(sequences))


def sample(pairs, bandwidth):
    return pairs[(pairs.m_margin <= bandwidth) & (pairs.c_margin >= -bandwidth)].copy()


def design(data, spec):
    a, b = data.m_margin.to_numpy(), -data.c_margin.to_numpy()
    x = [np.ones(len(a))]
    if spec != "raw":
        x.extend([a + b] if spec == "common slope" else [a, b])
    if spec == "person effects":
        person = np.eye(30)
        x.extend((person[data.m_person] - person[data.c_person]).T[1:])
    return np.column_stack(x)


def boot_multiplicities(counts, seed):
    rng = np.random.default_rng(seed)
    return [rng.multinomial(n, np.full(n, 1 / n), size=DRAWS) for n in counts]


def fit(data, spec, mult, weighting="stratum", targets=TARGETS):
    if weighting == "pair":
        w = np.ones(len(data))
    else:
        keys = (
            ["seq", "trial"]
            if weighting == "trial"
            else ["seq", "trial", "width", "side"]
        )
        w = 1 / data.groupby(keys).seq.transform("size").to_numpy()
    X = design(data, spec)
    Y = np.stack([data["m_" + k] - data["c_" + k] for k in targets], axis=1)
    beta = np.linalg.lstsq(
        X * np.sqrt(w[:, None]), Y * np.sqrt(w[:, None]), rcond=None
    )[0]
    m, c, s = [data[k].to_numpy() for k in ("m_person", "c_person", "seq")]
    # Multiplying row weights by per-pair cross-products makes one small linear
    # system per replicate. It also avoids chained large strided matrix products.
    upper = np.triu_indices(X.shape[1])
    products = np.column_stack(
        (
            X[:, upper[0]] * X[:, upper[1]],
            (X[:, :, None] * Y[:, None, :]).reshape(len(X), -1),
        )
    )
    estimates = []
    eye = np.eye(X.shape[1])[0]
    for start in range(0, DRAWS, 100):
        p, q = (v[start : start + 100] for v in mult)
        wt = p[:, m] * p[:, c] * q[:, s] * w[None, :]
        stats = dgemm(1.0, wt, products)
        cross = np.zeros((len(wt), X.shape[1], X.shape[1]))
        cross[:, upper[0], upper[1]] = cross[:, upper[1], upper[0]] = stats[
            :, : len(upper[0])
        ]
        score = stats[:, len(upper[0]) :].reshape(len(wt), X.shape[1], Y.shape[1])
        # Resampled person-effect columns can be absent. Solve in the identified
        # subspace, and verify that every replicate identifies the jump.
        val, vec = np.linalg.eigh(cross)
        keep = val > val[:, -1:] * 1e-12
        inverse = np.divide(1.0, val, out=np.zeros_like(val), where=keep)
        jump_row = np.einsum("bi,bi,bji->bj", vec[:, 0, :], inverse, vec)
        assert np.allclose(np.einsum("bi,bij->bj", jump_row, cross), eye, atol=1e-7)
        jumps = np.einsum("bi,bij->bj", jump_row, score)
        if start == 0:
            # Verify direct least squares on resampled data, including singular
            # person columns, independently of the cross-product calculation.
            for i in range(10):
                z = np.sqrt(wt[i, :, None])
                direct = np.linalg.lstsq(z * X, z * Y, rcond=1e-12)[0][0]
                assert np.allclose(jumps[i], direct, atol=1e-7)
        estimates.extend(jumps)
    assert np.isfinite(estimates).all()
    lo, hi = np.percentile(estimates, [2.5, 97.5], axis=0)
    return {
        k: dict(
            estimate=float(beta[0, j]),
            ci=[float(lo[j]), float(hi[j])],
            margin_coefficients=beta[1 : min(len(beta), 3), j].tolist(),
        )
        for j, k in enumerate(targets)
    }


def sample_audit(d, counts):
    records = pd.concat(
        [
            d[
                [prefix + "_" + k for k in ("person", "block", "margin", *TARGETS)]
                + ["seq", "trial", "width"]
            ].rename(columns=lambda k: k.removeprefix(prefix + "_"))
            for prefix in ("m", "c")
        ]
    ).drop_duplicates()
    weights = 1 / d.groupby(["seq", "trial", "width", "side"]).seq.transform("size")
    subcounts = {role: len(set(d[role + "_person"])) for role in ("m", "c")}
    return dict(
        pairs=len(d),
        exact_strata=d.groupby(["seq", "trial", "width", "side"]).ngroups,
        sequence_trials=d.groupby(["seq", "trial"]).ngroups,
        sequences=d.seq.nunique(),
        persons=int(records.person.nunique()),
        persons_in_each_role=subcounts,
        all_persons=counts[0],
        all_sequences=counts[1],
        unique_actions=len(records),
        narrow_pairs=int((d.width == 60).sum()),
        wide_pairs=int((d.width == 120).sum()),
        max_pairs_per_stratum=int(
            d.groupby(["seq", "trial", "width", "side"]).size().max()
        ),
        closest_miss=float(d.m_margin.min()),
        closest_catch=float(-d.c_margin.max()),
        weighted_mean_start_gap=float(
            np.average(d.m_margin - d.c_margin, weights=weights)
        ),
        half_turns={
            k: int(np.isclose(abs(records[k]), 180, rtol=0, atol=1e-8).sum())
            for k in TARGETS[:3]
        },
        large_moves_over_150={
            k: int((abs(records[k]) > 150).sum()) for k in TARGETS[:3]
        },
        overshoots={
            k: int((records[k] > (records.width / 2 + records.margin)).sum())
            for k in ("first", "second")
        },
        nonadditive_records=int((abs(records.change - records.step) > 1e-8).sum()),
        nonadditive_pairs=int(
            (
                (abs(d.m_change - d.m_step) > 1e-8)
                | (abs(d.c_change - d.c_step) > 1e-8)
            ).sum()
        ),
    )


def validate(d):
    X = design(d, "adjusted")
    rng = np.random.default_rng(492)
    bases = dict(
        zip(
            d.groupby(["seq", "trial", "width", "side"]).groups,
            rng.normal(6, 18, len(d.groupby(["seq", "trial", "width", "side"]))),
        )
    )
    alpha = np.array([bases[k] for k in zip(d.seq, d.trial, d.width, d.side)])
    errors = []
    for jump in (0.0, 4.5):
        ym = alpha + jump + 1.25 * d.m_margin
        yc = alpha - 0.7 * d.c_margin
        truth = [jump, 1.25, -0.7]
        # Margin cutoff reflected within pair: beta_m is slope on distance outside;
        # beta_c is slope on signed catch margin in the original response.
        errors.append(np.max(abs(np.linalg.lstsq(X, ym - yc, rcond=None)[0] - truth)))
    assert max(errors) < 1e-10
    assert np.array_equal(
        circ_diff(np.array([2, 357, 180]), np.array([358, 2, 0])), [4, -5, -180]
    )
    assert np.allclose(
        circ_diff(d.c_paddle, d.m_paddle) * d.side, d.m_margin - d.c_margin
    )
    # Assess unbiasedness with noise shared across pairs on the actual geometry.
    # Synthetic response = stratum baseline + person + action noise + edge
    # slopes + miss*(jump + trajectory-specific deviation).
    weights = (
        1
        / d.groupby(["seq", "trial", "width", "side"]).seq.transform("size").to_numpy()
    )
    A = np.linalg.solve(X.T @ (weights[:, None] * X), X.T * weights)
    m, c = [d[k].to_numpy() for k in ("m_person", "c_person")]
    ac = [
        (d[p + "_person"].to_numpy() * 15 + d[p + "_block"].to_numpy()) * 100
        + d.trial.to_numpy()
        for p in ("m", "c")
    ]
    _, rev = np.unique(np.concatenate(ac), return_inverse=True)
    mid, cid = np.split(rev, 2)
    rng = np.random.default_rng(4894)
    coefs = []
    for _ in range(20):
        person = rng.normal(0, 4, (30, 50))
        traj = rng.normal(0, 3, (100, 50))
        action = rng.normal(0, 15, (len(np.unique(rev)), 50))
        noise = person[m] - person[c] + traj[d.seq] + action[mid] - action[cid]
        coefs.extend(dgemm(1.0, A, noise).T)
    noise_mean = np.mean(coefs, axis=0)
    noise_se = np.std(coefs, axis=0, ddof=1) / np.sqrt(len(coefs))
    assert (abs(noise_mean) < 4 * noise_se).all()
    return dict(
        noisy_simulations=len(coefs),
        planted_coefficients=[4.5, 1.25, -0.7],
        mean_recovered_coefficients=(noise_mean + [4.5, 1.25, -0.7]).tolist(),
        monte_carlo_se=noise_se.tolist(),
        mean_recovered_zero_jump=float(noise_mean[0]),
        synthetic_jump_0_and_4_5_max_coefficient_error=float(max(errors)),
        signed_circular_geometry=True,
        physical_start_equals_margin_gap=True,
    )


def main():
    outputs = {}
    for ix, env in enumerate(ENVS):
        pairs, counts = make_pairs(env)
        pairs.to_csv(
            HERE / f"{env}-pairs.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        ms = boot_multiplicities(counts, 69652 + ix)
        group = {"counts": {}, "fits": {}}
        for band in (5, 3, 8):
            d = sample(pairs, band)
            group["counts"][band] = sample_audit(d, counts)
            if band == 5:
                assert (len(d), group["counts"][band]["sequence_trials"]) == (
                    (664, 432),
                    (623, 322),
                )[ix]
                group["validation"] = validate(d)
            for spec, weight in (
                [
                    ("adjusted", "stratum"),
                    ("raw", "stratum"),
                    ("adjusted", "pair"),
                    ("adjusted", "trial"),
                    ("common slope", "stratum"),
                    ("person effects", "stratum"),
                ]
                if band == 5
                else [("adjusted", "stratum")]
            ):
                label = f"{band} {spec} {weight}"
                group["fits"][label] = fit(d, spec, ms, weight)
                print(
                    env,
                    label,
                    group["fits"][label]["first"],
                    group["fits"][label]["second"],
                    flush=True,
                )
        d = sample(pairs, 5)
        for p in ("m", "c"):
            initial = abs(circ_diff(d.beam, d[p + "_paddle"]))
            for horizon in (1, 2):
                remaining = abs(circ_diff(d.beam, d[p + "_angle" + str(horizon)]))
                d[p + "_closer" + str(horizon)] = initial - remaining
        group["overshoot_sensitivity"] = fit(
            d, "adjusted", ms, targets=("closer1", "closer2")
        )
        outputs[env] = group
    (HERE / "results.json").write_text(json.dumps(outputs, indent=2) + "\n")


if __name__ == "__main__":
    main()
