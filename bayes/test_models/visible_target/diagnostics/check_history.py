"""What does the next paddle report reveal after it landed near the last beam?"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
BAYES = MODEL.parents[1]
WORK = HERE / ".work"
WORK.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
for k in ("TMPDIR", "XDG_CACHE_HOME", "CLANG_MODULE_CACHE_PATH"):
    os.environ[k] = str(WORK)
sys.path.insert(0, str(BAYES))
import numpy as np
from scipy.special import expit, i0e, logsumexp
from scipy.stats import sem, t
from core import engine, rule
from models.tolerance_zone import evaluate as tolerance

engine.BUILD_DIR = WORK


def von_mises(delta, variance):
    kappa = 3283 / (1 + variance)
    return (np.cos(np.deg2rad(delta)) - 1) * kappa - np.log(360 * i0e(kappa))


def predict(theta, delta, width, state, gate, move, beam):
    inside = np.clip(delta, -width / 2, width / 2)
    intended = theta[5] * inside + theta[6] * (delta - inside) + theta[7] * state * inside
    mu = np.sign(intended) * np.hypot(intended, np.exp(theta[8]))
    v = np.exp(2 * (theta[9] + theta[12] * np.log1p(np.abs(mu) / 15)))
    p_move = expit(np.clip(gate @ theta[:5], -rule.LOGIT_CLIP, rule.LOGIT_CLIP))
    wide = expit(theta[11])
    copy = 0. if theta[13] <= -25 else expit(theta[13])
    with np.errstate(divide="ignore"):
        scores = np.stack([
            np.log1p(-p_move) + von_mises(move, 0),
            np.log(p_move * (1 - copy) * (1 - wide)) + von_mises(move - mu, v),
            np.log(p_move * (1 - copy) * wide) + von_mises(move - mu, v * np.exp(2 * theta[10])),
            np.log(p_move * copy) + von_mises(move - beam, np.exp(2 * theta[14])),
        ])
    return mu, logsumexp(scores, axis=0)


def describe(values, mask):
    means = [float(x[m].mean()) for x, m in zip(values, mask) if np.any(m)]
    n = len(means)
    if n < 2:
        return {"responses": int(mask.sum()), "people": n, "mean": None, "ci95": None}
    avg = float(np.mean(means))
    radius = float(t.ppf(.975, n - 1) * sem(means))
    return {"responses": int(mask.sum()), "people": n, "mean": avg, "ci95": [avg-radius, avg+radius]}


def main():
    data = engine.load_data()
    trials = rule.Trials(data)
    gate = tolerance.gate(trials)[0]
    state = trials.recent_fraction(tolerance.MEMORY) - rule.NEUTRAL_FRACTION
    results = json.loads((MODEL / "results.json").read_text())
    scores = np.load(MODEL / "heldout.npz")
    shape = trials.move.shape
    next_eligible = np.zeros(shape, bool)
    reset_gain = np.zeros(shape)
    aim_gap = np.zeros(shape)
    regimes = np.zeros(shape)
    largest_error = 0.
    for s, row in enumerate(results["subjects"]):
        assert row["subject"] == data.ids[s] == scores["subjects"][s]
        directory = engine.DATA_DIR / ("sub-" + row["subject"])
        blocks = sorted((json.loads(p.read_text()) for p in directory.glob("*_block-*.json")),
                        key=lambda x: x["blockIdx"])
        for b, block in enumerate(blocks):
            np.testing.assert_allclose(block["obs"], data.obs[s, b])
            regimes[s, b] = block["hsd"][:-1]
            fold = row["folds"][b % 5]
            theta = np.array(fold["models"]["beam"]["theta"])
            setting = engine.constant_noise(fold["noise_sd"])
            beam = trials.error[s, b]
            move = trials.move[s, b]
            width = data.width[s, b, :-1]
            angles = data.obs[s, b, :-1]
            current = data.paddle[s, b, :-1]
            targets = engine.ideal_locations(angles, np.zeros(len(angles), np.uint8), setting)
            delta = engine.circ_diff(targets, current)
            original_aim, ll = predict(theta, delta, width, state[s,b], gate[s,b], move, beam)
            largest_error = max(largest_error, float(abs(ll - scores["beam"][s, b]).max()))
            near = ((abs(engine.circ_diff(move, beam)) <= 3) & (abs(beam) >= 10)
                    & (abs(engine.circ_diff(original_aim, beam)) >= 10))
            following = np.flatnonzero(near[:-1]) + 1
            next_eligible[s, b, following] = True
            if len(following):
                reset_targets = np.array([
                    engine.ideal_locations(angles[i-1:i+1], np.zeros(2, np.uint8), setting)[-1]
                    for i in following
                ])
                reset_delta = engine.circ_diff(reset_targets, current[following])
                reset_aim, reset_ll = predict(theta, reset_delta, width[following], state[s,b,following],
                                              gate[s,b,following], move[following], beam[following])
                reset_gain[s,b,following] = reset_ll - ll[following]
                aim_gap[s,b,following] = abs(engine.circ_diff(reset_aim, original_aim[following]))
    assert largest_error < 1e-6, largest_error
    regime_values = np.unique(regimes)
    assert len(regime_values) == 2
    out = {
        "max_replay_error": largest_error,
        "complete_reset_gain_after_near_copy": describe(reset_gain, next_eligible),
        "next_aim_separation_degrees": describe(aim_gap, next_eligible),
        "overall_reset_diagnostic_n_with_aims_over_1_degree_apart": int((next_eligible & (aim_gap > 1)).sum()),
        "copy_gain_over_A2_by_actual_source_spread": {
            str(sigma): describe(scores["beam"] - scores["a2"], regimes == sigma) for sigma in regime_values
        },
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
