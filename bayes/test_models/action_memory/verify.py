"""Check recentering independently and reconstruct every stored held-out score."""
import json
import sys

sys.dont_write_bytecode = True
import evaluate as ev
import numpy as np
from core import reference


def reference_check(fn):
    """In world coordinates, move the support points and retain their masses."""
    obs = np.array([356., 5.2, 351., 28., 72., 210., 198., 262.])
    paddle = np.array([333., 324., 15., 30., 42., 3., 250., 206.])
    sd = 17.0
    local_grid = np.arange(360.)
    step = ev.engine.circ_diff(local_grid[:, None], local_grid[None, :])
    transition = np.exp(-0.5 * (step / ev.engine.DRIFT_SD)**2)
    transition /= transition.sum(axis=0)
    rewards = reference._expected_reward_table((sd,))
    largest = 0.0
    for weight in ev.WEIGHTS:
        prior = np.full(360, 1 / 360)
        grid = local_grid.copy()
        expected = []
        for t, beam in enumerate(obs):
            if t:
                center = np.rad2deg(np.angle(np.dot(prior, np.exp(1j * np.deg2rad(grid)))))
                grid += weight * ev.engine.circ_diff(paddle[t], center)
            like = np.exp(-0.5 * (ev.engine.circ_diff(beam, grid) / sd)**2)
            posterior = prior * like
            # Accelerate can set floating-point flags unrelated to its output.
            with np.errstate(all="ignore"):
                prior = transition @ (posterior / posterior.sum())
                utilities = prior @ rewards
            assert np.isfinite(utilities).all() and np.isclose(prior.sum(), 1)
            index = np.argmax(utilities)
            expected.append((reference.base.LOC_GRID[index // 2] + grid[0]) % 360)
        actual = ev.locations(fn, obs, paddle, sd, weight)
        largest = max(largest, np.abs(ev.engine.circ_diff(actual, expected)).max())
    assert largest < 1e-7, largest
    return float(largest)


def main():
    fn = ev.open_learner()
    print("Largest synthetic angular error vs direct probability calculation", reference_check(fn))
    if "--learner-only" in sys.argv:
        return
    results = json.loads((ev.HERE / "results.json").read_text())
    data = ev.engine.load_data()
    assert data.ids == [s["subject"] for s in results["subjects"]]
    max_diff = 0
    total = {"control": 0, "action_memory": 0}
    for idx, subject in enumerate(results["subjects"]):
        person = ev.engine.Data([data.ids[idx]], *(a[idx:idx+1] for a in (data.obs, data.paddle, data.width, data.hit)))
        trials = ev.rule.Trials(person)
        for family in total:
            blocks_seen = []
            for f, record in enumerate(subject[family]):
                assert record["fold"] == f and record["test_blocks"] == [f, f+5, f+10]
                blocks_seen.extend(record["test_blocks"])
                model = ev.candidate(fn, person, trials, record["noise_sd"], record["weight"])
                theta = ev.rule.inner(model, [record["params"][key] for key in model.names])
                rows = model.rows(0, record["test_blocks"], trials)
                pred = ev.rule.log_density(model, theta, rows)
                total[family] += len(pred)
                max_diff = max(max_diff, abs(float(-pred.mean()) - record["heldout_log_loss"]))
            assert sorted(blocks_seen) == list(range(15))
        for c, f in zip(subject["control"], subject["action_memory"]):
            assert c["weight"] == 0
            assert f["penalized_train_log_likelihood"] >= c["penalized_train_log_likelihood"]
    assert max_diff < 1e-10 and set(total.values()) == {44550}
    print("Held-out responses per family", total, "max absolute score error", max_diff)


if __name__ == "__main__":
    main()
