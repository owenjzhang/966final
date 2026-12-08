"""Independent multi-trial filter check with quadrature and exhaustive reward scoring."""
from evaluate import build_library, engine, learner, native, np
from core import reference
from scipy.special import roots_legendre


def direct(obs, paddle, width, sd, q):
    means = np.arange(360)
    transition = np.exp(-.5 * (engine.circ_diff(means[:, None], means[None]) / 15)**2)
    transition /= transition.sum(axis=0)
    prior = np.full(360, 1/360)
    beliefs = []
    nodes, weights = roots_legendre(100)
    for x, center, w in zip(obs, paddle, width):
        exact = prior * np.exp(-.5 * (engine.circ_diff(x, means) / sd)**2)
        exact /= exact.sum()
        if abs(engine.circ_diff(x, center)) < w / 2:
            locations = center + nodes * w / 2
            interval = np.einsum("i,ij->j", weights, np.exp(-.5 * (engine.circ_diff(locations[:, None], means) / sd)**2))
            coarse = prior * interval
            coarse /= coarse.sum()
            post = q * exact + (1 - q) * coarse
        else:
            post = exact
        prior = np.einsum("ij,j->i", transition, post)
        beliefs.append(prior)
    with np.errstate(all="ignore"):  # Apple Accelerate can emit spurious warnings.
        reward = np.array(beliefs) @ reference._expected_reward_table((sd,))
    assert np.isfinite(reward).all()
    return np.argmax(reward, axis=1) // 2 * .1


def main():
    build_library()
    func = native()
    data = engine.load_data(1)
    for sd in (8., 17., 60.):
        for q in (0., .25, .5, .75, 1.):
            for b in (1, 2):
                args = [a[0, b, :35] for a in (data.obs, data.paddle, data.width)]
                fast = learner(func, *args, sd, [q])[0]
                slow = direct(*args, sd, q)
                np.testing.assert_allclose(engine.circ_diff(fast, slow), 0, atol=.10000001)
    print("Passed 1,050 comparisons against 100-node interval quadrature, dense circular drift, and exhaustive rewards.")


if __name__ == "__main__":
    main()
