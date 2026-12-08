"""Independent synthetic selection, score-gradient, parent, and per-fold audit."""
import json
from pathlib import Path

from evaluate import (BUILD, CIRCLE, DELAYS, HERE, KALMAN, NAMES, build, calc, check_filters,
                      fit, immediate, kernels, make_rows, np, previous, unwrap)


def simulate(delay, rng):
    k = .8
    obs = (rng.normal(0, 24, (15, 99)).cumsum(axis=1) + 350) % 360
    unwrapped = unwrap(obs)
    truth = immediate((1-delay)*unwrapped+delay*previous(unwrapped), k)
    paddle, v, y = (np.zeros_like(obs) for _ in range(3))
    paddle[:, 0] = obs[:, 0]
    gate = np.zeros(obs.shape+(5,))
    gate[..., 0] = 1.
    theta = np.array([2.6, 0., 0., 0., 0., .82, .96, 0., np.log(.5), np.log(3.),
                      np.log(3.), -1.4, .3, -1.2, np.log(4.), .72])
    for t in range(obs.shape[1]):
        if t:
            v[:, t] = y[:, t-1]
        target = CIRCLE(truth[:, t], paddle[:, t])
        rows = make_rows(target, theta, gate[:, t], 0., 30., v[:, t], np.zeros_like(target))
        p = 1/(1+np.exp(-theta[0]))
        extra, wide = (1/(1+np.exp(-theta[j])) for j in (13,11))
        component = rng.choice(4, size=15, p=[1-p,p*(1-extra)*(1-wide),p*(1-extra)*wide,p*extra])
        center = np.choose(component, [np.zeros_like(target),rows[:,2],rows[:,2],rows[:,3]])
        center = np.where(component, .9*center+.12*v[:,t], 0.)
        concentration = np.choose(component, [3283.,rows[:,8],rows[:,9],rows[:,10]])
        y[:,t] = CIRCLE(center+np.rad2deg(rng.vonmises(0.,concentration)), 0)
        if t+1<obs.shape[1]:
            paddle[:,t+1] = (paddle[:,t]+y[:,t])%360
    fn = build()
    test = np.arange(15)%5==0
    best = {}
    for kg in KALMAN:
        post = immediate(unwrapped,kg)
        for d in sorted(set((*DELAYS,kg/(1+kg)))):
            target = CIRCLE((1-d)*post+d*previous(post),paddle)
            rows = make_rows(target,theta,gate,0.,30.,v,y)
            nll, pars = fit(fn, rows[~test])
            for name in (["free","monotone"] if d<=kg/(1+kg) else ["free"]):
                if name not in best or nll<best[name]["train"]-1e-11:
                    best[name]=dict(train=nll,k=kg,d=d,heldout=-calc(fn, rows[test], pars)[2].mean(),gain=pars[0],momentum=pars[1])
    first, second = kernels(best["free"]["k"], best["free"]["d"])
    assert (second > first) == (delay > k/(1+k)), (delay, best)
    grad = calc(fn, rows[test], [.95,.03])[1]
    eps = 1e-6
    numeric = []
    for j in range(2):
        hi, lo = np.array([.95,.03]), np.array([.95,.03])
        hi[j]+=eps
        lo[j]-=eps
        numeric.append((calc(fn,rows[test],hi)[0]-calc(fn,rows[test],lo)[0])/(2*eps))
    np.testing.assert_allclose(grad, numeric, atol=1e-5)
    return best


def main():
    pulse = check_filters()
    rng = np.random.default_rng(48732)
    synthetic = {str(d):simulate(d,rng) for d in (0., .6)}
    archive = json.loads((HERE/"results.json").read_text())
    with np.load(HERE/"heldout.npz") as a:
        assert [s["subject"] for s in archive["people"]] == list(a["subjects"])
        for key in NAMES:
            assert a[key].shape==(30,15,99) and np.isfinite(a[key]).all()
            np.testing.assert_allclose(-a[key].mean(), archive["summary"]["loss"][key])
        for s, p in enumerate(archive["people"]):
            assigned=[]
            for f, record in enumerate(p["folds"]):
                b = record["heldout_blocks"]
                assert b==[f,f+5,f+10]
                assigned.extend(b)
                for arm in ("free","monotone","ordinary"):
                    np.testing.assert_allclose(-a[arm][s,b].mean(),record["models"][arm]["heldout_nll"],atol=1e-12)
            assert sorted(assigned)==list(range(15))
    checks = dict(synthetic=synthetic,signed_pulse=pulse,score_terms_per_arm=44550,verified_folds=150)
    (HERE/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks,indent=2))

if __name__=="__main__":
    main()
