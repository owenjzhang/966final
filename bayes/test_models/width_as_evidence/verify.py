"""Check the trial filter by direct positive summation and exhaustive utilities."""
import evaluate as e
from core import reference
import numpy as np


def oracle(obs, width, sd, odds, transient):
    grid = np.arange(360.)
    delta = e.engine.circ_diff(grid[:,None], grid[None,:])
    drift = np.exp(-.5*(delta/15)**2)
    drift /= drift.sum(axis=0)
    hazard = 1/16
    switch = np.array([[1-hazard,hazard],[hazard,1-hazard]])
    scales = np.array([sd,2*sd])
    reward = reference._expected_reward_table(tuple(scales))
    prior = np.full((360,2), 1/720.)
    high_probability, ideals = [], []
    for x,w in zip(obs,width):
        cue = odds if w == 120 else 1/odds
        cue_prior = prior * [1, cue]
        like = np.exp(-.5*(e.engine.circ_diff(x,grid)[:,None]/scales)**2) / scales
        post = like * cue_prior
        post /= post.sum()
        high_probability.append(post[:,1].sum())
        with np.errstate(all="ignore"):
            predicted = (drift @ post) @ switch
            utility = predicted.ravel() @ reward
            if transient:
                beam_post = prior * like
                predicted = (drift @ (beam_post / beam_post.sum())) @ switch
        assert np.isfinite(utility).all() and np.isfinite(predicted).all()
        prior = predicted
        ideals.append(.1 * (utility.argmax()//2))
    return np.asarray(ideals), np.asarray(high_probability)


def check_filter(data):
    obs = np.array([354.3, 2.7, 20.3, 31.2, 345.4, 333.9, 2.4, 11.8])
    width = np.array([60.,60.,120.,60.,120.,120.,60.,120.])
    max_p = 0.
    for transient in (False,True):
        for odds in e.ODDS:
            ideal, prob = e.locations(obs[None], width[None], 17, odds, transient)
            target, p = oracle(obs, width, 17, odds, transient)
            np.testing.assert_allclose(ideal[0], target, atol=1e-10, rtol=0)
            max_p = max(max_p, float(np.max(abs(p-prob[0]))))
    assert max_p < 1e-12
    error = 0.
    for sd in e.LOW:
        setting = e.engine.point((sd,2*sd),(15,15))
        for s in range(len(data.ids)):
            seq = data.obs[s,s%15]
            core = e.engine.ideal_locations(seq, data.hit[s,s%15], setting)
            other = e.locations(seq[None], data.width[s,s%15][None], sd, 1)[0][0]
            error = max(error, np.max(abs(e.engine.circ_diff(core,other))))
    assert error < 1e-9, error
    altered = width.copy()
    altered[3] = 120.
    def difference(transient):
        a = e.locations(obs[None], width[None], 17, 4, transient)[0][0]
        b = e.locations(obs[None], altered[None], 17, 4, transient)[0][0]
        return e.engine.circ_diff(b,a)
    persistent, transient = difference(False), difference(True)
    assert np.all(persistent[:3] == 0) and np.any(abs(persistent[4:]) > .1)
    assert abs(transient[3]) > .1 and np.all(transient[4:] == 0)
    return dict(direct_oracle_max_posterior_high_error=max_p, direct_oracle_ideal_matches=6*len(obs),
                maximum_two_state_no_cue_core_ideal_discrepancy_degrees=float(error), no_cue_core_ideal_trials=12000,
                switched_trial_index=3, changed_width_persistent_ideal_diff_degrees=persistent.tolist(),
                changed_width_transient_ideal_diff_degrees=transient.tolist())


def check_results():
    """Replay saved fold fits, including transient scoring and switch subsets."""
    import json
    result = json.loads((e.HERE / "results.json").read_text())
    data = e.engine.load_data()
    largest_difference = 0.
    compared = 0
    samples = 0
    with np.load(e.HERE / "heldout.npz") as raw:
        assert raw["subjects"].tolist() == data.ids
        for s, subject in enumerate(result["subjects"]):
            assert subject["subject"] == data.ids[s]
            one = e.engine.Data([data.ids[s]], *(a[s:s+1] for a in
                                (data.obs, data.paddle, data.width, data.hit)))
            trials = e.rule.Trials(one)
            switch = np.zeros_like(trials.move[0],dtype=bool)
            switch[:,1:] = np.diff(one.width[0,:,:-1] > 90, axis=1)
            assert switch.sum() == subject["switch_trials"]
            for layer in e.LAYERS:
                for arm in (*e.ARMS, "transient"):
                    coverage = np.zeros(15, int)
                    for f, fold in enumerate(subject[layer][arm]["folds"]):
                        selected = fold if arm != "transient" else subject[layer]["width_cue"]["folds"][f]
                        assert fold["params"] == selected["params"]
                        sd = selected["noise_sd_low"]
                        odds = selected["cue_odds"] if selected["states"] == 2 else 0
                        test = np.array(fold["test_blocks"])
                        assert np.array_equal(test, np.arange(f,15,5))
                        coverage[test] += 1
                        ideal = e.locations(one.obs[0,test], one.width[0,test], sd, odds, arm == "transient")[0]
                        batch = e.engine.Data(one.ids, *(a[:,test] for a in (one.obs,one.paddle,one.width,one.hit)))
                        tr = e.rule.Trials(batch)
                        model = e.make_rule(batch, tr, ideal)
                        names = model.names if layer == "A2" else e.engine.PARAM_NAMES
                        lp = e.density(layer, batch, tr, ideal, model, np.arange(len(test)),
                                       [fold["params"][name] for name in names])
                        stored = raw[f"{layer}_{arm}"][s,test]
                        largest_difference = max(largest_difference, np.max(abs(lp-stored)))
                        assert abs(lp.mean() + fold["heldout_loss"]) < 1e-10
                        sw = switch[test]
                        assert fold["switch_count"] == int(sw.sum())
                        if sw.any():
                            assert abs(lp[sw].mean() + fold["switch_loss"]) < 1e-10
                        compared += 1
                        samples += lp.size
                    assert np.all(coverage == 1)
    assert largest_difference < 1e-10, largest_difference
    return dict(fold_scores_checked=compared, individual_log_densities_checked=samples,
                maximum_log_density_replay_error=float(largest_difference))


if __name__ == "__main__":
    import json
    checked = check_filter(e.engine.load_data())
    if (e.HERE / "results.json").exists():
        checked.update(check_results())
    print(json.dumps(checked, indent=2))
