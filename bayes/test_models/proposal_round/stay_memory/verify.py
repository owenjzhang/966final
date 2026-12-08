"""Reconstruct trial losses and training selection scores from the saved parameters."""
import json
import evaluate as e

np = e.np


def verify():
    lib = e.library()
    data = e.engine.load_data()
    results = json.loads((e.HERE/"results.json").read_text())
    max_log = max_train = max_fold = 0
    n_scores = 0
    with np.load(e.HERE/"heldout.npz") as archive:
        assert list(archive["subjects"]) == data.ids
        for s, person in enumerate(results["subjects"]):
            assert person["subject"] == data.ids[s]
            masks = e.mechanism_masks(data.paddle[s], data.hit[s])
            for arm in ("null", *e.ARMS):
                for f, row in enumerate(person[arm]["folds"]):
                    test = np.asarray(row["test_blocks"])
                    assert np.array_equal(test, np.flatnonzero(e.FOLDS == f))
                    condition = masks["general" if arm == "null" else arm]
                    pred = e.ideals(lib, data.obs[s], condition, row["sd"], row["weight"])
                    theta = [row["params"][k] for k in e.engine.PARAM_NAMES]
                    expected = np.stack([e.reference.location_log_likelihood(x, y, a, theta)
                        for x, y, a in zip(data.obs[s], data.paddle[s], pred)])
                    max_log = max(max_log, np.max(np.abs(expected[test]-archive[arm][s,test])))
                    max_train = max(max_train, abs(expected[e.FOLDS != f].sum()-row["train_log_likelihood"]))
                    max_fold = max(max_fold, abs(-expected[test].mean()-row["heldout_loss"]))
                    n_scores += expected[test].size
    assert max_log < 1e-7 and max_train < 1e-5 and max_fold < 1e-8
    checks = dict(independent_trial_scores=n_scores, max_trial_log_error=float(max_log),
                  max_fold_mean_error=float(max_fold), max_train_total_log_error=float(max_train))
    (e.HERE/"verification.json").write_text(json.dumps(checks, indent=1, allow_nan=False)+"\n")
    print(checks)


if __name__ == "__main__":
    verify()
