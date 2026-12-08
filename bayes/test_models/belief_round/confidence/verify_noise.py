"""Independently replay the exploratory noise-rival fits and check its first prediction."""
from evaluate import *

def run():
    d=engine.load_data()
    expected=d.width[0,0,0]/360
    toy=(d.obs[:1,:1,:2],d.paddle[:1,:1,:2],d.width[:1,:1,:2],1-d.hit[:1,:1,:2])
    a=run_filter(*toy,30,.2,4,True,variable_noise=True)
    b=run_filter(*toy,30,.2,4,True,bins=360,variable_noise=True)
    np.testing.assert_allclose(a,b,atol=1e-7)
    assert abs(a[3,0,0,0]-(1-expected))<1e-9
    arch=np.load(HERE/"noise_heldout.npz")
    orig=np.load(HERE/"heldout.npz")
    fits=json.loads((HERE/"noise_results.json").read_text())["subjects"]
    main_fits=json.loads((HERE/"results.json").read_text())["subjects"]
    F=all_filters(d,variable_noise=True)
    maximum=0.
    for i,subj in enumerate(fits):
        assert subj["subject"]==arch["subjects"][i]==d.ids[i]
        base=base_width(d,i)
        for f,fold in enumerate(subj["folds"]):
            test=FOLDS==f
            assert fold["test_blocks"]==np.flatnonzero(test).tolist()
            b=main_fits[i]["folds"][f]["direction_coeff"]
            for a,res in fold["arms"].items():
                p=tuple(res["setting"])
                X=width_design(shared_width(base,F[(*p[:2],1,False)][:,i]),F[p][:,i])
                D=dir_design(d,i,F[p][:,i])
                width=log_scores(X[test],orig["wide"][i,test].astype(float),res["width_coeff"])
                direction=log_scores(D[test],orig["clockwise"][i,test].astype(float),b)
                maximum=max(maximum,np.max(abs(width-arch[a][i,test])),
                            np.max(abs(direction-arch["direction_"+a][i,test])))
    assert maximum<1e-8
    (HERE/"noise_checks.json").write_text(json.dumps(dict(max_replay_error=float(maximum),
       first_catch_probability_matches_uniform=True,grid_refinement=True),indent=1)+"\n")
if __name__=="__main__":run()
