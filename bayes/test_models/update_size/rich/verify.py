"""Independent density, posterior timing and model nesting checks."""
import evaluate as e
import numpy as np
import json
from scipy.stats import vonmises
def main():
    data,_=e.c.inputs()
    hit=e.c.features(np.array([[2.,40.,22.,30.],[358.,320.,338.,330.]]),
                     np.array([[355.,91.,72.,61.],[5.,269.,288.,299.]]),
                     np.full((2,4),60.))
    assert np.array_equal(hit["sign"],[[0,0,1],[0,0,1]]),hit["sign"]
    # Separate retained and immediate estimates after one overshoot pulse.
    o=np.array([[0.,0.,34.,30.,32.,31.]])
    beta=np.array([[1.,1.,2.,1.,1.,1.]])
    plain=e.c.trajectory(o,17.,np.ones_like(o))
    stored=e.c.trajectory(o,17.,beta)
    current=e.c.trajectory(o,17.,beta,retained=1.)
    np.testing.assert_allclose(stored[:,:3],current[:,:3])
    assert np.max(abs(e.D(current[:,3:],plain[:,3:])))<1e-9 and np.max(abs(e.D(stored[:,3:],plain[:,3:])))>.1
    assert np.allclose(e.c.trajectory(o[:,:4],17.,beta[:,:4]),stored[:,:4])
    tr=e.rule.Trials(data);gates=e.tol.gate(tr)[0];states=tr.recent_fraction(e.tol.MEMORY)-e.rule.NEUTRAL_FRACTION
    src=json.loads((e.VT/"followup_results.json").read_text())["subjects"]
    hh=json.loads((e.ANC/"fits.json").read_text());rep=json.loads((e.HERE/"results.json").read_text())
    arr=np.load(e.HERE/"heldout.npz")
    assert list(arr["subjects"])==data.ids
    err=0.
    for s in (0,9,20,29):
        for f in (0,2):
            j=f;fo=rep["participants"][s]["folds"][f]
            oo=data.obs[s,j];pp=data.paddle[s,j]
            g=e.c.features(oo,pp,data.width[s,j]);sg=g["sign"]
            up,down,other=fo["fit"]["ordered"]["theta"]
            tt=e.c.trajectory(oo,fo["sd"],np.where(sg>0,up,np.where(sg<0,down,np.where(g["miss"],other,1.))))
            np.testing.assert_allclose(e.D(tt,pp[:-1]),arr["ordered_target"][s,j])
            h=hh[5*s+f]["models"]["paddle"];x=np.array(src[s]["folds"][f]["theta"])
            dec=e.Decoder(tr.move[s,j],gates[s,j],states[s,j],tr.half[s,j],pp[:-1],x,h)
            a,b,k,kw=dec.parts(tt);y=dec.y
            logpdf=lambda m,k:vonmises.logpdf(np.deg2rad(y-m),k)+np.log(np.pi/180)
            wide=dec.w
            a0=np.logaddexp(np.log1p(-dec.p0)+logpdf(0.,3283.),np.log(dec.p0)+np.logaddexp(np.log1p(-wide)+logpdf(a,k),np.log(wide)+logpdf(a,kw)))
            a1=np.logaddexp(np.log1p(-dec.p1)+logpdf(0.,3283.),np.log(dec.p1)+logpdf(b,dec.ke))
            q=dec.pi;ll=[]
            for l,r in zip(a0,a1):
                with np.errstate(divide="ignore"):
                    den=np.logaddexp(np.log1p(-q)+l,np.log(q)+r)
                    post=np.exp(np.log(q)+r-den)
                ll.append(den);q=(1-dec.rho)*dec.pi+dec.rho*post
            err=max(err,float(np.max(abs(ll-arr["ordered"][s,j]))))
    assert err<1e-8
    for p in rep["participants"]:
        for f in p["folds"]:
            v=f["fit"];base=v["unsigned"]["train_ll"]
            assert all(v[k]["train_ll"]>=base-1e-8 for k in ("ordered","reversed","free","immediate","reciprocal","gain","missed_beam","momentum","rival","conjunction"))
            assert v["ordered"]["theta"][0]>=v["ordered"]["theta"][1]
            assert v["reversed"]["theta"][0]<=v["reversed"]["theta"][1]
    checks=dict(max_independent_scipy_log_density_error=err,sign_reflection_and_timing=True,nested_training_folds=150,
                stored_single_pulse=e.D(stored,plain)[0].tolist(),immediate_single_pulse=e.D(current,plain)[0].tolist(),
                holdout_count=int(arr["ordered"].size))
    (e.HERE/"checks.json").write_text(json.dumps(checks,indent=1)+"\n")
    print(checks)
if __name__=="__main__":main()
