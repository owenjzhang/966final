"""Check the exact one-update probe, coordinate symmetry, motor gradients and synthetic identification."""
import evaluate as e
import numpy as np
import json
from scipy.special import expit
from scipy.stats import vonmises
def generate(seed,durable):
    rng=np.random.default_rng(seed)
    n,T=45,99
    mu=(rng.uniform(0,360,(n,1))+rng.normal(0,15,(n,T)).cumsum(axis=1))%360
    obs=(mu+rng.normal(0,24,(n,T)))%360
    buf=[np.ascontiguousarray(o).tobytes() for o in obs]
    def loc(a,dur):return np.stack([e.target(b,30.,a,0.,dur) for b in buf])
    targets=loc(8.,durable)
    p=.99;k=3283/5.
    pad=np.zeros((n,T));pnext=rng.uniform(0,360,n);y=np.zeros_like(pad)
    for j in range(T):
        pad[:,j]=pnext
        move=rng.random(n)<p
        center=np.where(move,targets[:,j],pnext)
        pnext=(center+np.rad2deg(rng.vonmises(0,np.where(move,k,3283))))%360
        y[:,j]=e.D(pnext,pad[:,j])
    gate=np.zeros((n,T,5));gate[...,0]=1.
    x=np.zeros(16);x[0]=np.log(p/(1-p));x[5:7]=1.;x[8]=-25.;x[9]=np.log(2.);x[14]=np.log(2.)
    h=dict(pi=.25,rho=.75,gain=1.,delta=0.)
    dec=e.Decoder(y,gate,np.zeros_like(pad),np.full_like(pad,30.),pad,x,h)
    train=np.arange(n)%3!=0
    fits={}
    for d in (True,False):
        best=(-np.inf,None,None,None)
        seedx=np.zeros(8)
        for a in e.AMPS:
            rows=dec.rows(loc(a,d));v,seedx=dec.fit(rows,train,seedx)
            if v>best[0]:best=v,a,rows,seedx
        _,a,rr,xx=best
        fits[str(d)]=dict(amplitude=a,held_ll=float(dec.score(rr,xx)[0][~train].mean()))
    diff=fits["True"]["held_ll"]-fits["False"]["held_ll"]
    assert (diff>0)==durable and fits[str(durable)]["amplitude"]==8.,(durable,diff,fits)
    row=dec.rows(loc(4.,False));x0=rng.normal(0,1.5,8)
    _,_,g=dec.score(row,x0)
    fd=[]
    for k in range(8):
        step=np.zeros(8);step[k]=1e-5
        fd.append((dec.score(row,x0+step)[0].sum()-dec.score(row,x0-step)[0].sum())/(2e-5))
    grad=float(abs(g-fd).max());assert grad<1e-5,grad
    return dict(fits=fits,durable_over_immediate=diff,max_gradient_error=grad)

def main():
    rng=np.random.default_rng(141);errors=[];rotation=[]
    for sd in (3.,17.,30.):
        for phase in (0.,22.5):
            o=rng.uniform(0,360,32)
            c=(o+8*e.harmonic(o,phase))%360
            fast=e.target(o.tobytes(),sd,8.,phase,False)
            slow=np.array([e.engine.ideal_locations(np.r_[o[:j],c[j]],np.zeros(j+1,np.uint8),e.engine.constant_noise(sd))[-1] for j in range(len(o))])
            errors.append(float(np.max(abs(e.D(fast,slow)))))
            orig=e.target(o.tobytes(),sd);rotate=e.target(((o+37)%360).tobytes(),sd)
            rotation.append(float(np.max(abs(e.D(rotate,orig+37)))))
            aug=e.target(o.tobytes(),sd,8.,phase)
            augrot=e.target(((o+37)%360).tobytes(),sd,8.,phase+37)
            rotation.append(float(np.max(abs(e.D(augrot,aug+37)))))
    assert max(errors)<1e-9 and max(rotation)<.101,(errors,rotation)
    # A single beam torque; all later beams lie precisely on cardinal axes.
    o=np.array([0.,0.,12.,0.,0.,0.,0.])
    base=e.target(o.tobytes(),30.)
    dur=e.D(e.target(o.tobytes(),30.,8.),base)
    imm=e.D(e.target(o.tobytes(),30.,8.,0.,False),base)
    np.testing.assert_allclose(dur[:3],imm[:3]);assert np.max(abs(imm[3:]))==0 and abs(dur[3])>0.5
    r=json.load(open(e.HERE/"results.json"));z=np.load(e.HERE/"heldout.npz")
    assert r["archive_replay"]<1e-8
    s=f=0
    for rec in r["folds"]:
        for arm in ("durable","immediate","rotated_durable","rotated_immediate"):
            assert rec["fits"][arm]["training_penalized_ll"]>=rec["fits"]["motor"]["training_penalized_ll"]-1e-8
    # A joint rotation also keeps the relative-coordinate response score invariant at zero motor warp.
    data=e.engine.load_data();tr=e.rule.Trials(data);gate=e.tol.gate(tr)[0][s]
    train=json.loads((e.VT/"followup_results.json").read_text())["subjects"][s]["folds"][f]
    h=json.loads((e.ANCHOR/"fits.json").read_text())[f]["models"]["paddle"]
    x=np.array(train["theta"]);pad=data.paddle[s,:,:-1]
    state=(tr.recent_fraction(e.tol.MEMORY)-e.rule.NEUTRAL_FRACTION)[s]
    zero=np.zeros(8);rows=[];ds=[]
    for shift in (0.,37.):
        dec=e.Decoder(tr.move[s],gate,state,tr.half[s],(pad+shift)%360,x,h)
        target=np.stack([e.target(((np.ascontiguousarray(o)+shift)%360).tobytes(),train["noise_sd"]) for o in data.obs[s,:,:-1]])
        rr=dec.rows(target);rows.append(rr);ds.append(dec.score(rr,zero)[0])
    difference=float(np.max(abs(ds[0]-ds[1])))
    assert difference<1e-8,difference
    # Independent normalized component + forward reconstruction for a nonzero motor fit.
    with_scores=next((p for p in r["folds"] if p["person"]==data.ids[0] and p["fold"]==0))
    sd=with_scores["sd"];coeff=np.array(with_scores["fits"]["motor"]["motor_deg"])
    dec=e.Decoder(tr.move[s],gate,state,tr.half[s],pad,x,h)
    abs_t=np.stack([e.target(np.ascontiguousarray(o).tobytes(),sd) for o in data.obs[s,:,:-1]])
    rr=dec.rows(abs_t);ll,q=dec.score(rr,coeff)[:2]
    row=rr[0];shared=np.einsum("ti,i->t",row[:,14:],coeff[4:])
    c0=dec.y[0]-row[:,0]/e.RAD+shared+row[:,10]*coeff[0]+row[:,11]*coeff[1]
    c1=dec.y[0]-row[:,1]/e.RAD+shared+row[:,12]*coeff[2]+row[:,13]*coeff[3]
    vm=lambda y,m,k:vonmises.pdf((y-m)*e.RAD,k)*e.RAD
    y=dec.y[0];ss=vm(y,0,3283)
    f0=(1-dec.p0[0])*ss+dec.p0[0]*((1-dec.w)*vm(y,c0,row[:,7])+dec.w*vm(y,c0,row[:,8]))
    f1=(1-dec.p1[0])*ss+dec.p1[0]*vm(y,c1,row[:,9])
    oracle=np.log((1-q[0])*f0+q[0]*f1)
    oe=float(abs(oracle-z["motor"][0,0]).max());assert oe<1e-8
    checks=dict(step_probe_max_error=max(errors),joint_rotations_max_target_grid_error=max(rotation),neutral_joint_rotation_score_error=difference,scipy_density_error=oe,
                isolated_durable=dur.tolist(),isolated_immediate=imm.tolist(),durable_synthetic=generate(83,True),immediate_synthetic=generate(84,False))
    (e.HERE/"checks.json").write_text(json.dumps(checks,indent=1)+"\n");print(checks)
if __name__=="__main__":main()
