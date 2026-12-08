"""Persistent motor target offsets with an unbiased retained belief."""
from evaluate import ARMS, BETAS, FOLD, WORK, engine, histories, inputs, np, response, write
from functools import lru_cache
from scipy.signal import lfilter
import json

RETENTION = (0., .25, .5, .75)


def policy_targets(immediate, baseline):
    offset = engine.circ_diff(immediate, baseline)
    return np.stack([immediate, *((baseline + lfilter([1.], [1., -rho], offset, axis=-1)) % 360.
                                 for rho in RETENTION[1:])])


def subject(i):
    data, obsfit, gatefit = inputs()
    obs, paddle, hit = data.obs[i], data.paddle[i], data.hit[i]
    @lru_cache(None)
    def base(sd):
        return histories(obs,hit,sd,1.)[1]
    @lru_cache(None)
    def targets(sd, beta):
        aim = base(sd) if beta==1. else histories(obs,hit,sd,beta)[1]
        return policy_targets(aim,base(sd))
    saved = np.empty((15,99))
    folds = []
    original=json.loads((WORK/f'{i:02}.json').read_text())
    for f, old in enumerate(obsfit[i]['folds']):
        test = FOLD==f
        gate = gatefit[i]['folds'][f]['params']
        best = None
        for row in old['training_profile']:
            sd = row['sd']
            theta = row['one_gain_two_widths']['theta']
            score = response(obs,paddle,gate,theta)
            for beta in BETAS:
                logs=score(targets(sd,beta))
                train=logs[:,~test].sum(axis=(1,2))
                obj=train-2.*np.log(beta)**2
                for j,rho in enumerate(RETENTION):
                    if best is None or obj[j]>best['objective']+1e-9:
                        best=dict(sd=sd,beta=beta,rho=rho,theta=theta,train_ll=train[j],objective=obj[j])
                        saved[test]=logs[j,test]
        assert best['objective']+1e-8>=original['folds'][f]['models']['immediate']['objective']
        best['heldout_nll']=-saved[test].mean()
        folds.append(best)
    np.save(WORK/f'policy-{i:02}.npy',saved)
    write(WORK/f'policy-{i:02}.json',folds)
    print(f'Policy {i+1}/30',flush=True)


if __name__=='__main__':
    for i in range(30):
        subject(i)
