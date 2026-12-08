"""Replay selected scores and compare branch histories with independent core prefix calls."""
from evaluate import HERE, FOLD, engine, histories, inputs, json, np, response, write
from policy import policy_targets, RETENTION


def check():
    data=inputs()[0]
    def reference(obs,hit,sd,beta):
        return engine.ideal_locations(obs,hit,engine.constant_noise(sd,(beta,1.)))
    def independent_prefix(obs,hit,t,sd,beta):
        mask=np.ones(t+1,np.uint8)
        mask[-1]=hit[t]
        return reference(obs[:t+1],mask,sd,beta)[-1]
    path=np.array([[359.,30.,21.,332.,9.,180.,18.,12.]])
    hit=np.array([[1,0,1,1,1,0,1,1]],np.uint8)
    sd,beta=17.,2.
    dur,imm=histories(path,hit,sd,beta)[:,0]
    manual=np.array([independent_prefix(path[0],hit[0],t,sd,beta) for t in range(path.size)])
    standard=reference(path[0],np.ones(path.size,np.uint8),sd,beta)
    assert np.array_equal(dur,reference(path[0],hit[0],sd,beta)) and np.array_equal(imm,manual)
    assert dur[1]==imm[1] and imm[2]==standard[2] and dur[2]!=imm[2]
    policy=policy_targets(imm[None,:],standard[None,:])[2,0]
    decay=0.
    for t in range(path.size):
        decay=.5*decay+engine.circ_diff(imm[t],standard[t])
        assert abs(engine.circ_diff(policy[t],standard[t]+decay))<1e-10
    result=json.loads((HERE/'results.json').read_text())
    maxerr=0.
    prefix_n=0
    with np.load(HERE/'heldout.npz') as pack:
        for i,rec in enumerate(result['subjects']):
            for f,r in enumerate(rec['folds']):
                test=FOLD==f
                obs,paddle,hit=[v[i,test] for v in (data.obs,data.paddle,data.hit)]
                for arm,j in [('durable',0),('immediate',1),('baseline',0),('policy_trace',1)]:
                    spec=r['models'][arm]
                    sd,beta=spec['sd'],spec['beta']
                    targets=histories(obs,hit,sd,beta)
                    score=response(obs,paddle,r['gate'],spec['theta'])
                    if arm=='immediate':
                        maxerr=max(maxerr,np.max(abs(score(targets[0])-pack['durable_at_immediate'][i,test])))
                        for t in (0,7,50,98):
                            assert independent_prefix(obs[0],hit[0],t,sd,beta)==targets[j,0,t]
                            prefix_n+=1
                    target=targets[j]
                    if arm=='policy_trace':
                        baseline=histories(obs,hit,sd,1.)[0]
                        target=policy_targets(target,baseline)[RETENTION.index(spec['rho'])]
                    maxerr=max(maxerr,np.max(abs(score(target)-pack[arm][i,test])))
        assert maxerr<1e-9
    write(HERE/'checks.json',dict(all_heldout_replay_max_error=maxerr,independent_prefixes=prefix_n+path.size,
                                  synthetic_first_miss=dict(durable=dur[1],immediate=imm[1]),
                                  synthetic_next_hit=dict(durable=dur[2],immediate=imm[2],neutral=standard[2]),
                                  baseline_max_error_vs_archived_scores=result['baseline_max_abs_error']))

if __name__=='__main__':
    check()
