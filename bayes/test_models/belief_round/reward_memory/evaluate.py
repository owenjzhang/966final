"""Training-only matched comparison of recursive and one-step reward weighting."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[2]
WORK = HERE / '.work'
WORK.mkdir(exist_ok=True)
for key in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
for key in ('TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME', 'CLANG_MODULE_CACHE_PATH'):
    os.environ[key] = str(WORK)
sys.dont_write_bytecode = True
sys.path.insert(0, str(BAYES))
import numpy as np
from scipy.special import erf, i0e, expit
from core import engine
engine.BUILD_DIR = WORK
ARCH = BAYES / 'test_models/visible_target/author_gain'
BETAS = [1.] + [2. ** (j/2) for j in range(-4, 5) if j]
ARMS = ('durable', 'immediate')
FOLD = np.arange(15) % 5


def write(filename, data):
    filename.write_text(json.dumps(data, allow_nan=False, indent=1) + '\n')


@lru_cache(None)
def native():
    dll = WORK / 'history.dylib'
    src = HERE / 'history.cpp'
    if not dll.exists() or max(p.stat().st_mtime for p in [src, *(BAYES/'core'/v for v in engine.SOURCES)]) > dll.stat().st_mtime:
        subprocess.run([*engine.COMPILE, '-fno-access-control', '-I', str(BAYES/'core'), str(src), '-o', str(dll)], check=True)
    call = ctypes.CDLL(str(dll)).histories
    arr = lambda typ: np.ctypeslib.ndpointer(typ, flags='C_CONTIGUOUS')
    call.argtypes = [arr(np.float64), arr(np.uint8), ctypes.c_int, ctypes.c_int,
                     ctypes.c_double, ctypes.c_double, arr(np.float64), arr(np.float64)]
    call.restype = None
    return call


def histories(obs, hit, sd, beta):
    out = np.empty((2, *obs.shape))
    native()(np.ascontiguousarray(obs), np.ascontiguousarray(hit, np.uint8), *obs.shape, sd, beta, *out)
    assert np.isfinite(out).all()
    return out


def response(obs, paddle, gate, theta):
    move = engine.circ_diff(paddle[:,1:], paddle[:,:-1])
    error = abs(engine.circ_diff(obs[:,:-1], paddle[:,:-1]))
    scale = gate['sigma_resp'] * np.sqrt(2.)
    chance = (1.-gate['p_stay_lapse']) * erf(error/scale) / erf(180./scale)
    logmove = np.full_like(chance, -np.inf)
    np.log(chance, out=logmove, where=chance>0.)
    def vm(error, k):
        return k * (np.cos(np.deg2rad(error))-1.) - np.log(360. * i0e(k))
    stay = np.log1p(-chance) + vm(move, 3283.)
    a, b, w1, w2, mixture = theta
    assert a == b
    k1, k2 = 3283. / (1. + np.exp(2.*np.array([w1,w2])))
    mix = expit(mixture) if mixture >= -25 else 0.
    def score(aim):
        residual = move - a*engine.circ_diff(aim[..., :-1], paddle[:, :-1])
        landing = vm(residual, k1)
        if mix:
            landing = np.logaddexp(np.log1p(-mix)+landing, np.log(mix)+vm(residual, k2))
        return np.logaddexp(stay, logmove+landing)
    return score


@lru_cache(None)
def inputs():
    data = engine.load_data()
    obsfit = json.loads((ARCH/'observer_results.json').read_text())['subjects']
    gatefit = json.loads((BAYES/'models/constant_noise/results.json').read_text())['subjects']
    assert data.ids == [s['subject'] for s in obsfit] == [s['subject'] for s in gatefit]
    return data, obsfit, gatefit


def subject(i):
    data, obsfit, gatefit = inputs()
    obs, paddle, hit = data.obs[i], data.paddle[i], data.hit[i]
    # Across folds only the actual candidate sensory SD and beta change the filter.
    @lru_cache(None)
    def targets(sd, beta):
        return histories(obs, hit, sd, beta)
    saved = {k:np.empty((15,99)) for k in (*ARMS, 'durable_at_immediate', 'baseline',
                                           'aim_durable_at_immediate', 'aim_immediate')}
    folds = []
    for f, old in enumerate(obsfit[i]['folds']):
        test = FOLD == f
        assert np.flatnonzero(test).tolist() == old['test_blocks'] == gatefit[i]['folds'][f]['test_blocks']
        gate = gatefit[i]['folds'][f]['params']
        best = {k:None for k in (*ARMS, 'baseline')}
        for row in old['training_profile']:
            sd = row['sd']
            nuisance = row['one_gain_two_widths']
            score = response(obs,paddle,gate,nuisance['theta'])
            for beta in BETAS:
                logs = score(targets(sd,beta))
                train = logs[:,~test].sum(axis=(1,2))
                penalized = train - 2.*np.log(beta)**2
                if beta == 1.:
                    assert abs(train[0] - nuisance['train_ll']) < 2e-7
                for j,arm in enumerate(ARMS):
                    def update(label):
                        if best[label] is None or penalized[j] > best[label]['objective'] + 1e-9:
                            best[label] = dict(sd=sd, beta=beta, theta=nuisance['theta'], train_ll=train[j], objective=penalized[j])
                    update(arm)
                    if j==0 and beta==1.:
                        update('baseline')
        for j,arm in enumerate((*ARMS, 'baseline')):
            spec = best[arm]
            aim = targets(spec['sd'],spec['beta'])
            logs = response(obs,paddle,gate,spec['theta'])(aim)
            saved[arm][test] = logs[min(1,j),test]
            if arm == 'immediate':
                saved['durable_at_immediate'][test] = logs[0,test]
                saved['aim_durable_at_immediate'][test] = aim[0,test,:-1]
                saved['aim_immediate'][test] = aim[1,test,:-1]
            spec['heldout_nll'] = -saved[arm][test].mean()
        assert abs(best['baseline']['heldout_nll']-old['one_gain_two_widths']['heldout_loss']) < 1e-8
        folds.append(dict(fold=f,test_blocks=old['test_blocks'],gate=gate,models=best))
    np.savez_compressed(WORK/f'{i:02}.npz',**saved)
    write(WORK/f'{i:02}.json',dict(subject=data.ids[i],folds=folds))
    print(f'{i+1}/30', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    p.add_argument('--person',type=int)
    args=p.parse_args()
    for i in ([args.person] if args.person is not None else range(30)):
        if not (args.resume and (WORK/f'{i:02}.json').exists()):
            subject(i)
