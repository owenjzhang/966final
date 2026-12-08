"""Build prepped human table + two null agents on the same beam sequences. Writes cache/*.pkl"""
from seqlib import *
import os, time
os.makedirs(f'{SEC}/cache', exist_ok=True)
T, B = load()
t0 = time.time()
H = prep(T)
G = fit_human_gains(T); G.to_csv(f'{SEC}/tables/null2_params.csv')
K = prep(sim_kalman(T))
D = prep(sim_human_delta(T, G, seed=1))
for name, X in [('human', H), ('kalman', K), ('delta', D)]:
    X.to_pickle(f'{SEC}/cache/{name}.pkl')
print('done', time.time() - t0)
print(G.describe().round(3))
for name, X in [('human', H), ('kalman', K), ('delta', D)]:
    print(name, 'hit', X.hit.mean().round(3), 'nomove', (1 - X.moved.mean()).round(3), '|err|', X.err_mean.abs().mean().round(2))
