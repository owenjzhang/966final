"""Check: IO score is insensitive to grid resolution (0.5 deg vs 0.25 deg vs 1 deg)."""
import sys; sys.path.insert(0, '.')
import core
from core import *
T, B = load(); obs, hm, hsd = seq_arrays(T)
res = {}
for n in (360, 720, 1440):
    core.N = n; core.DX = 360 / n; core.X = np.arange(n) * core.DX
    core.FK_LO, core.FK_HI, core.FK_Q = core.F(core.wn_kernel(10.)), core.F(core.wn_kernel(30.)), core.F(core.wn_kernel(15.))
    core.FB30, core.FB60 = core.F(core.box_kernel(30)), core.F(core.box_kernel(60))
    core.IF = lambda z, n=n: np.fft.irfft(z, n, axis=-1)
    io = core.ideal_observer(obs)
    res[n] = io
    print(n, 'score', (points(io['loc'], io['large'], obs).sum(1) + 110).mean(),
          'expected', (expected_points_true(io['loc'], io['large'], hm, hsd).sum(1) + 110).mean(), 'frac large', io['large'].mean())
print('width agreement 720 vs 1440', (res[720]['large'] == res[1440]['large']).mean(),
      'max |p_high| diff', np.abs(res[720]['p_high'] - res[1440]['p_high']).max(),
      'median |loc| diff', np.median(np.abs(cdiff(res[720]['loc'], res[1440]['loc']))))
