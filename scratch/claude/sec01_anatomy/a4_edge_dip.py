"""Check for a deficit of beams landing just inside the small-paddle edge (seen in fig04d)."""
import pandas as pd, numpy as np, os
OUT = os.path.dirname(os.path.abspath(__file__))
R = pd.read_pickle(f'{OUT}/tables/_R.pkl')
for wv in [60, 120]:
    x = R.margin[R.betwid.round() == wv].values
    e = np.arange(-20, 20.01, 0.5); h = np.histogram(x, e)[0]; c = (e[:-1] + e[1:]) / 2
    p = np.polyfit(c, h, 3); fit = np.polyval(p, c); z = (h - fit) / np.sqrt(fit)
    i = np.argmin(np.abs(c + 0.25))
    print(f'width {wv}: bin [-0.5,0): observed {h[i]}, smooth fit {fit[i]:.1f}, z = {z[i]:.2f}; '
          f'bins (of {len(c)}) with |z| >= |z_edge|: {(np.abs(z) >= abs(z[i])).sum()}; most extreme other z: '
          f'{z[np.argsort(-np.abs(z))][:3].round(2)} at {c[np.argsort(-np.abs(z))][:3]}')
    # null: the same scan on 2000 Poisson draws from the fit -> how often is ANY bin as extreme
    rng = np.random.default_rng(0)
    mx = [np.max(np.abs((rng.poisson(fit) - fit) / np.sqrt(fit))) for _ in range(2000)]
    print(f'   P(max |z| over all {len(c)} bins >= {abs(z[i]):.2f}) under Poisson-around-fit = {np.mean(np.array(mx) >= abs(z[i])):.3f}')
    # per device
    for kb in [True, False]:
        y = R.margin[(R.betwid.round() == wv) & (R.kbd == kb)].values
        print(f'   kbd={kb}: [-0.5,0) {np.sum((y>=-0.5)&(y<0))}, mean of 4 neighbouring 0.5-deg bins '
              f'{np.mean([np.sum((y>=a)&(y<a+0.5)) for a in [-1.5,-1.0,0.0,0.5]]):.1f}')
