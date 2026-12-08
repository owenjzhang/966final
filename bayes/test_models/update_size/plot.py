"""Plot the five held-out directional tests in nats per 1,000 forecasts."""

import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(HERE / '.work' / 'matplotlib')
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib.pyplot as plt


LABELS = {
    'fixed': 'Fixed over / under exponents',
    'magnitude': 'Distance beyond the catching edge',
    'accumulating': 'Accumulating recent errors',
    'counterfactual': 'Change needed in the previous gain',
    'diagnostic': 'Confidence the miss reveals an error',
}

with (HERE / 'comparisons.csv').open() as src:
    rows = list(csv.DictReader(src))
fig, ax = plt.subplots(figsize=(8.1, 3.9), layout='constrained')
for i, row in enumerate(rows):
    gain, low, high = (1000 * float(row[k]) for k in ('gain', 'low', 'high'))
    ax.errorbar(gain, i, xerr=[[gain-low], [high-gain]], color='#155675',
                marker='o', markersize=6, capsize=3, linewidth=1.9)
ax.axvline(0, color='#484848', linestyle='--', linewidth=1)
ax.set_yticks(range(len(rows)), [LABELS[r['model']] for r in rows])
ax.invert_yaxis()
ax.set_ylim(len(rows) - .55, -.55)
ax.set_xlim(-.85, 1.45)
ax.set_xlabel('Held-out gain over ignoring the direction of the error\n(nats per 1,000 forecasts; positive favors the proposed direction)')
ax.set_title('Does a miss change the weight of the next beam?', loc='left', weight='bold', pad=14)
ax.grid(axis='x', color='#dddddd', linewidth=.6)
ax.set_axisbelow(True)
for side in ('top', 'right', 'left'):
    ax.spines[side].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.savefig(HERE / 'directional_gains.png', dpi=190, facecolor='white')
plt.close(fig)
