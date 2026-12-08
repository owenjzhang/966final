"""Plot the matched contrasts from the two cohorts' empirical fits."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def main():
    with TemporaryDirectory(dir=HERE) as config:
        os.environ['MPLCONFIGDIR'] = config
        os.environ['XDG_CACHE_HOME'] = config
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        result = json.loads((HERE / 'degrees' / 'results.json').read_text())
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharex=True, sharey=True)
        fig.subplots_adjust(left=.22, right=.98, top=.78, bottom=.30, wspace=.12)
        fig.suptitle('Does a near miss pull the next paddle farther toward the beam?',
                     fontsize=14, fontweight='medium', x=.5, y=.98)
        colors = ['#868e96', '#096c70']
        labels = ['Observed difference', 'Estimated difference at the edge']
        for ax, (cohort, title) in zip(axes, [('random-walk-env', 'Random walk'),
                                             ('change-point-env', 'Change point')]):
            ax.axvline(0, color='#6a737d', lw=.9)
            for name, offset, color in zip(['5 raw stratum', '5 adjusted stratum'],
                                            [.09, -.09], colors):
                for y, readout in [(1, 'first'), (0, 'second')]:
                    row = result[cohort]['fits'][name][readout]
                    low, high = row['ci']
                    ax.hlines(y + offset, low, high, colors=color, lw=2)
                    ax.plot(row['estimate'], y + offset, 'o', color=color, ms=6)
            ax.set_title(title, fontsize=12)
            ax.set_xlim(-20, 20)
            ax.set_ylim(-.5, 1.5)
            ax.set_xticks([-20, -10, 0, 10, 20])
            ax.set_yticks([1, 0], ['Next paddle', 'One beam later'])
            ax.tick_params(length=0, labelsize=10)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#c7cbd0')
        fig.text(.60, .20, 'Miss minus catch movement toward the original beam (degrees)',
                 ha='center', fontsize=10)
        handles = [Line2D([0], [0], color=c, lw=2, marker='o', label=l)
                   for c, l in zip(colors, labels)]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .025),
                   ncol=2, frameon=False, fontsize=10)
        fig.savefig(HERE / 'matched_movement.png', dpi=180, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
