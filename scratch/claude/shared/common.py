"""Shared loader, circular helpers and plotting style for the random-walk data overview.
Usage (from any section folder):
    import sys; sys.path.insert(0, '/Users/owenjz/Workspace/Docs/966/final/scratch/claude/shared')
    from common import *
    T, B = load()
"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = '/Users/owenjz/Workspace/Docs/966/final'
WORK = f'{ROOT}/scratch/claude'
SHARED = f'{WORK}/shared'

# ---------- data ----------
def load():
    """Returns (T, B): trial table (45,000 rows) and block table (450 rows)."""
    T = pd.read_csv(f'{SHARED}/rw_trials.csv')
    B = pd.read_csv(f'{SHARED}/rw_blocks.csv')
    return T, B

def load_events():
    """dict sub_id -> events dict (times in ms since page load)."""
    return json.load(open(f'{SHARED}/rw_events.json'))

def cdiff(a, b):
    """Signed circular difference a-b, in [-180, 180)."""
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0

def sem(x, axis=0):
    x = np.asarray(x, float)
    return np.nanstd(x, axis=axis, ddof=1) / np.sqrt(np.sum(~np.isnan(x), axis=axis))

def boot_ci(x, fn=np.mean, n=5000, seed=0, q=(2.5, 97.5)):
    """Bootstrap CI of fn over the entries of x (use with per-subject values, n=30)."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    return np.percentile(np.array([fn(x[i]) for i in idx]), q)

# ---------- semantic colours (use these roles everywhere; never recolour by rank) ----------
C = dict(
    lo='#2a78d6',      # low-variance regime (generative SD 10)   -> blue
    hi='#eb6834',      # high-variance regime (generative SD 30)  -> orange
    small='#008300',   # small paddle (60 deg)                    -> green
    large='#e87ba4',   # large paddle (120 deg)                   -> magenta
    human='#0b0b0b',   # participants / data                      -> ink
    ideal='#1baf7a',   # ideal observer / normative benchmark     -> aqua
    alt='#6250d6',     # a second model / comparison series       -> violet
    kbd='#6250d6',     # keyboard participants                    -> violet
    mouse='#eda100',   # mouse / touchpad participants            -> yellow
    hmean='#6250d6',   # generative mean trace in raw time-series -> violet
    obs='#52514e',     # observations (beams) in raw time-series  -> grey dots
    paddle='#eb6834',  # paddle band in raw time-series           -> orange (as in the paper)
    grey='#8a8985', light='#d9d8d3', ink='#0b0b0b', ink2='#52514e',
    good='#0ca30c', bad='#d03b3b',
)
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']  # fixed order
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#f3f7fd', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div_br', ['#184f95', '#3987e5', '#9ec5f4', '#f0efec', '#f0a9a8', '#e34948', '#9b2222'])

FULL_W, HALF_W = 6.5, 3.2   # inches; figures are included in the PDF at natural size (text width = 6.5in)

def set_style():
    plt.rcParams.update({
        'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
        'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'legend.fontsize': 7.5, 'legend.frameon': False, 'figure.titlesize': 9,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#8a8985', 'axes.linewidth': 0.6, 'axes.labelcolor': '#0b0b0b',
        'xtick.color': '#52514e', 'ytick.color': '#52514e', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'text.color': '#0b0b0b',
        'axes.grid': True, 'grid.color': '#e9e8e3', 'grid.linewidth': 0.5, 'grid.linestyle': '-', 'axes.axisbelow': True,
        'lines.linewidth': 1.4, 'lines.markersize': 3.5, 'patch.linewidth': 0,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'figure.constrained_layout.use': True,
    })

def save(fig, path_no_ext):
    """Save figure as vector PDF and a PNG preview. Rasterize dense scatters yourself (rasterized=True)."""
    fig.savefig(path_no_ext + '.pdf'); fig.savefig(path_no_ext + '.png', dpi=200); plt.close(fig)

def panel_label(ax, s, dx=-0.02, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')

set_style()
