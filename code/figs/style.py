"""Shared figure style: validated categorical slots (dataviz reference palette, light mode), thin marks,
recessive axes. Contrast WARN on slots 2-5 -> every series also gets a marker and a legend/direct label."""
import matplotlib as mpl
SLOT = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
BLUE_RAMP = ['#b6d5f8', '#84b9f3', '#519ced', '#257de0', '#2370cd', '#1757ac', '#0f4a96', '#0e3d7e']  # ordinal (light->dark)
INK = '#1f1f1f'; INK2 = '#6b6b6b'; GRID = '#e6e6e6'; GRAY = '#b8b8b8'; LIGHT = '#dedede'
MARK = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
def apply():
    mpl.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5,
        'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.edgecolor': INK2,
        'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.4, 'lines.markersize': 4.5,
        'axes.grid': False, 'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
def panel_label(ax, s):
    ax.text(0.0, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def ramp(n):
    """n ordinal colours spread evenly over BLUE_RAMP[1:] (the lightest step is too pale for lines)."""
    if n == 1: return [BLUE_RAMP[4]]
    return [BLUE_RAMP[1 + round(j * 6 / (n - 1))] for j in range(n)]
