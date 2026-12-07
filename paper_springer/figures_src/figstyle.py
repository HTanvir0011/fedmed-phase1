"""Shared figure style for the paper (Springer artwork rules): Arial 8 pt at final size, NPG palette, vector PDF with
TrueType fonts, widths 84 mm (one column) or 174 mm (full width). Every figure script imports this module."""
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
COL, FULL = 84 * MM, 174 * MM
ROOT = Path(__file__).resolve().parents[2]  # the repository
OUT = ROOT / 'paper_springer' / 'manuscript'

NPG = dict(red='#E64B35', cyan='#4DBBD5', teal='#00A087', navy='#3C5488', salmon='#F39B7F', greyblue='#8491B4',
           lteal='#91D1C2', dred='#DC0000', brown='#7E6148', beige='#B09C85')
INK, MUTED, GRID = '#222222', '#555555', '#D9D9D9'

# One colour and one marker per method, used in every figure. FedCLASP is always NPG red.
ARM = {
    'FedCLASP': (NPG['red'], 'o'), 'FedCLASP w/o reweighting': (NPG['salmon'], 'o'),
    'FedAvg': (NPG['navy'], 's'), 'FedAvg, compute-matched': (NPG['greyblue'], 's'),
    'FedProx': (NPG['greyblue'], 'v'), 'Naive': ('#8C8C8C', 'x'),
    'MENU-style': (NPG['cyan'], 'D'), 'ConDist-style': (NPG['lteal'], 'D'),
    'FedSA-LoRA': (NPG['brown'], '^'), 'FFA-LoRA': (NPG['beige'], '^'), 'IAT': (NPG['dred'], '^'),
    'Local': ('#4D4D4D', 'P'), 'Centralised': (NPG['teal'], '*'),
    'FedAvg-3D': (NPG['navy'], 'h'), 'ConDistFL-3D': (NPG['cyan'], 'h'), 'nnU-Net (central)': (NPG['teal'], 'h'),
}

# Run-name stems used in results/ -> display names
NAME = {'SA_fedclasp': 'FedCLASP', 'SA_fedclasp_norw': 'FedCLASP w/o reweighting', 'SA_fedavg': 'FedAvg',
        'SA_fedprox': 'FedProx', 'SA_naive': 'Naive', 'SA_menu': 'MENU-style', 'SA_condist': 'ConDist-style',
        'SA_fedsa': 'FedSA-LoRA', 'SA_ffa': 'FFA-LoRA', 'SA_iat': 'IAT', 'SA_local': 'Local', 'SA_central': 'Centralised'}
GROUP = {'musculoskeletal': 'Musculoskeletal', 'neuro': 'Brain and cord', 'thorax': 'Thorax',
         'thoracic_vessels': 'Thoracic vessels', 'abdomen': 'Abdomen', 'abdominal_vessels': 'Abdominal vessels',
         'ribs and vertebrae': 'Ribs and vertebrae'}


def setup():
    mpl.rcParams.update({
        'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
        'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.edgecolor': INK,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'savefig.dpi': 600, 'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'lines.linewidth': 1.0, 'grid.color': GRID, 'grid.linewidth': 0.4,
    })


def panel(ax, letter, x=-0.02, y=1.02):
    """Bold lower-case panel label (a), (b), ... at the top left of an axes."""
    ax.text(x, y, f'({letter})', transform=ax.transAxes, fontsize=8.5, fontweight='bold', ha='right', va='bottom')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(OUT.parent / 'figures_src' / 'png' / f'{name}.png', bbox_inches='tight', pad_inches=0.02, dpi=200)
    plt.close(fig)


def mean_sd(cell):
    """'0.3049 ± 0.0128' -> (0.3049, 0.0128)."""
    m, s = str(cell).split('±')
    return float(m), float(s)


def ci(cell):
    """'0.209 [0.188, 0.231]' -> (0.209, 0.188, 0.231)."""
    a, b = str(cell).split('[')
    lo, hi = b.rstrip(']').split(',')
    return float(a), float(lo), float(hi)
