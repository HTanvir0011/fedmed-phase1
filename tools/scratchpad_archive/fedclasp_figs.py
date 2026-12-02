# Figures for the FedCLASP proposal: python fedclasp_figs.py <out dir>
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
INK, MUTED, BLUE, ORANGE, GREEN, GREY, PURPLE = '#1f2933', '#52606d', '#2b6cb0', '#dd6b20', '#2f855a', '#cbd2d9', '#6b46c1'

# 1. Phase 1 evidence: prompt dependence and the paediatric gap (numbers from results/phase1, test split, 109 scans)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
modes = ['oracle\nbox', 'shift\n10 px', 'shift\n20 px', 'shift\n40 px', '3D box\nper scan']
dice = [0.892, 0.815, 0.719, 0.537, 0.586]
bars = a.bar(modes, dice, color=[BLUE] + [ORANGE] * 4, width=0.62)
for r, v in zip(bars, dice):
    a.text(r.get_x() + r.get_width() / 2, v + 0.015, f'{v:.3f}', ha='center', fontsize=7.5, color=INK)
a.axhline(0.885, color=GREEN, lw=1.2, ls='--')
a.text(4.45, 0.895, 'TotalSegmentator, automatic: 0.885', color=GREEN, fontsize=7.2, ha='right')
a.set(ylim=(0.4, 1.0), ylabel='Dice per patient (test, 109 scans)')
a.set_title('a  Dual-LoRA SAM depends on the box', loc='left', fontsize=9, color=INK, weight='bold')
groups, models = ['children (n = 20)', 'adults (n = 65)'], [('Dual-LoRA, oracle box', BLUE, [0.842, 0.909]),
                                                            ('FedAvg, oracle box', PURPLE, [0.834, 0.902]),
                                                            ('TotalSegmentator, automatic', GREEN, [0.719, 0.927])]
w = 0.26
for k, (name, color, vals) in enumerate(models):
    xs = [g + (k - 1) * w for g in range(2)]
    rs = b.bar(xs, vals, w, color=color, label=name)
    for r, v in zip(rs, vals):
        b.text(r.get_x() + r.get_width() / 2, v + 0.012, f'{v:.2f}', ha='center', fontsize=7, color=INK)
b.set_xticks(range(2), groups)
b.set(ylim=(0.6, 1.12), ylabel='Dice per patient', yticks=[0.6, 0.7, 0.8, 0.9, 1.0])
b.set_title('b  the paediatric gap', loc='left', fontsize=9, color=INK, weight='bold')
b.legend(frameon=False, fontsize=6.8, loc='upper left', bbox_to_anchor=(0, 1.0))
fig.savefig(OUT / 'fig_evidence.png', dpi=220, bbox_inches='tight')
plt.close(fig)


# 2. FedCLASP overview
def box(ax, x, y, w, h, title, body, color, size=7.2, bar=0.07):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012', fc='white', ec=color, lw=1.3))
    ax.add_patch(FancyBboxPatch((x, y + h - bar), w, bar, boxstyle='round,pad=0.008,rounding_size=0.012', fc=color, ec=color,
                                lw=1.3))
    ax.text(x + w / 2, y + h - bar / 2, title, ha='center', va='center', color='white', fontsize=size + 0.5, weight='bold')
    ax.text(x + w / 2, y + (h - bar) / 2, body, ha='center', va='center', color=INK, fontsize=size, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=MUTED, text=None):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=color, lw=1.2, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, color=color, fontsize=6.6, ha='center', va='center',
                bbox=dict(fc='white', ec='none', pad=0.5))


fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis('off')
sites = [('Site 1 · adults, CT', 'annotates 117 structures'), ('Site 2 · children, CT', 'annotates 29 organs'),
         ('Site 3 · adults, MRI', 'annotates 50 structures')]
for k, (t, l) in enumerate(sites):
    box(ax, 0.01, 0.70 - k * 0.30, 0.30, 0.25, t,
        f'{l}\nfrozen SAM ViT-B + LoRA\n+ class tokens; loss on\nits own labels only', BLUE, size=6.6)
box(ax, 0.36, 0.40, 0.29, 0.55, 'Local round (C1, C3)',
    'C1  class-token prompts\nbox drawn from a prompt mix:\ntight · shifted · loose 3D · none\n\n'
    'C2  loss of class c scaled by 1/π_c\n(π_c = share of data annotated for c)\n\n'
    'C3  distillation: the round\'s global\nmodel decodes the structures this\nsite does not annotate; the local\n'
    'model matches its soft masks', ORANGE, size=6.6)
box(ax, 0.70, 0.55, 0.29, 0.40, 'Server (C2)',
    'shared LoRA: sample-weighted mean\n\nclass token c: mean over the sites\nthat annotate c only\n\n'
    '→ unbiased for the union objective\n(Propositions 1 and 2)', PURPLE, size=6.6)
box(ax, 0.70, 0.03, 0.29, 0.40, 'Deployment (automatic)',
    'stage 1: every class token alone\n→ coarse mask → box\n\nstage 2: token + that box\n→ refined mask\n\n'
    'highest logit wins per pixel;\n3D consistency across slices', GREEN, size=6.6)
box(ax, 0.36, 0.03, 0.29, 0.30, 'Scenarios',
    'S-A  TotalSegmentator v3 sites,\nclinical partial-label protocols\n(full reference for every class)\n'
    'S-B  real federation: 4 countries,\nCT + MRI, adults + children', MUTED, size=6.6)
for k in range(3):
    arrow(ax, 0.31, 0.825 - k * 0.30, 0.36, 0.67 if k == 1 else (0.80 if k == 0 else 0.55))
arrow(ax, 0.65, 0.80, 0.70, 0.80, PURPLE, 'upload')
arrow(ax, 0.70, 0.60, 0.65, 0.60, PURPLE)
ax.text(0.675, 0.57, 'global', color=PURPLE, fontsize=6.6, ha='center', va='top')
arrow(ax, 0.845, 0.55, 0.845, 0.43, GREEN, 'final model')
fig.savefig(OUT / 'fig_fedclasp.png', dpi=220, bbox_inches='tight')
plt.close(fig)
print('figures written to', OUT)
