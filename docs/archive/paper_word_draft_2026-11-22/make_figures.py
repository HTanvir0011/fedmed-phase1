"""Figures of the FedCLASP manuscript, drawn at print size for a Springer Nature two-column page (column 84 mm, page
174 mm; text 7-8 pt) from the saved statistics tables (results/phase2_summary, results/phase2_summary_sb).
python paper/make_figures.py  ->  paper/figures/fig*.png (600 dpi) + .pdf"""
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SA, SB = ROOT / 'results' / 'phase2_summary' / 'tables', ROOT / 'results' / 'phase2_summary_sb' / 'tables'
OUT = Path(__file__).resolve().parent / 'figures'
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
NAMES = {'fedclasp': 'FedCLASP', 'fedclasp_norw': 'FedCLASP w/o reweighting', 'fedavg': 'FedAvg', 'fedprox': 'FedProx',
         'menu': 'Label-aware avg. (MENU)', 'condist': 'Distillation (ConDist)', 'naive': 'FedAvg-naive', 'fedsa': 'FedSA-LoRA',
         'ffa': 'FFA-LoRA', 'iat': 'IAT', 'local': 'Local only', 'central': 'Centralised'}
TINT = {'site': '#DCEBF7', 'server': '#EDE7F6', 'infer': '#D5EFE5', 'grey': '#F2F2F2', 'warm': '#FCE9C8'}
EDGE = {'site': '#0072B2', 'server': '#6A51A3', 'infer': '#009E73', 'grey': '0.45', 'warm': '#E69F00'}


def mean_sd(s):
    m = re.match(r'\s*([-\d.]+)(?:\s*±\s*([-\d.]+))?', str(s))
    return (float(m.group(1)), float(m.group(2) or 0)) if m else (float('nan'), 0.0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=600)
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)
    print('wrote', name)


def box(ax, x, y, w, h, text, kind, size=7.2, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=TINT[kind], ec=EDGE[kind], lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, linespacing=1.2, fontweight=weight)


def arrow(ax, p0, p1, text=None, dy=1.0):
    ax.annotate('', p1, p0, arrowprops=dict(arrowstyle='-|>', lw=0.7, color='0.25', mutation_scale=7, shrinkA=0, shrinkB=0))
    if text:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, text, ha='center', va='bottom', fontsize=6.8, style='italic',
                color='0.25')


def overview():
    W, H = 174, 92
    fig, ax = plt.subplots(figsize=(W * MM, H * MM))
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis('off')
    fig.subplots_adjust(0, 0, 1, 1)
    ax.text(29, H - 3, 'Sites (data stay local)', ha='center', fontsize=8, fontweight='bold')
    ax.text(88, H - 3, 'Server (each round)', ha='center', fontsize=8, fontweight='bold')
    ax.text(148, H - 3, 'Deployment (no human prompt)', ha='center', fontsize=8, fontweight='bold')
    sites = [('Site 1', 'annotates musculoskeletal,\nneuro and thoracic structures'),
             ('Site 2', 'annotates abdominal organs\nand vessels'),
             ('Site 3', 'annotates abdomen and thorax')]
    for k, (name, labels) in enumerate(sites):
        y = 70 - k * 15
        box(ax, 2, y, 54, 12.5, f'{name}: {labels}', 'site', size=6.9)
    box(ax, 2, 5, 54, 21,
        'Local training (100 steps)\n'
        'frozen SAM ViT-B + encoder LoRA + decoder LoRA\n'
        'class token $t_c$ per structure, presence head\n'
        'loss on annotated structures only (C1),\n'
        'weighted by $1/\\pi_c$ (C2), plus distillation of\n'
        'unannotated ones from the round\'s model (C3)', 'grey', size=6.6)
    box(ax, 66, 52, 44, 22, 'LoRA factors:\nsample-weighted FedAvg\n(all sites)', 'server', size=7)
    box(ax, 66, 22, 44, 24, 'Class tokens $t_c$ and\npresence queries:\naveraged only over the sites\nthat annotate class $c$ (C2)',
        'server', size=7)
    box(ax, 66, 5, 44, 12, 'Global model = teacher\nfor the next round (C3)', 'server', size=7)
    ax.plot([57.5, 59, 59, 57.5], [82.5, 82.5, 40, 40], color='0.25', lw=0.7)  # bracket around the three sites
    arrow(ax, (59, 63), (66, 63), 'updates', dy=0.8)
    arrow(ax, (59, 44), (66, 34))
    arrow(ax, (66, 11), (56, 15.5), 'global model', dy=-4.2)
    arrow(ax, (110, 63), (120, 63))
    box(ax, 120, 52, 52, 22, 'Stage 1: one encoder pass per slice;\neach token gives a presence score\n'
                             '($p_c > 0.3$) and a coarse 64 x 64 map\n-> one box per detected structure', 'infer', size=6.8)
    box(ax, 120, 22, 52, 22, 'Stage 2: SAM decodes token + box;\neach pixel takes the class with the\nhighest positive logit '
                             '-> label map\nof up to 117 structures', 'infer', size=6.8)
    arrow(ax, (146, 52), (146, 44))
    box(ax, 120, 5, 52, 12, 'Evaluated on 109 (S-A) and 160 (S-B)\nheld-out CT scans', 'warm', size=6.8)
    arrow(ax, (88, 22), (88, 17))
    save(fig, 'fig1_overview')


def forest():
    sa = pd.read_csv(SA / 'table3_primary_endpoint.csv', index_col=0)
    sb = pd.read_csv(SB / 'tableSB3_fedclasp_vs_arms.csv', index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 62 * MM), layout='constrained')
    for ax, t, title, pre in ((axes[0], sa, 'a  S-A: TotalSegmentator sites, protocol P1', 'SA_'),
                              (axes[1], sb, 'b  S-B: four public CT datasets', 'SB_')):
        t = t.copy()
        t['arm'] = [re.sub(rf'^{pre}fedclasp − {pre}', '', i) for i in t.index]
        t = t.sort_values('mean Δ Dice')
        y = range(len(t))
        col = ['#B2182B' if hi < 0 else '#2166AC' if lo > 0 else '0.4' for lo, hi in zip(t['95% CI low'], t['95% CI high'])]
        for yy, (d, lo, hi), c in zip(y, t[['mean Δ Dice', '95% CI low', '95% CI high']].to_numpy(), col):
            ax.errorbar([d], [yy], xerr=[[d - lo], [hi - d]], fmt='o', ms=3.2, color=c, elinewidth=1.0, capsize=1.8)
        ax.axvline(0, color='0.5', lw=0.6, ls='--')
        ax.set_yticks(list(y), [NAMES.get(a, a) for a in t['arm']])
        ax.set_xlabel('Difference in Dice per patient (95% CI)')
        ax.set_title(title, loc='left', fontweight='bold')
    save(fig, 'fig2_forest')


def partial_labels():
    t = pd.read_csv(SA / 'table4_partial_labels.csv', index_col=0)
    arms = ['SA_local', 'SA_fedsa', 'SA_iat', 'SA_naive', 'SA_ffa', 'SA_fedprox', 'SA_fedavg', 'SA_menu', 'SA_condist',
            'SA_fedclasp_norw', 'SA_fedclasp', 'SA_central']
    fig, ax = plt.subplots(figsize=(84 * MM, 80 * MM), layout='constrained')
    y = range(len(arms))
    for off, colname, color, lab in ((-0.18, 'auto: annotated', '#0072B2', 'annotated at the patient\'s site'),
                                     (0.18, 'auto: not annotated', '#E69F00', 'annotated only at other sites')):
        ms = [mean_sd(t.loc[a, colname]) for a in arms]
        ax.barh([i + off for i in y], [m for m, _ in ms], height=0.34, xerr=[s for _, s in ms], color=color,
                error_kw=dict(lw=0.6, capsize=1.2), label=lab)
    ax.set_yticks(list(y), [NAMES[a[3:]] for a in arms])
    ax.set_xlabel('Automatic Dice per patient')
    ax.set_xlim(0, 0.6)
    ax.legend(loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=1, title='Structures', title_fontsize=7)
    save(fig, 'fig3_partial_labels')


def sb_sites():
    t = pd.read_csv(SB / 'tableSB2_auto_dice_by_site.csv', index_col=0)
    arms = ['SB_local', 'SB_central', 'SB_fedavg', 'SB_menu', 'SB_condist', 'SB_fedclasp_norw', 'SB_fedclasp']
    sites = [('amos', 'AMOS'), ('kits23', 'KiTS23'), ('pediatric', 'Pediatric-\nCT-SEG'), ('totalseg', 'Total-\nSegmentator')]
    colors = ['0.75', '0.45', '#0072B2', '#56B4E9', '#009E73', '#CC79A7', '#D55E00']
    fig, ax = plt.subplots(figsize=(84 * MM, 74 * MM), layout='constrained')
    w = 0.8 / len(arms)
    for k, (a, c) in enumerate(zip(arms, colors)):
        ms = [mean_sd(t.loc[a, s]) for s, _ in sites]
        ax.bar([i - 0.4 + w * (k + 0.5) for i in range(len(sites))], [m for m, _ in ms], width=w, yerr=[s for _, s in ms],
               color=c, error_kw=dict(lw=0.5, capsize=1), label=NAMES[a[3:]])
    ax.set_xticks(range(len(sites)), [n for _, n in sites])
    ax.set_ylabel('Automatic Dice per patient')
    ax.set_ylim(0, 0.75)
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.3, handlelength=1.0, columnspacing=0.8)
    save(fig, 'fig4_sb_sites')


if __name__ == '__main__':
    overview()
    forest()
    partial_labels()
    sb_sites()
