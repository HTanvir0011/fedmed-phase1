"""LaTeX rows for the Supplementary Information tables, computed from saved outputs only.
S2 is recomputed here from results/phase1/<run>/eval/metrics_volume.csv with the same per-patient definition as the
main tables (phase2_summary.patient: macro mean over structures with gt_voxels > 0). Writes notes/tables/supp_*.tex.
Usage (repo dir): <nnv python> paper_springer/figures_src/make_supp_tables.py"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # the repository
sys.path.insert(0, str(ROOT))
from phase2_summary import load, patient  # noqa: E402

R = ROOT / 'results'
NOTES = ROOT / 'paper_springer' / 'notes'
OUT = NOTES / 'tables'
OUT.mkdir(parents=True, exist_ok=True)


def pm(vals, nd=3):
    v = [x for x in vals if x == x]
    if len(v) == 1:
        return f'{v[0]:.{nd}f}'
    return f'{np.mean(v):.{nd}f} $\\pm$ {np.std(v, ddof=1):.{nd}f}'


def dci(d, lo, hi, nd=3):
    f = lambda x: f'{x:+.{nd}f}'.replace('+-', '-').replace('-', '$-$')  # noqa: E731
    return f'{f(d)} [{f(lo)}, {f(hi)}]'


def pfmt(p):
    p = float(p)
    if p == 0 or p < 1e-4:
        return '$<$0.0001'
    return f'{p:.4f}'


# ---------------------------------------------------------------- S2: preliminary prompted study (Phase 1)
def supp_phase1():
    rows = [('E0_frozen', 'SAM ViT-B, frozen', '0'), ('MedSAM', 'MedSAM (ViT-B), frozen', '0'),
            ('E1_attn', 'LoRA in attention Q, V', '294,912'), ('E2_mlp', 'LoRA in MLP', '737,280'),
            ('E3_dual', 'LoRA in attention and MLP (used)', '1,032,192'), ('E4_dual_r4', 'as E3, rank 4', '516,096'),
            ('E4_dual_r16', 'as E3, rank 16', '2,064,384'), ('FT_full', 'full fine-tuning', '93,729,252'),
            ('S1_fedavg', 'as E3, FedAvg over 3 sites, full labels', '1,032,192'),
            ('S1_local', 'as E3, local training per site', '1,032,192')]
    lines = []
    for stem, name, n in rows:
        runs = [stem] if stem in ('E0_frozen', 'MedSAM') else [f'{stem}_s{k}' for k in range(3)]
        cells = []
        for mode in ['oracle', 'shift20', 'box3d']:
            v = []
            for r in runs:
                x = load(R / 'phase1', r)['volumes']
                if x is not None and (x['mode'] == mode).any():
                    v.append(patient([x], mode).mean())
            cells.append(pm(v))
        lines.append(f'{name} & {n} & ' + ' & '.join(cells) + ' \\\\')
    for stem, name in [('nnUNet', 'nnU-Net ResEnc-M 3D, central, automatic'),
                       ('TotalSeg', 'TotalSegmentator 2.18 (public model), automatic$^{a}$')]:
        x = load(R / 'phase1', stem)['volumes']
        m = x['mode'].iloc[0]
        lines.append(f'{name} & -- & \\multicolumn{{3}}{{c}}{{{patient([x], m).mean():.3f}}} \\\\')
    (OUT / 'supp_phase1.tex').write_text('\n'.join(lines), encoding='utf-8')


# ---------------------------------------------------------------- S3: all S-A pairwise comparisons
def supp_pairs():
    t = pd.read_csv(R / 'phase2_summary/tables/table3_primary_endpoint.csv', index_col=0)
    nice = {'SA_fedavg': 'FedAvg', 'SA_local': 'Local', 'SA_central': 'Centralised', 'SA_fedprox': 'FedProx',
            'SA_naive': 'Naive', 'SA_menu': 'MENU-style', 'SA_condist': 'ConDist-style', 'SA_fedsa': 'FedSA-LoRA',
            'SA_ffa': 'FFA-LoRA', 'SA_iat': 'IAT', 'SA_fedclasp_norw': 'FedCLASP w/o reweighting'}
    lines = []
    for k, r in t.iterrows():
        other = k.split(' − ')[1]
        lines.append(f"FedCLASP $-$ {nice[other]} & {r['other Dice']:.3f} & "
                     f"{dci(r['mean Δ Dice'], r['95% CI low'], r['95% CI high'])} & {pfmt(r['p (Holm)'])} \\\\")
    (OUT / 'supp_pairs.tex').write_text('\n'.join(lines), encoding='utf-8')


# ---------------------------------------------------------------- S4: controls (compute, P2, P4, S-B P2)
def rows_of(txt, header):
    part = txt.split(header, 1)[1].split('\n\n', 1)[0].strip('\n').split('\n')[1:]
    out = []
    for ln in part:
        name = re.split(r'\s{2,}', ln.strip())[0]
        nums = re.findall(r'-?\d+\.\d+(?:e-?\d+)?|\b\d+\b', ln[len(name):])
        out.append((name, [float(x) for x in nums]))
    return out


def supp_controls():
    p4 = (NOTES / 'p4_cm_out.txt').read_text(encoding='utf-8')
    na = (NOTES / 'new_arms_out.txt').read_text(encoding='utf-8')
    p2 = (R / 'phase2_summary_sb_p2' / 'full339.txt').read_text(encoding='utf-8')
    lines = []

    def add(label, txt, header, flip=False):
        for name, v in rows_of(txt, header):
            n, ref, oth, d, lo, hi, p, ph = v[:8]
            if flip:
                d, lo, hi = -d, -hi, -lo
            lines.append(f'{label} & {name.replace("_", chr(92) + "_")} & {int(n)} & {dci(d, lo, hi)} & {pfmt(ph)} \\\\')

    cm = p4.split('## P4', 1)[0]
    add('Compute, all', cm, 'auto mode\n')
    add('Compute, annotated', cm, 'auto mode — structures annotated at the scan’s own site\n')
    add('Compute, not annotated', cm, 'auto mode — structures not annotated at the scan’s own site\n')
    p4b = p4.split('## P4', 1)[1].split('## Context', 1)[0]
    add('P4, all', p4b, 'auto mode\n')
    add('P4, not annotated', p4b, 'auto mode — structures not annotated at the scan’s own site\n')
    sa2 = na.split('## S-B personalised', 1)[0]
    add('S-A P2, all', sa2, 'auto mode\n')
    add('S-A P2, not annotated', sa2, 'auto mode — structures not annotated at the scan’s own site\n')
    add('S-B P2, all', p2, 'auto mode — all structures\n')
    add('S-B P2, hidden', p2, 'auto mode — structures hidden from the scan’s own site\n')
    (OUT / 'supp_controls.tex').write_text('\n'.join(lines), encoding='utf-8')


# ---------------------------------------------------------------- S5: decomposition and error categories by group
def supp_groups():
    d3 = pd.read_csv(R / 'phase2_dx/tables/dx3_by_group.csv')
    c2 = pd.read_csv(R / 'phase2_conf/tables/conf2_by_group.csv')
    G = ['ribs and vertebrae', 'musculoskeletal', 'neuro', 'thorax', 'thoracic_vessels', 'abdomen', 'abdominal_vessels']
    nice = {'ribs and vertebrae': 'Ribs and vertebrae', 'musculoskeletal': 'Other musculoskeletal', 'neuro': 'Brain and cord',
            'thorax': 'Thorax', 'thoracic_vessels': 'Thoracic vessels', 'abdomen': 'Abdomen',
            'abdominal_vessels': 'Abdominal vessels'}
    lines = []
    for g in G:
        a = d3[(d3.arm == 'FedCLASP') & (d3.group == g)].iloc[0]
        b = d3[(d3.arm == 'Centralised') & (d3.group == g)].iloc[0]
        e = c2[(c2.arm == 'FedCLASP') & (c2['mode'] == 'auto') & (c2.group == g)].iloc[0]
        f = c2[(c2.arm == 'Centralised') & (c2['mode'] == 'auto') & (c2.group == g)].iloc[0]
        box = a['box share'] / (a['presence share'] + a['box share'])
        boxc = b['box share'] / (b['presence share'] + b['box share'])
        lines.append(f"{nice[g]} & {a['auto']:.3f} & {a['auto_PB']:.3f} & {box:.0%} & {boxc:.0%} & "
                     f"{e['right structure']:.0f} & {e['neighbouring level']:.0f} & {e['another structure']:.0f} & "
                     f"{e['missed']:.0f} & {f['neighbouring level']:.0f} \\\\".replace('%', '\\%'))
    (OUT / 'supp_groups.tex').write_text('\n'.join(lines), encoding='utf-8')


# ---------------------------------------------------------------- S6: S-B per dataset and teacher reliability
def supp_sb():
    t6 = pd.read_csv(R / 'phase2_summary_sb_full/tables/tableSB6_fedclasp_minus_fedavg_by_site.csv', index_col=0)
    nice = {'amos': 'AMOS', 'kits23': 'KiTS23', 'pediatric': 'Pediatric-CT-SEG', 'totalseg': 'TotalSegmentator'}
    lines = [f"{nice[s]} & {int(r['patients'])} & {dci(r['mean Δ Dice'], r['95% CI low'], r['95% CI high'])} & "
             f"{pfmt(r['p (Holm)'])} \\\\" for s, r in t6.iterrows()]
    (OUT / 'supp_sb_sites.tex').write_text('\n'.join(lines), encoding='utf-8')
    p2 = (R / 'phase2_summary_sb_p2' / 'full339.txt').read_text(encoding='utf-8')
    part = p2.split('## Teacher reliability', 1)[1].split('\n\n', 1)[0].strip('\n').split('\n')[2:]
    tl = []
    for ln in part:
        name = re.split(r'\s{2,}', ln.strip())[0]
        rest = ln.strip()[len(name):]
        n = re.findall(r'\b\d+\b', rest)[0]
        dice = re.findall(r'\d\.\d{3}', rest)[0]
        ci_ = re.findall(r'\[[^\]]+\]', rest)[0]
        prec = re.findall(r'(\d\.\d{3}) ± (\d\.\d{3})', rest)[0]
        tl.append(f'{name} & {n} & {dice} {ci_} & {prec[0]} \\\\')
    (OUT / 'supp_teacher.tex').write_text('\n'.join(tl), encoding='utf-8')


# ---------------------------------------------------------------- S1 extra: compute per arm
def supp_compute():
    arms = [('SA_central', 'Centralised'), ('SA_local', 'Local (3 site models)'), ('SA_fedavg', 'FedAvg'),
            ('SA_fedavg_cm', 'FedAvg, compute-matched'), ('SA_fedprox', 'FedProx'), ('SA_naive', 'Naive'),
            ('SA_menu', 'MENU-style'), ('SA_condist', 'ConDist-style'), ('SA_fedsa', 'FedSA-LoRA'), ('SA_ffa', 'FFA-LoRA'),
            ('SA_iat', 'IAT'), ('SA_fedclasp_norw', 'FedCLASP w/o reweighting'), ('SA_fedclasp', 'FedCLASP')]
    lines = []
    for stem, name in arms:
        hours, steps, params = [], [], []
        for k in range(3):
            d = R / 'phase1' / f'{stem}_s{k}' / 'run'
            s = json.loads((d / 'summary.json').read_text())
            hours.append(s.get('hours', np.nan))
            steps.append(s.get('steps', np.nan))
            params.append(json.loads((d / 'model_info.json').read_text()).get('trainable_params', np.nan)
                          if (d / 'model_info.json').exists() else np.nan)
        st = f"{int(steps[0]):,}" if steps[0] == steps[0] else '--'
        pr = f"{int(params[0]):,}" if params[0] == params[0] else '--'
        lines.append(f'{name} & {st} & {pr} & {pm(hours, 2)} \\\\')
    (OUT / 'supp_compute.tex').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    supp_phase1()
    supp_pairs()
    supp_controls()
    supp_groups()
    supp_sb()
    supp_compute()
    for f in sorted(OUT.glob('supp_*.tex')):
        print('====', f.name)
        print(f.read_text(encoding='utf-8'))
