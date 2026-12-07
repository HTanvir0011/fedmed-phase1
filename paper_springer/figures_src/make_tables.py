"""LaTeX table bodies for the manuscript and the supplement, generated from the saved result tables only.
Writes notes/tables/*.tex; their content is pasted into main.tex / supplementary.tex (the journal wants one .tex file).
Usage: <nnv python> make_tables.py"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # the repository
R = ROOT / 'results'
NOTES = ROOT / 'paper_springer' / 'notes'
OUT = NOTES / 'tables'
OUT.mkdir(parents=True, exist_ok=True)


def ms(cell, nd=3):
    m, s = str(cell).split('±')
    return f'{float(m):.{nd}f} $\\pm$ {float(s):.{nd}f}'


def m_only(cell, nd=3):
    return f"{float(str(cell).split('±')[0]):.{nd}f}"


def fmt_p(p):
    p = float(p)
    if p < 1e-3:
        e = int(f'{p:.0e}'.split('e')[1])
        return f'$<10^{{{e + 1}}}$' if p > 0 else '$<10^{-15}$'
    return f'{p:.3f}'


def dci(d, lo, hi, nd=3):
    return f'{d:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]'.replace('+-', '-')


ARMS_SA = [('SA_central', 'Centralised (pooled data)', 'bound'), ('SA_local', 'Local (no federation)', 'bound'),
           ('SA_fedavg', 'FedAvg~\\cite{mcmahan2017fedavg}', 'fed'), ('SA_fedprox', 'FedProx~\\cite{li2020fedprox}', 'fed'),
           ('SA_naive', 'Naive partial labels', 'fed'), ('SA_menu', 'MENU-style (ours)', 'pl'),
           ('SA_condist', 'ConDist-style (ours)', 'pl'), ('SA_fedsa', 'FedSA-LoRA~\\cite{guo2025fedsalora}', 'pers'),
           ('SA_ffa', 'FFA-LoRA~\\cite{sun2024ffalora}', 'pers'), ('SA_iat', 'IAT', 'pers'),
           ('SA_fedclasp_norw', 'FedCLASP w/o reweighting', 'ours'), ('SA_fedclasp', '\\textbf{FedCLASP}', 'ours')]


def table_sa():
    t2 = pd.read_csv(R / 'phase2_summary/tables/table2_main.csv', index_col=0)
    t4 = pd.read_csv(R / 'phase2_summary/tables/table4_partial_labels.csv', index_col=0)
    best = {c: max(float(str(t2.loc[a, c]).split('±')[0]) for a, *_ in ARMS_SA if a not in ('SA_central', 'SA_local'))
            for c in ['auto Dice', 'oracle Dice', 'box3d Dice']}
    rows = []
    last = None
    for a, name, kind in ARMS_SA:
        if last is not None and kind != last and kind in ('fed', 'ours'):
            rows.append('\\midrule')
        last = kind
        cells = [name]
        for c in ['auto Dice', 'auto NSD']:
            cells.append(ms(t2.loc[a, c]))
        cells.append(ms(t4.loc[a, 'auto: not annotated']))
        cells.append(m_only(t2.loc[a, 'auto false-positive structures / scan'], 1))
        cells.append(m_only(t2.loc[a, 'auto missed structures / scan'], 1))
        cells.append(ms(t2.loc[a, 'box3d Dice']))
        cells.append(ms(t2.loc[a, 'oracle Dice']))
        rows.append(' & '.join(cells) + ' \\\\')
    (OUT / 'tab_sa_main.tex').write_text('\n'.join(rows), encoding='utf-8')


def table_sb():
    t1 = pd.read_csv(R / 'phase2_summary_sb_full/tables/tableSB1_main.csv', index_col=0)
    t2 = pd.read_csv(R / 'phase2_summary_sb_full/tables/tableSB2_auto_dice_by_site.csv', index_col=0)
    t3 = pd.read_csv(R / 'phase2_summary_sb_full/tables/tableSB3_fedclasp_vs_arms.csv', index_col=0)
    arms = [('SB_central', 'Centralised (pooled data)'), ('SB_local', 'Local (no federation)'),
            ('SB_fedavg', 'FedAvg'), ('SB_menu', 'MENU-style (ours)'), ('SB_condist', 'ConDist-style (ours)'),
            ('SB_fedsa', 'FedSA-LoRA'), ('SB_iat', 'IAT'), ('SB_fedclasp_norw', 'FedCLASP w/o reweighting'),
            ('SB_fedclasp', '\\textbf{FedCLASP}')]
    rows = []
    for a, name in arms:
        if a in ('SB_fedavg', 'SB_fedclasp_norw'):
            rows.append('\\midrule')
        cells = [name, ms(t1.loc[a, 'auto Dice'])]
        cells += [m_only(t2.loc[a, s]) for s in ['totalseg', 'amos', 'kits23', 'pediatric']]
        cells.append(ms(t1.loc[a, 'oracle Dice']))
        key = f'SB_fedclasp − {a}'
        if key in t3.index:
            d, lo, hi = t3.loc[key, ['mean Δ Dice', '95% CI low', '95% CI high']]
            cells.append(dci(-d, -hi, -lo))
        else:
            cells.append('--')
        rows.append(' & '.join(cells) + ' \\\\')
    (OUT / 'tab_sb_main.tex').write_text('\n'.join(rows), encoding='utf-8')


def table_sites():
    d = json.loads((NOTES / 'data_tables.json').read_text())
    sa, sb, lab = d['sa_sites'], d['sb_counts'], d['labels']
    rows = []
    for k, name, pop in [('J', 'J (institution J)', None), ('other', 'O (other institutions)', None),
                         ('unknown', 'U (no institution recorded)', None)]:
        s = sa[k]
        vend = {'siemens': 'Siemens', 'ge': 'GE', 'philips': 'Philips', 'toshiba': 'Toshiba'}.get(s['top_vendor'], s['top_vendor'])
        rows.append(f"S-A & {name} & {s['train']:,} / {s['val']} / {s['test']} & {lab['P1'][k]['total']} & "
                    f"{s['age_median']:.0f} ({s['age_q1']:.0f}--{s['age_q3']:.0f}) & {vend} {s['top_vendor_share']:.0%} \\\\".replace('%', '\\%'))
    rows.append('\\midrule')
    for k, name, pop in [('totalseg', 'TotalSegmentator~\\cite{wasserthal2023totalsegmentator}', 'adults and children, mixed'),
                         ('amos', 'AMOS (CT)~\\cite{ji2022amos}', 'adults, abdominal CT'),
                         ('kits23', 'KiTS23~\\cite{kits23web}', 'adults, renal tumours'),
                         ('pediatric', 'Pediatric-CT-SEG~\\cite{jordan2022pediatric}', 'children')]:
        s = sb[k]
        rows.append(f"S-B & {name} & {s['train']:,} / {s['val']} / {s['test']} & {lab['SB'][k]['total']} & "
                    f"\\multicolumn{{2}}{{l}}{{{pop}}} \\\\")
    (OUT / 'tab_sites.tex').write_text('\n'.join(rows), encoding='utf-8')


def table_decision():
    crit = (NOTES / 'crit3_out.txt').read_text(encoding='utf-8')
    dx2 = pd.read_csv(R / 'phase2_dx/tables/dx2_decomposition.csv', index_col=0)
    bc = pd.read_csv(R / 'phase2_b3c/tables/b3_pred3d.csv', index_col=0)
    bf = pd.read_csv(R / 'phase2_b3f/tables/b3_pred3d.csv', index_col=0)
    d4 = pd.read_csv(R / 'phase2_dx/tables/dx4_auto3d.csv', index_col=0)
    sb3 = pd.read_csv(R / 'phase2_summary_sb_full/tables/tableSB3_fedclasp_vs_arms.csv', index_col=0)
    num = lambda s: [float(x) for x in re.findall(r'-?\d+\.\d+', s)]
    over = [ln for ln in crit.split('structures: overall', 1)[1].split('\n') if ln.startswith('SA_fedclasp − SA3D')]
    notann = [ln for ln in crit.split('structures: not annotated', 1)[1].split('\n') if ln.startswith('SA_fedclasp − SA3D')]
    out = {'box_share': dx2.loc['FedCLASP', 'box % of gap'], 'presence_share': dx2.loc['FedCLASP', 'presence % of gap'],
           'auto3d_closed': d4.loc['FedCLASP', '% of gap closed'],
           'b3f_closed': bf.loc['FedCLASP', '% of gap closed'], 'b3c_closed': bc.loc['FedCLASP', '% of gap closed'],
           'crit3_overall': [num(l)[-6:-3] for l in over], 'crit3_notann': [num(l)[-6:-3] for l in notann],
           'sb': list(sb3.loc['SB_fedclasp − SB_fedavg', ['mean Δ Dice', '95% CI low', '95% CI high']])}
    (OUT / 'decision.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    return out


if __name__ == '__main__':
    table_sa()
    table_sb()
    table_sites()
    print(json.dumps(table_decision(), indent=1))
    for f in sorted(OUT.glob('*.tex')):
        print('====', f.name)
        print(f.read_text(encoding='utf-8'))
