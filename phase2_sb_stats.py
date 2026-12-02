"""Phase 2 scenario S-B (real federation of four CT datasets): main table, per-site table and paired contrasts, from the
S-B runs' metrics_volume.csv, with the S-A summary's helpers (phase2_summary.py): Dice per patient = macro mean over the
patient's structures with gt_voxels > 0 (each scan is scored only on its own dataset's structures), averaged over seeds for
the paired tests; Wilcoxon signed-rank over patients with a bootstrap 95% CI of the mean difference, Holm within a table.

    python phase2_sb_stats.py      # -> results/phase2_summary_sb/tables/*.csv + *.md
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from phase2_summary import errors, finished, fmt, load, paired, patient, table, versus


def save(t, out, name):
    t.to_csv(out / f'{name}.csv')
    (out / f'{name}.md').write_text(t.to_markdown(), encoding='utf-8')
    print(f'\n## {name}\n{t.to_markdown()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='results/phase1')
    ap.add_argument('--out', default='results/phase2_summary_sb')
    ap.add_argument('--runs', default='configs/phase2_sb_runs.yaml')
    a = ap.parse_args()
    out = Path(a.out) / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    plan = yaml.safe_load(Path(a.runs).read_text(encoding='utf-8'))
    arms = {arm: [f'{arm}_s{s}' for s in plan['seeds']] for arm in plan['arms']}
    R = {e: load(a.results, e) for es in arms.values() for e in es}
    V = {arm: [R[e]['volumes'] for e in es] for arm, es in finished(R, arms).items()}  # evaluated seeds only

    t = table(V, {'auto Dice': ('auto', 'dice', {}), 'auto NSD': ('auto', 'nsd', {}),
                  'oracle Dice': ('oracle', 'dice', {}), 'oracle NSD': ('oracle', 'nsd', {})}).map(fmt)
    t.insert(0, 'seeds', [len(vs) for vs in V.values()])
    t.insert(1, 'test scans', [vs[0].subject.nunique() for vs in V.values()])
    t['auto false-positive structures / scan'] = [fmt([errors(v)[0].mean() for v in vs], 2) for vs in V.values()]
    t['auto missed structures / scan'] = [fmt([errors(v)[1].mean() for v in vs], 2) for vs in V.values()]
    save(t, out, 'tableSB1_main')

    sites = sorted(pd.concat([v.site for vs in V.values() for v in vs]).unique())
    save(table(V, {s: ('auto', 'dice', {'site': s}) for s in sites}).map(fmt), out, 'tableSB2_auto_dice_by_site')

    P = {arm: patient(vs, 'auto') for arm, vs in V.items()}
    save(versus(P['SB_fedclasp'], {k: p for k, p in P.items() if k != 'SB_fedclasp'}, name='SB_fedclasp'), out,
         'tableSB3_fedclasp_vs_arms')
    if 'SB_fedclasp_norw' in P:
        save(versus(P['SB_fedclasp_norw'], {k: P[k] for k in ('SB_fedclasp', 'SB_fedavg', 'SB_menu', 'SB_condist') if k in P},
                    name='SB_fedclasp_norw'), out, 'tableSB4_ablation_no_reweighting')
    save(versus(P['SB_fedavg'], {k: P[k] for k in ('SB_local', 'SB_central') if k in P}, name='SB_fedavg'), out,
         'tableSB5_federated_vs_bounds')

    rows = {}  # FedCLASP - FedAvg within each site (Holm across sites)
    for s in sites:
        n, d, lo, hi, p = paired(patient(V['SB_fedclasp'], 'auto', site=s), patient(V['SB_fedavg'], 'auto', site=s))
        rows[s] = {'patients': n, 'mean Δ Dice': d, '95% CI low': lo, '95% CI high': hi, 'p (Wilcoxon)': p}
    t6 = pd.DataFrame.from_dict(rows, orient='index')
    from phase2_summary import holm
    t6['p (Holm)'] = holm(t6['p (Wilcoxon)'])
    save(t6, out, 'tableSB6_fedclasp_minus_fedavg_by_site')


if __name__ == '__main__':
    main()
