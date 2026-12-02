"""Decision-rule criterion 3: FedCLASP's automatic mode against the 3D federated baselines (nnU-Net ResEnc-M trained by
FedAvg / ConDistFL on the same sites, partial labels and split). Met only if, against BOTH, FedCLASP is better on the
structures not annotated at the scan's own site (95% CI above 0) and non-inferior overall (CI low above -0.02).
Same definitions as phase2_summary.py: Dice per patient over structures with gt_voxels > 0, seeds averaged per patient,
Wilcoxon, bootstrap 95% CI, Holm within each table; its own family. Each 3D arm is compared on the seeds it has been
evaluated for, with FedCLASP on the same seeds. Usage (repo dir): python crit3.py"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
from phase2_summary import annotate, fmt, holm, load, patient, versus  # noqa: E402
from train import resolve_label_sets  # noqa: E402

R = 'results/phase1'
NAMES = [n for n, _ in sorted(json.loads(Path('data/prepared/classes.json').read_text(encoding='utf-8')).items(),
                              key=lambda kv: kv[1])]
SPEC = json.loads(Path(R, 'SA_fedclasp_s0', 'run', 'config.json').read_text(encoding='utf-8'))['federated']['label_sets']
MODE = {'SA_fedclasp': 'auto', 'SA3D_fedavg': 'nnunet', 'SA3D_condist': 'nnunet'}
MARGIN = 0.02
pd.set_option('display.width', 250)


def vols(arm):
    """{seed: metrics_volume with `labelled` from the S-A label sets} for the evaluated seeds."""
    out = {}
    for s in range(3):
        v = load(R, f'{arm}_s{s}')['volumes']
        if v is not None:
            out[s] = annotate(v, resolve_label_sets(SPEC, sorted(set(v.site)), NAMES), {})
    return out


def verdict(overall, hidden):
    """Criterion 3 for one 3D arm from the two versus() rows (FedCLASP - 3D)."""
    return overall['95% CI low'] > -MARGIN and hidden['95% CI low'] > 0


assert verdict({'95% CI low': -0.01}, {'95% CI low': 0.001}) and not verdict({'95% CI low': -0.03}, {'95% CI low': 0.1})
assert not verdict({'95% CI low': 0.05}, {'95% CI low': -0.001})

if __name__ == '__main__':
    V = {a: vols(a) for a in MODE}
    print('evaluated seeds:', {a: sorted(v) for a, v in V.items()})
    rows, met = {}, {}
    for arm in ('SA3D_fedavg', 'SA3D_condist'):
        seeds = sorted(set(V[arm]) & set(V['SA_fedclasp']))
        if not seeds:
            print(f'{arm}: no evaluated seed yet')
            continue
        res = {}
        for label, where in (('overall', {}), ('not annotated', {'labelled': 'not annotated'}),
                             ('annotated', {'labelled': 'annotated'})):
            ref = patient([V['SA_fedclasp'][s] for s in seeds], 'auto', **where)
            other = patient([V[arm][s] for s in seeds], 'nnunet', **where)
            res[label] = versus(ref, {f'{arm} (seeds {seeds})': other}).iloc[0]
            rows.setdefault(label, []).append(res[label].rename(f'SA_fedclasp − {arm} (seeds {",".join(map(str, seeds))})'))
        met[arm] = verdict(res['overall'], res['not annotated'])
        print(f"\n{arm}: FedCLASP auto {fmt([patient([V['SA_fedclasp'][s]], 'auto').mean() for s in seeds])}, "
              f"3D {fmt([patient([V[arm][s]], 'nnunet').mean() for s in seeds])} (Dice per patient, per seed)")
    for label, rs in rows.items():
        t = pd.DataFrame(rs)
        t['p (Holm)'] = holm(t['p (Wilcoxon)'])  # over the 3D arms in this table
        print(f'\nauto FedCLASP − 3D, structures: {label}')
        print(t.round(4).to_string())
    print('\ncriterion 3 (non-inferior overall, margin 0.02, and better on not-annotated structures):',
          {a: 'MET' if m else 'NOT met' for a, m in met.items()},
          '-> overall:', 'MET' if met and all(met.values()) and len(met) == 2 else 'NOT met (or not all arms in yet)')
