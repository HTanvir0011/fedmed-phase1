"""The 26 Nov arms (revision plan), each question its own Holm family so the paper's corrections stay as they are:
(1) compute-matched FedAvg (26,000 steps = FedCLASP's wall-clock): is FedCLASP's gain only compute?
(2) domain-shift control P4 (S-B's label structure on S-A's single dataset): does FedCLASP still lose to FedAvg?
Same definitions as phase2_summary.py: Dice per patient over structures with gt_voxels > 0, seeds averaged per patient,
Wilcoxon over patients, bootstrap 95% CI, Holm within each table. Usage (repo dir): python p4_cm_arms.py"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
from phase2_summary import annotate, fmt, load, patient, versus  # noqa: E402
from train import resolve_label_sets  # noqa: E402

R = 'results/phase1'
NAMES = [n for n, _ in sorted(json.loads(Path('data/prepared/classes.json').read_text(encoding='utf-8')).items(),
                              key=lambda kv: kv[1])]
pd.set_option('display.width', 250)


def vols(arm, labelled=False):
    out = []
    for s in range(3):
        r = load(R, f'{arm}_s{s}')
        v = r['volumes']
        if v is None:
            continue
        if labelled:
            spec = r['config'].get('federated', {}).get('label_sets')
            v = annotate(v, resolve_label_sets(spec, sorted(set(v.site)), NAMES), {})
        out.append(v)
    return out


def show(title, arms, ref, others, labelled=False):
    V = {a: vols(a, labelled) for a in arms}
    print(f'\n## {title}')
    print(pd.DataFrame({a: {'seeds': len(v), 'auto Dice': fmt([patient([x], 'auto').mean() for x in v]),
                            'oracle Dice': fmt([patient([x], 'oracle').mean() for x in v])} for a, v in V.items()}).T)
    for where in ([{}, {'labelled': 'annotated'}, {'labelled': 'not annotated'}] if labelled else [{}]):
        t = versus(patient(V[ref], 'auto', **where), {a: patient(V[a], 'auto', **where) for a in others}, name=ref)
        print(f"\nauto mode{' — structures ' + where['labelled'] + ' at the scan’s own site' if where else ''}")
        print(t.round(4).to_string())


show('Compute-matched FedAvg (26,000 steps) against FedCLASP and FedAvg (20,000 steps)',
     ['SA_fedavg_cm', 'SA_fedclasp', 'SA_fedavg'], 'SA_fedavg_cm', ['SA_fedclasp', 'SA_fedavg'], labelled=True)
show('P4 (S-B label structure on S-A data): FedAvg against FedCLASP, FedCLASP without reweighting; central for reference',
     ['SA_fedavg_p4', 'SA_fedclasp_p4', 'SA_fedclasp_norw_p4', 'SA_central_p4'], 'SA_fedavg_p4',
     ['SA_fedclasp_p4', 'SA_fedclasp_norw_p4'], labelled=True)
show('Context, already in the paper: the same comparison on S-B (real federation)',
     ['SB_fedavg', 'SB_fedclasp', 'SB_fedclasp_norw'], 'SB_fedavg', ['SB_fedclasp', 'SB_fedclasp_norw'])
