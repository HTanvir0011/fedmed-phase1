"""The arms added after the paper's tables, analysed as their own families so the published Holm corrections stay as they
are: S-A P2 (disjoint label sets: no structure annotated at two sites) and S-B personalised baselines (FedSA, IAT). Same definitions as
phase2_summary.py / phase2_sb_stats.py: Dice per patient over structures with gt_voxels > 0, seeds averaged per patient,
Wilcoxon over patients, bootstrap 95% CI, Holm within each table. Usage (repo dir): python new_arms.py"""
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
    for where in ([{}, {'labelled': 'not annotated'}] if labelled else [{}]):
        t = versus(patient(V[ref], 'auto', **where), {a: patient(V[a], 'auto', **where) for a in others}, name=ref)
        print(f"\nauto mode{' — structures not annotated at the scan’s own site' if where else ''}")
        print(t.round(4).to_string())


show('S-A P2 (disjoint label sets) against the main S-A arms',
     ['SA_fedclasp_p2', 'SA_fedavg_p2', 'SA_fedclasp', 'SA_fedavg'], 'SA_fedclasp_p2', ['SA_fedavg_p2'], labelled=True)
show('S-B personalised baselines', ['SB_fedsa', 'SB_iat', 'SB_fedavg', 'SB_fedclasp', 'SB_local'], 'SB_fedavg',
     ['SB_fedsa', 'SB_iat', 'SB_fedclasp'])
show('S-B FedSA and IAT against local training', ['SB_local', 'SB_fedsa', 'SB_iat'], 'SB_local', ['SB_fedsa', 'SB_iat'])
