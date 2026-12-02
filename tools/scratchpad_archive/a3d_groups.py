"""Ad hoc: where 3D self-prompting helps (seeds evaluated both ways). Per anatomical group, per-patient Dice per slice vs 3D,
and per-structure miss rate (structure in the scan, nothing predicted) and wrong-place rate (predicted, Dice < 0.1)."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, '.')
from phase2_dx_stats import groups
from phase2_summary import patient

g_of = groups('data/prepared/classes.json', 'configs/label_sets/groups.yaml')
for arm in ['SA_fedclasp', 'SA_fedavg']:
    seeds = [s for s in range(3) if (Path('results/phase2_a3d') / f'{arm}_s{s}' / 'metrics_volume.csv').exists()]
    dx = [pd.read_csv(f'results/phase2_dx/{arm}_s{s}/metrics_volume.csv') for s in seeds]
    a3 = [pd.read_csv(f'results/phase2_a3d/{arm}_s{s}/metrics_volume.csv') for s in seeds]
    dx = [v.assign(group=v.class_id.map(g_of)) for v in dx]
    a3 = [v.assign(group=v.class_id.map(g_of)) for v in a3]
    rows = {}
    for g in sorted(set(g_of.values())) + [None]:
        A, A3 = patient(dx, 'auto', group=g) if g else patient(dx, 'auto'), patient(a3, 'auto', group=g) if g else patient(a3, 'auto')
        r = {'auto per slice': A.mean(), 'auto 3D': A3.mean(), 'Δ': (A3 - A).mean()}
        for name, vs in (('slice', dx), ('3D', a3)):
            d = pd.concat([v[(v['mode'] == 'auto') & (v.gt_voxels > 0) & ((v.group == g) if g else True)] for v in vs])
            r[f'miss % {name}'] = 100 * (d.pred_voxels == 0).mean()
            r[f'wrong place % {name}'] = 100 * ((d.pred_voxels > 0) & (d.dice < 0.1)).mean()
            r[f'Dice if found & placed {name}'] = d.dice[(d.pred_voxels > 0) & (d.dice >= 0.1)].mean()
        rows[g or 'all'] = r
    print(f'\n## {arm} (seeds {seeds})\n' + pd.DataFrame(rows).T.round(3).to_markdown())
