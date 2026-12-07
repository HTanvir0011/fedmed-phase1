"""Splits the per-patient Dice gap between SAM with Phase 1 nnU-Net boxes (results/phase2_p3d) and SAM with a federated
3D model's boxes into structures that 3D model misses entirely (no voxels, so no box) and structures it finds.
Per-patient Dice over gt>0 structures, seeds averaged per patient, as in b3d_stats.py.
Usage (repo dir): python b3d_miss.py results/phase2_b3c SA3D_condist"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
from phase2_summary import load  # noqa: E402

B3, BOX, KEY = Path(sys.argv[1]), sys.argv[2], ['subject', 'class_id']
gt = lambda d: d[d.gt_voxels > 0].set_index(KEY)  # noqa: E731
rows = {}
for arm, e in {'FedCLASP': 'SA_fedclasp', 'FedAvg': 'SA_fedavg', 'Centralised': 'SA_central'}.items():
    per, pooled = [], []
    for s in range(3):
        f = B3 / f'{e}_s{s}' / 'metrics_volume.csv'
        if not f.exists():
            continue
        fed, nn = gt(pd.read_csv(f)), gt(pd.read_csv(Path('results/phase2_p3d') / f'{e}_s{s}' / 'metrics_volume.csv'))
        m3 = load('results/phase1', f'{BOX}_s{s}')['volumes']
        m3 = gt(m3[m3['mode'] == 'nnunet'])
        d = fed[['dice']].join(nn[['dice']].rename(columns={'dice': 'dice_nn'}), how='inner').join(
            m3[['pred_voxels', 'dice']].rename(columns={'dice': 'dice_3d'}), how='inner')
        assert len(d) == len(fed) == len(nn) == len(m3), 'the three runs must score the same structures'
        d['miss'] = d.pred_voxels == 0
        assert (d.dice[d.miss] == 0).all(), 'no 3D voxels should mean no box and so no SAM mask'
        d['gap'] = d.dice_nn - d.dice
        d['gap_missed'], d['gap_found'] = d.gap * d.miss, d.gap * ~d.miss
        per.append(d.groupby('subject')[['gap', 'gap_missed', 'gap_found', 'miss']].mean())
        pooled.append(d)
    if not per:
        continue
    p, d = pd.concat(per).groupby(level=0).mean(), pd.concat(pooled)
    assert ((p.gap_missed + p.gap_found - p.gap).abs() < 1e-9).all()
    f = d[~d.miss]
    rows[arm] = {'seeds': len(per), 'patients': len(p), 'structures missed by 3D model': f'{100 * d.miss.mean():.1f}%',
                 'Dice gap (nnU-Net boxes − 3D boxes)': round(p.gap.mean(), 3),
                 '… from missed structures': f'{p.gap_missed.mean():.3f} ({100 * p.gap_missed.mean() / p.gap.mean():.0f}%)',
                 '… from found structures': f'{p.gap_found.mean():.3f} ({100 * p.gap_found.mean() / p.gap.mean():.0f}%)',
                 'Dice on missed, nnU-Net boxes': round(d.dice_nn[d.miss].mean(), 3),
                 'Dice on found, 3D boxes': round(f.dice.mean(), 3), 'Dice on found, 3D model itself': round(f.dice_3d.mean(), 3),
                 'Dice on found, nnU-Net boxes': round(f.dice_nn.mean(), 3)}
df = pd.DataFrame.from_dict(rows, orient='index')
(B3 / 'tables').mkdir(parents=True, exist_ok=True)
(B3 / 'tables' / 'b3_missed_vs_found.md').write_text(df.to_markdown(), encoding='utf-8')
print(df.T.to_string())
