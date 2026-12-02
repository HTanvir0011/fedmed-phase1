"""Phase 2 pilot review: per prompt mode the per-patient Dice, false-positive and missed structures per scan; for the
automatic mode also Dice of structures annotated vs not annotated at the scan's own site (the partial-label question).
Usage: python review_pilots.py <repo> [experiment glob]"""
import json
import sys
from pathlib import Path

import pandas as pd

repo = Path(sys.argv[1])
pattern = sys.argv[2] if len(sys.argv) > 2 else 'SA_*pilot*'
sys.path.insert(0, str(repo))
from train import resolve_label_sets  # noqa: E402

rows = []
for ev in sorted((repo / 'results' / 'phase1').glob(f'{pattern}/eval/metrics_volume.csv')):
    exp = ev.parent.parent.name
    d = pd.read_csv(ev)
    cfg = json.loads((ev.parent.parent / 'run' / 'config.json').read_text(encoding='utf-8'))
    spec = (cfg.get('federated') or {}).get('label_sets')
    names = {int(c): s for c, s in zip(d.class_id, d.structure)}
    names = [names.get(i, f'class_{i}') for i in range(max(names) + 1)]
    sets = resolve_label_sets(str(repo / spec), sorted(d.site.unique()), names) if spec else None
    for m, g in d.groupby('mode'):
        n = g.subject.nunique()
        pos = g[g.gt_voxels > 0]
        r = dict(exp=exp, mode=m, scans=n, dice=pos.groupby('subject').dice.mean().mean(),
                 fp_per_scan=(g.gt_voxels == 0).sum() / n, missed_per_scan=((g.gt_voxels > 0) & (g.pred_voxels == 0)).sum() / n)
        if sets:
            own = pos.apply(lambda x: x.class_id in sets[x.site], axis=1)
            r['dice_annotated'] = pos[own].groupby('subject').dice.mean().mean()
            r['dice_not_annotated'] = pos[~own].groupby('subject').dice.mean().mean()
        for s, gs in pos.groupby('site'):
            r[f'dice_{s}'] = gs.groupby('subject').dice.mean().mean()
        rows.append(r)

pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.precision', 3)
print(pd.DataFrame(rows).set_index(['exp', 'mode']))
