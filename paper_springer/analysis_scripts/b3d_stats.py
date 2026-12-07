"""SAM with boxes from a federated 3D baseline's label maps (prompt mode pred3d) against per-slice automatic mode, and
against the same rule with Phase 1 nnU-Net's boxes (results/phase2_p3d), as dx5 in phase2_dx_stats.py but in its own
folder and Holm family (running phase2_dx_stats.py --p3d on these runs would overwrite dx5_pred3d).
Usage (repo dir): python b3d_stats.py results/phase2_b3f SA3D_fedavg   |   python b3d_stats.py results/phase2_b3c SA3D_condist"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
from phase2_summary import holm, load, paired, patient  # noqa: E402

ARMS = {'FedCLASP': 'SA_fedclasp', 'FedAvg': 'SA_fedavg', 'Centralised': 'SA_central'}
DX, P3D = Path('results/phase2_dx'), Path('results/phase2_p3d')
mv = lambda d, e, s: d / f'{e}_s{s}' / 'metrics_volume.csv'  # noqa: E731

if __name__ == '__main__':
    B3, BOX = Path(sys.argv[1]), sys.argv[2]
    rows = {}
    for arm, e in ARMS.items():
        seeds = [s for s in range(3) if all(mv(d, e, s).exists() for d in (DX, B3, P3D))
                 and load('results/phase1', f'{BOX}_s{s}')['volumes'] is not None]
        if not seeds:
            continue
        dx = [pd.read_csv(mv(DX, e, s)) for s in seeds]
        A, PB, O = patient(dx, 'auto'), patient(dx, 'auto_PB'), patient(dx, 'oracle')
        X = patient([pd.read_csv(mv(B3, e, s)) for s in seeds], 'pred3d')
        P1 = patient([pd.read_csv(mv(P3D, e, s)) for s in seeds], 'pred3d')
        M3 = patient([load('results/phase1', f'{BOX}_s{s}')['volumes'] for s in seeds], 'nnunet')
        assert X.index.equals(P1.index) and set(X.index) <= set(A.index), 'box runs must cover the same patients'
        n, d, lo, hi, p = paired(X, A)
        _, d1, lo1, hi1, p1 = paired(X, P1)
        rows[arm] = {'seeds': ','.join(map(str, seeds)), 'patients': n, 'auto per slice': round(A.mean(), 3),
                     f'pred3d ({BOX} boxes)': round(X.mean(), 3), 'pred3d (Phase 1 nnU-Net boxes)': round(P1.mean(), 3),
                     f'{BOX} itself': round(M3.mean(), 3), 'auto_PB': round(PB.mean(), 3), 'oracle': round(O.mean(), 3),
                     'Δ vs per slice [95% CI]': f'{d:.3f} [{lo:.3f}, {hi:.3f}]', 'p vs per slice': p,
                     '% of gap closed': f'{100 * d / (PB - A)[X.index].mean():.0f}%',
                     'Δ vs nnU-Net boxes [95% CI]': f'{d1:.3f} [{lo1:.3f}, {hi1:.3f}]', 'p vs nnU-Net boxes': p1}
    df = pd.DataFrame.from_dict(rows, orient='index')
    for c in ('p vs per slice', 'p vs nnU-Net boxes'):  # Holm over the arms, per comparison
        df[c + ' (Holm)'] = pd.Series(holm(df[c]), index=df.index).map(lambda v: f'{v:.2g}')
        df[c] = df[c].map(lambda v: f'{v:.2g}')
    (B3 / 'tables').mkdir(parents=True, exist_ok=True)
    df.to_csv(B3 / 'tables' / 'b3_pred3d.csv')
    (B3 / 'tables' / 'b3_pred3d.md').write_text(df.to_markdown(), encoding='utf-8')
    print(df.T.to_string())
