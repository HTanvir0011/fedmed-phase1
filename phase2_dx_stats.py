"""Where automatic mode loses Dice (scenario S-A): decomposition of the gap between automatic Dice and Dice with
reference presence and boxes, from evaluate.py's diagnostic modes (auto, auto_P, auto_B, auto_PB, oracle).

    python phase2_dx_stats.py      # results/phase2_dx/<run>/metrics_volume.csv  ->  results/phase2_dx/tables/

Per patient (Dice per patient = mean over the structures present in the scan, averaged over seeds): the gap
auto_PB - auto splits into a presence share and a box share (Shapley over the two orders, so the shares add up to the
gap): presence = [(P - A) + (PB - B)] / 2 and box = [(B - A) + (PB - P)] / 2, with A = auto, P = auto_P, B = auto_B,
PB = auto_PB. 1 - auto_PB is what the masks lose with perfect prompts; oracle - auto_PB is the effect of automatic
mode's largest-component step. Means with bootstrap 95% CIs over patients; the same per anatomical group.
dx4 (when --a3d holds runs evaluated with prompt.auto_3d): 3D-consistent self-prompting against per-slice automatic mode
on the same checkpoints, paired over patients (Wilcoxon, bootstrap CI), and the share of the gap auto_PB - auto it closes.
dx5 (when --p3d holds runs evaluated with prompt mode pred3d): the same comparison for the oracle prompt rule with every
box from a 3D model's label map (Phase 1 nnU-Net: a better localiser) instead of per-slice automatic mode."""
import argparse
import fnmatch
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fedmed_lora.metrics import bootstrap_ci
from phase2_summary import fmt, paired, patient

MODES = ['auto', 'auto_P', 'auto_B', 'auto_PB', 'oracle']
ARMS = {'FedCLASP': 'SA_fedclasp', 'FedAvg': 'SA_fedavg', 'Centralised': 'SA_central'}


def shares(D):
    """{mode: per-patient Series} -> per-patient DataFrame of the decomposition terms."""
    A, P, B, PB, O = (D[m] for m in MODES)
    return pd.DataFrame({'auto': A, 'presence': ((P - A) + (PB - B)) / 2, 'box': ((B - A) + (PB - P)) / 2,
                         'interaction (P,B)': PB - P - B + A, 'prompted (auto_PB)': PB, 'mask loss (1 - auto_PB)': 1 - PB,
                         'post-processing (oracle - auto_PB)': O - PB}).dropna()


def ci(s):
    lo, hi = bootstrap_ci(s.to_numpy(), seed=0)
    return f'{s.mean():.3f} [{lo:.3f}, {hi:.3f}]'


def groups(classes_json, groups_yaml):
    names = json.loads(Path(classes_json).read_text(encoding='utf-8'))
    spec = yaml.safe_load(Path(groups_yaml).read_text(encoding='utf-8'))
    out = {}
    for name, cid in names.items():
        if cid == 0:
            continue
        if fnmatch.fnmatch(name, 'rib_*') or fnmatch.fnmatch(name, 'vertebrae_*'):
            out[cid] = 'ribs and vertebrae'
            continue
        out[cid] = next((g for g, pats in spec.items() if any(fnmatch.fnmatch(name, p) for p in pats)), 'other')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dx', default='results/phase2_dx')
    ap.add_argument('--classes', default='data/prepared/classes.json')
    ap.add_argument('--groups', default='configs/label_sets/groups.yaml')
    ap.add_argument('--a3d', default='results/phase2_a3d', help='the same runs evaluated with prompt.auto_3d (mode auto)')
    ap.add_argument('--p3d', default='results/phase2_p3d', help='the same runs evaluated with prompt mode pred3d')
    a = ap.parse_args()
    out = Path(a.dx) / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    V = {arm: [pd.read_csv(f) for s in range(3) if (f := Path(a.dx) / f'{e}_s{s}' / 'metrics_volume.csv').exists()]
         for arm, e in ARMS.items()}
    V = {arm: vs for arm, vs in V.items() if vs}
    mean_rows, dec_rows = {}, {}
    for arm, vs in V.items():
        D = {m: patient(vs, m) for m in MODES}
        mean_rows[arm] = {'seeds': len(vs), 'patients': len(D['auto']),
                          **{f'{m} Dice': fmt([patient([v], m).mean() for v in vs], 3) for m in MODES}}
        t = shares(D)
        gap = t['presence'] + t['box']
        dec_rows[arm] = {'gap auto_PB - auto': ci(gap), 'presence share': ci(t['presence']), 'box share': ci(t['box']),
                         'presence % of gap': f"{100 * t['presence'].mean() / gap.mean():.0f}%",
                         'box % of gap': f"{100 * t['box'].mean() / gap.mean():.0f}%",
                         'interaction (P,B)': ci(t['interaction (P,B)']), 'mask loss (1 - auto_PB)': ci(t['mask loss (1 - auto_PB)']),
                         'post-processing (oracle - auto_PB)': ci(t['post-processing (oracle - auto_PB)'])}
    for name, rows in (('dx1_mode_dice', mean_rows), ('dx2_decomposition', dec_rows)):
        df = pd.DataFrame.from_dict(rows, orient='index')
        df.to_csv(out / f'{name}.csv')
        (out / f'{name}.md').write_text(df.to_markdown(), encoding='utf-8')
        print(f'\n## {name}\n{df.to_markdown()}')
    g_of = groups(a.classes, a.groups)  # per anatomical group: Dice per patient over the group's structures
    rows = {}
    for arm, vs in V.items():
        vs = [v.assign(group=v.class_id.map(g_of)) for v in vs]
        for g in sorted(set(g_of.values())):
            D = {m: patient(vs, m, group=g) for m in MODES}
            t = shares(D)
            if len(t):
                gap = t['presence'] + t['box']
                rows[(arm, g)] = {'patients': len(t), 'auto': round(t['auto'].mean(), 3),
                                  'auto_PB': round(t['prompted (auto_PB)'].mean(), 3), 'gap': round(gap.mean(), 3),
                                  'presence share': round(t['presence'].mean(), 3), 'box share': round(t['box'].mean(), 3),
                                  'presence % of gap': round(100 * t['presence'].mean() / gap.mean()) if gap.mean() else np.nan}
    df = pd.DataFrame.from_dict(rows, orient='index')
    df.index = pd.MultiIndex.from_tuples(df.index, names=['arm', 'group'])
    df.to_csv(out / 'dx3_by_group.csv')
    (out / 'dx3_by_group.md').write_text(df.to_markdown(), encoding='utf-8')
    print(f'\n## dx3_by_group\n{df.to_markdown()}')
    for name, where, mode, label in (('dx4_auto3d', a.a3d, 'auto', 'auto 3D'), ('dx5_pred3d', a.p3d, 'pred3d', 'pred3d')):
        rows = {}  # seeds evaluated both ways only, so both sides average the same checkpoints
        for arm, e in ARMS.items():
            both = [s for s in range(3) if all((d / f'{e}_s{s}' / 'metrics_volume.csv').exists() for d in (Path(a.dx), Path(where)))]
            if not both:
                continue
            dx = [pd.read_csv(Path(a.dx) / f'{e}_s{s}' / 'metrics_volume.csv') for s in both]
            A, PB, O = patient(dx, 'auto'), patient(dx, 'auto_PB'), patient(dx, 'oracle')
            X = patient([pd.read_csv(Path(where) / f'{e}_s{s}' / 'metrics_volume.csv') for s in both], mode)
            n, d, lo, hi, p = paired(X, A)
            rows[arm] = {'seeds': len(both), 'patients': n, 'auto per slice': round(A.mean(), 3), label: round(X.mean(), 3),
                         'auto_PB': round(PB.mean(), 3), 'oracle': round(O.mean(), 3),
                         f'Δ {label} - per slice [95% CI]': f'{d:.3f} [{lo:.3f}, {hi:.3f}]', 'p (Wilcoxon)': f'{p:.2g}',
                         '% of gap closed': f'{100 * d / (PB - A)[X.index.intersection(A.index)].mean():.0f}%'}
        if rows:
            df = pd.DataFrame.from_dict(rows, orient='index')
            df.to_csv(out / f'{name}.csv')
            (out / f'{name}.md').write_text(df.to_markdown(), encoding='utf-8')
            print(f'\n## {name}\n{df.to_markdown()}')


if __name__ == '__main__':
    main()
