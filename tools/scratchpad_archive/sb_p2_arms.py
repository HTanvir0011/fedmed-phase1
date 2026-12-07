"""Revision plan B (S-B with disjoint label sets, P2) and the teacher-reliability check, each its own Holm family so the
paper's corrections stay as they are. Same definitions as phase2_summary.py: Dice per patient over structures with
gt_voxels > 0, seeds averaged per patient, Wilcoxon over patients (Mann-Whitney between different scans), bootstrap 95% CI,
Holm within each table. 'annotated' / 'hidden': the structure is / is not in the P2 training label set of the scan's own
site (P2: each structure is annotated at exactly one site; KiTS23 scans have no hidden structures). Presence is per scan
and structure: predicted (pred_voxels > 0) against present (gt_voxels > 0), on the structures the scan's dataset annotates.
The teacher is FedCLASP's global model, evaluated at the end of training (the teacher during training was its earlier rounds).
Usage (repo dir): python sb_p2_arms.py [--full]    # the B runs (SB_*_p2_s*); --full: all 339 S-B test scans
                  python sb_p2_arms.py --dry      # the same code on the main S-B arms (no P2 runs needed)"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, '.')
from phase2_summary import annotate, fmt, holm, load, paired, patient, versus  # noqa: E402
from train import resolve_label_sets  # noqa: E402

R = 'results/phase1'
NAMES = [n for n, _ in sorted(json.loads(Path('data/prepared/classes.json').read_text(encoding='utf-8')).items(),
                              key=lambda kv: kv[1])]
P2 = resolve_label_sets('configs/label_sets/sb_p2.yaml', ['amos', 'kits23', 'pediatric', 'totalseg'], NAMES)
GROUPS = {'TotalSegmentator scans': ['totalseg'], 'external scans': ['amos', 'pediatric'], 'AMOS': ['amos'],
          'Pediatric-CT-SEG': ['pediatric']}
pd.set_option('display.width', 250)


FULL = False  # --full: S-B runs on the whole test split (main evaluation + the left-out scans, sb_fetch.py --build)


def where(name):
    if FULL and name.startswith('SB_'):
        return 'results/phase2_sbfull_p2' if '_p2_' in name else 'results/phase2_sbfull'
    return R


def vols(arm):
    """One metrics_volume DataFrame per evaluated seed, with `labelled` from the P2 label sets."""
    out = [load(where(f'{arm}_s{s}'), f'{arm}_s{s}')['volumes'] for s in range(3)]
    return [annotate(v, P2, {}) for v in out if v is not None]


def presence(vs, keep):
    """Per seed, on the kept auto rows: presence precision, missed-structure rate, false-positive structures per scan."""
    rows = []
    for v in vs:
        a = v[(v['mode'] == 'auto') & keep(v)]
        tp, fp = ((a.gt_voxels > 0) & (a.pred_voxels > 0)).sum(), ((a.gt_voxels == 0) & (a.pred_voxels > 0)).sum()
        rows.append((tp / max(tp + fp, 1), ((a.gt_voxels > 0) & (a.pred_voxels == 0)).sum() / max((a.gt_voxels > 0).sum(), 1),
                     fp / max(a.subject.nunique(), 1)))
    return [list(c) for c in zip(*rows)] if rows else [[], [], []]


def dice(vs, keep):
    """Auto Dice per patient over its kept structures with gt_voxels > 0, averaged over seeds."""
    cols = [v[(v['mode'] == 'auto') & (v.gt_voxels > 0) & keep(v)].groupby('subject').dice.mean() for v in vs]
    return pd.concat(cols, axis=1).mean(axis=1).dropna() if cols else pd.Series(dtype=float)


def unpaired(a, b, n=1000, seed=0):
    """Mean difference a - b of two groups of different patients, its bootstrap 95% CI (each group resampled), Mann-Whitney p."""
    if len(a) < 6 or len(b) < 6:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    d = [rng.choice(a.to_numpy(), len(a)).mean() - rng.choice(b.to_numpy(), len(b)).mean() for _ in range(n)]
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5]), mannwhitneyu(a, b).pvalue


def b_family(sfx, main):
    arms = [f'SB_{a}{sfx}' for a in ('fedavg', 'fedclasp', 'fedclasp_norw', 'central')]
    V = {a: vols(a) for a in arms}
    print(f'\n## B: S-B with disjoint label sets ({sfx or "dry run on the main arms"})')
    cell = lambda vs, m, **w: fmt([patient([x], m, **w).mean() for x in vs])  # noqa: E731
    print(pd.DataFrame({a: {'seeds': len(v), 'auto Dice': cell(v, 'auto'), 'auto, annotated': cell(v, 'auto', labelled='annotated'),
                            'auto, hidden': cell(v, 'auto', labelled='not annotated'), 'oracle Dice': cell(v, 'oracle')}
                        for a, v in V.items()}).T.to_string())
    ref, others = arms[0], arms[1:3]
    for title, where in (('all structures', {}), ('structures annotated at the scan’s own site', {'labelled': 'annotated'}),
                         ('structures hidden from the scan’s own site', {'labelled': 'not annotated'})):
        t = versus(patient(V[ref], 'auto', **where), {a: patient(V[a], 'auto', **where) for a in others}, name=ref)
        print(f'\nauto mode — {title}\n{t.round(4).to_string()}')
    if main:  # does removing label overlap change FedCLASP's gap to FedAvg? (same test scans, paired by patient)
        M = {a.replace(sfx, ''): vols(a.replace(sfx, '')) for a in arms[:3]}
        rows = {}
        for a in others:
            d2 = patient(V[a], 'auto') - patient(V[ref], 'auto')
            d1 = patient(M[a.replace(sfx, '')], 'auto') - patient(M[ref.replace(sfx, '')], 'auto')
            n, d, lo, hi, p = paired(d2.dropna(), d1.dropna())
            rows[f'({a} − {ref}) − (main S-B)'] = {'patients': n, 'Δ with P2': d2.mean(), 'Δ main S-B': d1.mean(),
                                                   'difference': d, '95% CI low': lo, '95% CI high': hi, 'p (Wilcoxon)': p}
        t = pd.DataFrame.from_dict(rows, orient='index')
        t['p (Holm)'] = holm(t['p (Wilcoxon)'])
        print(f'\nauto mode — FedCLASP − FedAvg with P2 against the main S-B arms (overlapping labels)\n{t.round(4).to_string()}')
    return V


def teacher(V, sfx):
    """FedCLASP's global model on the structures it distils at each site (hidden there), against the same structures on
    S-A test scans (S-A P2: one dataset, so no domain shift) and against the structures annotated on the same scans."""
    clasp, ref = V[f'SB_fedclasp{sfx}'], vols('SA_fedclasp_p2')
    if not clasp:
        print('\n## Teacher reliability: no FedCLASP runs evaluated yet')
        return
    hid = lambda sites: (lambda v: v.site.isin(sites) & (v.labelled == 'not annotated'))  # noqa: E731
    own = lambda sites: (lambda v: v.site.isin(sites) & (v.labelled == 'annotated'))  # noqa: E731
    rows, tests = {}, {}
    for g, sites in GROUPS.items():
        ids = sorted({c for v in clasp for c in v.class_id[hid(sites)(v) & (v.gt_voxels > 0)]})
        same = lambda v: v.class_id.isin(ids)  # noqa: E731
        for who, vs, keep in ((f'S-B FedCLASP, {g}: hidden', clasp, hid(sites)), (f'S-B FedAvg, {g}: hidden', V[f'SB_fedavg{sfx}'], hid(sites)),
                              (f'S-B FedCLASP, {g}: annotated', clasp, own(sites)),
                              (f'S-A FedCLASP P2, same {len(ids)} structures', ref, same)):
            x = dice(vs, keep)
            pr, miss, fp = presence(vs, keep)
            lo, hi = (np.percentile([np.random.default_rng(k).choice(x.to_numpy(), len(x)).mean() for k in range(1000)],
                                    [2.5, 97.5]) if len(x) > 5 else (np.nan, np.nan))
            rows[who] = {'patients': len(x), 'auto Dice': x.mean(), '95% CI': f'[{lo:.3f}, {hi:.3f}]',
                         'presence precision': fmt(pr, 3), 'missed rate': fmt(miss, 3), 'false-positive structures / scan': fmt(fp, 2)}
        if g in ('TotalSegmentator scans', 'external scans'):
            tests[f'{g}: hidden − S-A same structures'] = unpaired(dice(clasp, hid(sites)), dice(ref, same))
            n, d, lo, hi, p = paired(dice(clasp, hid(sites)), dice(clasp, own(sites)))
            tests[f'{g}: hidden − annotated (same scans)'] = (d, lo, hi, p)
    tests['external − TotalSegmentator scans, hidden'] = unpaired(dice(clasp, hid(GROUPS['external scans'])),
                                                                   dice(clasp, hid(GROUPS['TotalSegmentator scans'])))
    print(f'\n## Teacher reliability: FedCLASP{sfx} global model on the structures it distils\n'
          f'{pd.DataFrame.from_dict(rows, orient="index").round(3).to_string()}')
    t = pd.DataFrame.from_dict(tests, orient='index', columns=['mean Δ Dice', '95% CI low', '95% CI high', 'p'])
    t['p (Holm)'] = holm(t['p'])
    print(f'\nauto Dice differences (Mann-Whitney between different scans, Wilcoxon on the same scans; Holm in the table)\n'
          f'{t.round(4).to_string()}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry', action='store_true', help='run on the main S-B arms: checks the code before the P2 runs exist')
    ap.add_argument('--full', action='store_true', help='S-B runs on all 339 test scans (results/phase2_sbfull*), not 160')
    a = ap.parse_args()
    FULL = a.full
    print('S-B test scans:', 'all 339 (main evaluation + left-out scans)' if FULL else 'the 160 of the main evaluation')
    sfx = '' if a.dry else '_p2'
    teacher(b_family(sfx, main=not a.dry), sfx)
