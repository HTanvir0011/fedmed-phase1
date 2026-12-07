"""Duplicate-patient check for TotalSegmentator (referee comment M8). The dataset gives no patient identifiers; we test
its one-scan-one-patient assumption with an anatomical fingerprint: the volumes of the bones a scan covers completely
(vertebrae, ribs, sacrum, hips, femora, humeri, scapulae, claviculae, sternum, skull; a bone that touches any face of the
volume is cut by the field of view and left out). Bone volumes do not change between examinations of an adult, so two
scans of one patient agree on every shared bone up to segmentation noise, while different patients rarely agree on
ten bones at once. A pair is a candidate duplicate when it shares >= --min-bones complete bones and 80% of them differ
by less than --tol (relative to their mean), and sex and age (meta.csv) do not contradict it (age within 2 years).
Pairs from two different institutes estimate how often unrelated scans pass by chance. Then: the main S-A comparisons
rescored without the test scans that have a candidate twin in training or validation.
    python paper_springer/analysis_scripts/rv_duplicates.py   # -> results/revision/duplicates/"""
import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BONES = ('vertebrae_', 'rib_', 'sacrum', 'hip_', 'femur_', 'humerus_', 'scapula_', 'clavicula_', 'sternum', 'skull')


def volumes(path):
    """{class id: ml} of the classes that touch no face of the volume (fully inside the field of view)."""
    from fedmed_lora import data
    lab, img = data.read_lps(path)
    ml = float(np.prod(img.GetSpacing())) / 1000
    counts = np.bincount(lab.ravel(), minlength=256)
    faces = (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1])
    edge = set().union(*(np.unique(f).tolist() for f in faces))
    return {int(c): counts[c] * ml for c in np.flatnonzero(counts[1:]) + 1 if c not in edge}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prepared', default=str(ROOT / 'data/prepared'))
    ap.add_argument('--meta', default=str(ROOT / 'data/TotalSegmentator_v3/Totalsegmentator_dataset_v300/meta.csv'))
    ap.add_argument('--tol', type=float, default=0.04)
    ap.add_argument('--min-bones', type=int, default=10)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', default=str(ROOT / 'results/revision/duplicates'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = json.loads((Path(a.prepared) / 'classes.json').read_text(encoding='utf-8'))
    name = {i: n for n, i in classes.items()}
    cache = out / 'volumes_complete.csv'
    if cache.exists():
        V = pd.read_csv(cache, index_col=0)
    else:
        files = sorted((Path(a.prepared) / 'labels').glob('*.nii.gz'))
        with ProcessPoolExecutor(a.workers) as ex:
            vols = list(ex.map(volumes, files, chunksize=8))
        V = pd.DataFrame(vols, index=[f.name[:-7] for f in files])
        V.columns = [name[int(c)] for c in V.columns]
        V.to_csv(cache)
    V = V[[c for c in V.columns if c.startswith(BONES)]]
    meta = pd.read_csv(a.meta, sep=';', encoding='utf-8-sig').set_index('image_id')
    splits = json.loads((Path(a.prepared) / 'splits.json').read_text(encoding='utf-8'))['splits']
    split_of = {s: k for k, ids in splits.items() for s in ids}
    X, ids = V.to_numpy(float), V.index.to_numpy()
    ok = ~np.isnan(X)
    rows, comparable = [], 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows: pairs sharing no bone
        for i in range(len(X) - 1):
            both = ok[i] & ok[i + 1:]
            n = both.sum(1)
            rel = np.where(both, np.abs(X[i] - X[i + 1:]) / ((X[i] + X[i + 1:]) / 2), np.nan)
            p80 = np.nanpercentile(rel, 80, axis=1)
            keep = n >= a.min_bones
            comparable += int(keep.sum())
            for j in np.flatnonzero(keep & (p80 < 2 * a.tol)):  # near misses kept for the distribution
                rows.append((ids[i], ids[i + 1 + j], int(n[j]), float(p80[j]), float(np.nanmedian(rel[j]))))
    P = pd.DataFrame(rows, columns=['scan_a', 'scan_b', 'bones', 'p80_rel_diff', 'median_rel_diff'])
    for s in 'ab':
        P[f'sex_{s}'] = P[f'scan_{s}'].map(meta.gender)
        P[f'age_{s}'] = P[f'scan_{s}'].map(meta.age)
        P[f'split_{s}'] = P[f'scan_{s}'].map(split_of).fillna('excluded')
        P[f'institute_{s}'] = P[f'scan_{s}'].map(meta.institute).fillna('none')
    contra = (P.sex_a.notna() & P.sex_b.notna() & (P.sex_a != P.sex_b)) | ((P.age_a - P.age_b).abs() > 2)
    P['candidate'] = (P.p80_rel_diff < a.tol) & ~contra
    P['same_institute'] = P.institute_a == P.institute_b
    P.sort_values('p80_rel_diff').to_csv(out / 'pairs.csv', index=False)
    C = P[P.candidate]
    inst = meta.institute.fillna('none').reindex(ids).to_numpy()
    cmp_same = sum(int(((ok[i] & ok[i + 1:]).sum(1)[inst[i + 1:] == inst[i]] >= a.min_bones).sum()) for i in range(len(X) - 1))
    rate_cross = (~C.same_institute).sum() / max(comparable - cmp_same, 1)
    ours = C[C[['split_a', 'split_b']].isin(['train', 'val', 'test']).all(axis=1)]
    test_twins = sorted({s for _, r in ours.iterrows() for s, t in ((r.scan_a, r.split_a), (r.scan_b, r.split_b))
                         if t == 'test' and {r.split_a, r.split_b} & {'train', 'val'}})
    summary = {'scans': len(V), f'scans with >= {a.min_bones} complete bones': int((ok.sum(1) >= a.min_bones).sum()),
               'comparable pairs': comparable, 'comparable pairs, same institute': cmp_same,
               'candidates': len(C), 'candidates, same institute': int(C.same_institute.sum()),
               'candidates, different institutes (chance)': int((~C.same_institute).sum()),
               'chance rate per comparable pair': rate_cross,
               'expected chance candidates among same-institute pairs': rate_cross * cmp_same,
               'candidates within our splits': len(ours),
               'candidates across train/val and test': int((ours.split_a != ours.split_b).sum()),
               'test scans with a candidate twin in train or val': len(test_twins)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (out / 'test_scans_with_twin.txt').write_text('\n'.join(test_twins), encoding='utf-8')
    print(json.dumps(summary, indent=1))
    print(C.head(25).to_string())
    if test_twins:
        rescore(test_twins, out)


def rescore(drop, out):
    """FedCLASP against FedAvg and compute-matched FedAvg (automatic mode), all 109 test scans and without `drop`."""
    from phase2_summary import load, paired, patient
    V = {a: [load(ROOT / 'results/phase1', f'SA_{a}_s{s}')['volumes'] for s in range(3)]
         for a in ('fedclasp', 'fedavg', 'fedavg_cm', 'central')}
    P = {a: patient(vs, 'auto') for a, vs in V.items()}
    rows = {}
    for label, keep in (('all test scans', P['fedclasp'].index),
                        ('without scans with a candidate twin', P['fedclasp'].index.difference(drop))):
        r = {'test scans': len(keep), **{f'auto Dice {a}': round(P[a][keep].mean(), 3) for a in P}}
        for b in ('fedavg', 'fedavg_cm'):
            n, d, lo, hi, p = paired(P['fedclasp'][keep], P[b][keep])
            r[f'FedCLASP - {b}'] = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.2g}'
        rows[label] = r
    t = pd.DataFrame.from_dict(rows, orient='index')
    t.to_csv(out / 'rescore_without_twins.csv')
    print(t.to_string())


if __name__ == '__main__':
    main()
