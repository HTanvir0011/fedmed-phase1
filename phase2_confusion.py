"""Where automatic mode's masks land (scenario S-A): for each structure present in a test scan, the reference structure its
predicted mask overlaps most. Two steps:

    # on Kaggle (CPU), with the kernels whose evaluate.py --save-nifti label maps are attached:
    python phase2_confusion.py collect --prepared {PREPARED} --inputs /kaggle/input --out /kaggle/working/conf
    # locally, on the fetched CSVs:
    python phase2_confusion.py report --conf results/phase2_conf      # -> results/phase2_conf/tables/

collect writes, per kernel and run, the voxel confusion of predicted against reference labels for every scan and mode
(nonzero cells only). report classifies each (scan, structure present, mode): missed (nothing predicted), right structure
(the mask overlaps its own reference most), neighbouring level (another rib of the same side, or another vertebra; the
offset is in levels, + = caudal), left-right twin, another structure, or background (outside every labelled structure);
plus false alarms (structures predicted but absent from the scan). Kernels named fedmed-a3d* ran prompt.auto_3d: their
mode auto is reported as 'auto 3D'."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedmed_lora import data

ARMS = {'SA_fedclasp': 'FedCLASP', 'SA_fedavg': 'FedAvg', 'SA_central': 'Centralised'}
SPINE = [f'C{i}' for i in range(1, 8)] + [f'T{i}' for i in range(1, 13)] + [f'L{i}' for i in range(1, 7)]
CATS = ['missed', 'right structure', 'neighbouring level', 'left-right twin', 'another structure', 'background']


def level(name):
    """(family, level) of a rib or vertebra, else None: rib_left_3 -> ('rib_left', 3), vertebrae_T1 -> ('vertebrae', 8)."""
    if name.startswith('rib_'):
        side, k = name[4:].rsplit('_', 1)
        return f'rib_{side}', int(k)
    if name.startswith('vertebrae_'):
        return 'vertebrae', SPINE.index(name[10:]) + 1
    return None


def twin(name):
    return name.replace('_left', '_right') if '_left' in name else name.replace('_right', '_left') if '_right' in name else None


def confusion(pred, lab, k):
    """Nonzero cells (pred, gt, voxels) of the voxel confusion matrix of two label maps with k labels."""
    cm = np.bincount((pred.astype(np.int64) * k + lab.astype(np.int64)).ravel(), minlength=k * k)
    i = np.flatnonzero(cm)
    return i // k, i % k, cm[i]


def label_maps(nd, prepared):
    """(subject, mode, file) of the label maps <subject>_<mode>.nii.gz in a nifti folder. Subjects are matched against
    the reference labels, since S-B ids hold underscores themselves (kits23_case_00001) and so do modes (auto_PB)."""
    known = {p.name.split('.nii')[0] for p in (Path(prepared) / 'labels').glob('*.nii*')}
    for f in sorted(nd.glob('*.nii.gz')):
        stem = f.name[:-7]
        sid = max((s for s in known if stem.startswith(s + '_')), key=len, default=None)
        if sid is None:
            print(f'{f}: no reference label map, skipped', flush=True)
            continue
        yield sid, stem[len(sid) + 1:], f


def collect(a):
    k = len(json.loads((Path(a.prepared) / 'classes.json').read_text(encoding='utf-8')))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for nd in sorted(Path(a.inputs).glob('**/nifti')):
        parts = nd.relative_to(a.inputs).parts  # /kaggle/input/notebooks/<user>/<kernel>/... on Kaggle
        kernel, run = next((p for p in parts if p.startswith('fedmed-')), parts[0]), nd.parent.name
        by_sid = {}
        for sid, mode, f in label_maps(nd, a.prepared):
            by_sid.setdefault(sid, []).append((mode, f))
        rows = []
        for sid, fs in by_sid.items():
            lab = data.read_lps(data.label_path(a.prepared, sid))[0]
            for mode, f in fs:
                pr = data.read_lps(f)[0]
                assert pr.shape == lab.shape, f'{f}: {pr.shape} vs reference {lab.shape}'
                rows += [(mode, sid, p, g, v) for p, g, v in zip(*confusion(pr, lab, k))]
        pd.DataFrame(rows, columns=['mode', 'subject', 'pred', 'ref', 'voxels']).to_csv(out / f'{kernel}__{run}.csv', index=False)
        print(kernel, run, len(by_sid), 'scans', flush=True)


def dice(p, g):
    s = p.sum() + g.sum()
    return 2 * (p & g).sum() / s if g.any() else np.nan


def kits(a):
    """KiTS23 kidneys rescored without their tumours (S-B label-definition check). Our S-B package maps KiTS23's kidney
    and tumour labels both to kidney_<side> (whole-organ convention); TotalSegmentator's kidney masks have no tumour
    class. Per run, KiTS23 test scan, mode and side: Dice against the packaged reference ('dice'), Dice with the tumour
    voxels (raw label 2, both sides) left out of prediction and reference ('dice_no_tumour'), the share of the reference
    kidney that is tumour and the share of tumour voxels predicted as that kidney. a.kits: a clone of the KiTS23
    repository (dataset/case_*/segmentation.nii.gz), resampled onto the packaged grid exactly as fetch_sb.kits23 did."""
    import SimpleITK as sitk
    from fetch_sb import resample
    ids = json.loads((Path(a.prepared) / 'classes.json').read_text(encoding='utf-8'))
    rows, tumours = [], {}
    for nd in sorted(Path(a.inputs).glob('**/nifti')):
        for sid, mode, f in label_maps(nd, a.prepared):
            if not sid.startswith('kits23_'):
                continue
            ref_img = sitk.ReadImage(str(data.label_path(a.prepared, sid)))
            lab = data.read_lps(data.label_path(a.prepared, sid))[0]
            if sid not in tumours:
                raw = sitk.ReadImage(str(Path(a.kits) / 'dataset' / sid[len('kits23_'):] / 'segmentation.nii.gz'))
                tumours[sid] = sitk.GetArrayFromImage(sitk.DICOMOrient(resample(raw, label=True, ref=ref_img), 'LPS')) == 2
            tum, pr = tumours[sid], data.read_lps(f)[0]
            assert tum.shape == lab.shape == pr.shape, f'{sid}: {tum.shape} {lab.shape} {pr.shape}'
            kidney = np.isin(lab, [ids['kidney_left'], ids['kidney_right']])
            for side in ('left', 'right'):
                g, p = lab == ids[f'kidney_{side}'], pr == ids[f'kidney_{side}']
                t = tum & g
                rows.append(dict(run=nd.parent.name, subject=sid, mode=mode, side=side, ref_voxels=int(g.sum()),
                                 tumour_voxels=int(t.sum()), dice=dice(p, g), dice_no_tumour=dice(p & ~tum, g & ~tum),
                                 tumour_share=t.sum() / g.sum() if g.any() else np.nan,
                                 tumour_as_kidney=(p & t).sum() / t.sum() if t.any() else np.nan,
                                 tumour_in_ref=(kidney[tum].mean() if tum.any() else np.nan)))  # alignment check: ~1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'kits_no_tumour.csv', index=False)
    print('kits:', len(tumours), 'scans,', len(rows), 'rows', flush=True)


def classify(df, names):
    """One confusion CSV -> per (mode, subject, structure present) category and level offset; and false alarms per scan."""
    present = df[df.ref > 0].groupby(['mode', 'subject', 'ref']).voxels.sum().reset_index()[['mode', 'subject', 'ref']]
    best = (df[df.pred > 0].sort_values('voxels').groupby(['mode', 'subject', 'pred']).tail(1)
            .rename(columns={'ref': 'onto', 'pred': 'ref'})[['mode', 'subject', 'ref', 'onto']])
    t = present.merge(best, how='left', on=['mode', 'subject', 'ref'])
    cat, off = [], []
    for c, o in zip(t.ref, t.onto):
        lc, lo = level(names[c]), (level(names[int(o)]) if o == o and o > 0 else None)
        off.append(lo[1] - lc[1] if lc and lo and lc[0] == lo[0] and o != c else np.nan)
        cat.append('missed' if o != o else 'right structure' if o == c else 'background' if o == 0
                   else 'neighbouring level' if off[-1] == off[-1] else 'left-right twin' if names[int(o)] == twin(names[c])
                   else 'another structure')
    t['category'], t['offset'] = cat, off
    pres = present.groupby(['mode', 'subject']).ref.agg(set)
    predicted = df[df.pred > 0].groupby(['mode', 'subject']).pred.agg(set)
    return t, pd.Series({key: len(p - pres.get(key, set())) for key, p in predicted.items()}, dtype=float)


def report(a):
    from phase2_dx_stats import groups  # here: the Kaggle code bundle (collect) does not hold phase2_dx_stats.py
    names = {v: k for k, v in json.loads(Path(a.classes).read_text(encoding='utf-8')).items()}
    g_of = groups(a.classes, a.groups)
    files = {}
    for f in sorted(Path(a.conf).glob('*__*.csv')):  # a run in several kernels: keep the one with the most scans
        kernel, run = f.stem.split('__')
        key = (run, '3D' if kernel.startswith('fedmed-a3d') else 'slice')
        n = pd.read_csv(f, usecols=['subject']).subject.nunique()
        if n > files.get(key, (0, None))[0]:
            files[key] = (n, f)
    T, F = [], []
    for (run, kind), (n, f) in sorted(files.items()):
        t, fa = classify(pd.read_csv(f), names)
        arm, seed = run.rsplit('_s', 1)
        if kind == '3D':
            t['mode'] = t['mode'].replace('auto', 'auto 3D')
            fa.index = pd.MultiIndex.from_tuples([('auto 3D' if m == 'auto' else m, s) for m, s in fa.index])
        T.append(t.assign(arm=ARMS.get(arm, arm), seed=int(seed)))
        F.append(fa.rename_axis(['mode', 'subject']).reset_index(name='false alarms').assign(arm=ARMS.get(arm, arm)))
    T, F = pd.concat(T), pd.concat(F)
    T['group'] = T.ref.map(g_of)
    out = Path(a.conf) / 'tables'
    out.mkdir(parents=True, exist_ok=True)

    def pct(t):
        return (100 * t.category.value_counts(normalize=True)).reindex(CATS, fill_value=0).round(1)

    c1 = T.groupby(['arm', 'mode']).apply(pct)
    c1.insert(0, 'seeds', T.groupby(['arm', 'mode']).seed.nunique())
    c1['false alarms per scan'] = F.groupby(['arm', 'mode'])['false alarms'].mean().round(1)
    c2 = T[T['mode'].isin(['auto', 'auto 3D'])].groupby(['arm', 'mode', 'group']).apply(pct)
    L = T[T.category == 'neighbouring level']
    c3 = L.groupby(['arm', 'mode', L.ref.map(lambda c: level(names[c])[0])]).offset.agg(
        n='size', **{'|offset| = 1 (%)': lambda s: round(100 * (s.abs() == 1).mean(), 1),
                     'caudal (%)': lambda s: round(100 * (s > 0).mean(), 1), 'median |offset|': lambda s: s.abs().median()})
    for name, df in (('conf1_categories', c1), ('conf2_by_group', c2), ('conf3_levels', c3)):
        df.to_csv(out / f'{name}.csv')
        (out / f'{name}.md').write_text(df.to_markdown(), encoding='utf-8')
        print(f'\n## {name}\n{df.to_markdown()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['collect', 'report', 'kits'])
    ap.add_argument('--kits', help='kits: a clone of github.com/neheller/kits23 (its dataset/ holds the segmentations)')
    ap.add_argument('--prepared', help='collect: prepare_data.py output (labels/, classes.json)')
    ap.add_argument('--inputs', default='/kaggle/input', help='collect: searched for <kernel>/**/<run>/nifti folders')
    ap.add_argument('--out', default='/kaggle/working/conf')
    ap.add_argument('--conf', default='results/phase2_conf', help='report: the fetched <kernel>__<run>.csv files')
    ap.add_argument('--classes', default='data/prepared/classes.json')
    ap.add_argument('--groups', default='configs/label_sets/groups.yaml')
    a = ap.parse_args()
    {'collect': collect, 'report': report, 'kits': kits}[a.action](a)


if __name__ == '__main__':
    main()
