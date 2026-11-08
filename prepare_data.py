"""Phase 1: dataset audit + label preparation for TotalSegmentator (no training happens here).

For every subject: read the CT and each per-structure mask, check they are readable, on the same grid and binary,
merge the masks into one uint8 label map (class id = 1 + index in the sorted structure names, 0 = background) and
count voxels / axial slices per class. Then write subject-level splits and an audit report.

    python prepare_data.py --root data/TotalSegmentator_v3 --out data/prepared --workers 8

Outputs in --out: labels/<id>.nii.gz, classes.json, splits.json, subjects.csv, class_stats.csv, audit.json, audit.md
"""
import argparse
import csv
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from fedmed_lora.data import find_subjects, read_meta

PATIENT_COLUMNS = ('patient_id', 'patientid', 'patient', 'PatientID')
GROUP_COLUMNS = ('institute', 'study_type', 'manufacturer', 'gender')
sitk.ProcessObject.SetGlobalWarningDisplay(False)  # the permissive reader warns for every file; the audit counts them


def same_grid(a, b, tol=1e-3):
    """Same voxel grid: size and spacing equal, origins within half a voxel (some masks are offset by 0.6 mm on a
    1.5 mm grid, below annotation accuracy). Directions are not compared: for CTs with a non-orthonormal affine the
    permissive reader orthonormalises CT and masks differently although the arrays are voxel-aligned."""
    return (a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=tol)
            and np.all(np.abs(np.subtract(a.GetOrigin(), b.GetOrigin())) <= 0.5 * np.array(a.GetSpacing())))


def process(job):
    sid, folder, classes, out_dir = job
    rec = dict(id=sid, error='', missing=[], mismatch=[], voxels={}, slices={}, invalid_values=0, overlap_voxels=0,
               labelled_slices=0)
    try:
        ct = sitk.ReadImage(str(folder / 'ct.nii.gz'))
        arr = sitk.GetArrayViewFromImage(ct)
        d = np.array(ct.GetDirection()).reshape(3, 3)
        z_axis = 2 - int(np.abs(d[2]).argmax())  # numpy axis that runs inferior <-> superior
        plane = tuple(a for a in range(3) if a != z_axis)
        rec.update(axial_slices=arr.shape[z_axis], inplane='x'.join(str(arr.shape[a]) for a in plane),
                   spacing_xyz=[round(s, 4) for s in ct.GetSpacing()], pixel_type=ct.GetPixelIDTypeAsString(),
                   orientation=sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(ct.GetDirection()),
                   hu_min=float(arr.min()), hu_max=float(arr.max()), hu_mean=round(float(arr.mean()), 1))
        lab = np.zeros(arr.shape, np.uint8)
        for cid, name in enumerate(classes, 1):
            p = folder / 'segmentations' / f'{name}.nii.gz'
            if not p.exists():
                rec['missing'].append(name)
                continue
            m_img = sitk.ReadImage(str(p))
            if not same_grid(m_img, ct):
                rec['mismatch'].append(name)
                continue
            m = sitk.GetArrayViewFromImage(m_img)
            fg = m > 0
            n = int(np.count_nonzero(fg))
            if not n:
                continue
            rec['invalid_values'] += int(np.count_nonzero(m[fg] != 1))
            rec['overlap_voxels'] += int(np.count_nonzero(lab[fg]))  # later classes overwrite earlier ones
            lab[fg] = cid
            rec['voxels'][name] = n
            rec['slices'][name] = int(np.count_nonzero(fg.any(axis=plane)))
        rec['labelled_slices'] = int(np.count_nonzero(lab.any(axis=plane)))
        out = sitk.GetImageFromArray(lab)
        out.CopyInformation(ct)
        sitk.WriteImage(out, str(out_dir / 'labels' / f'{sid}.nii.gz'), True)
    except Exception as e:  # keep auditing the rest; the subject is excluded from the splits
        rec['error'] = f'{type(e).__name__}: {e}'
    return rec


def make_splits(recs, meta, seed, frac=(0.8, 0.1)):
    """Official meta.csv split when every usable subject has one, else a seeded patient/subject-level 80/10/10 split."""
    usable = sorted(r['id'] for r in recs if not r['error'] and not r['mismatch'] and r['labelled_slices'] > 0)
    cols = next(iter(meta.values())).keys() if meta else ()
    pcol = next((c for c in PATIENT_COLUMNS if c in cols), None)
    group = {s: (meta.get(s, {}).get(pcol) if pcol else '') or s for s in usable}
    if meta and all(meta.get(s, {}).get('split') in ('train', 'val', 'test') for s in usable):
        part = {s: meta[s]['split'] for s in usable}
        note = 'official `split` column of meta.csv'
        if 'val' not in part.values():  # TotalSegmentator v3 has train/test only: hold out 10% of each institute's train
            by_inst = {}
            for s in usable:
                if part[s] == 'train':
                    by_inst.setdefault(meta[s].get('institute', ''), set()).add(group[s])
            rng, held = np.random.default_rng(seed), set()
            for inst in sorted(by_inst):
                gs = sorted(by_inst[inst])
                rng.shuffle(gs)
                held.update(gs[:round(frac[1] * len(gs))])
            part = {s: 'val' if part[s] == 'train' and group[s] in held else part[s] for s in usable}
            note += f'; it has no validation scans, so {frac[1]:.0%} of each institute\'s training subjects (seed {seed}) form the validation split'
    else:
        groups = sorted(set(group.values()))
        np.random.default_rng(seed).shuffle(groups)
        n = len(groups)
        cut = {g: 'train' if i < frac[0] * n else 'val' if i < (frac[0] + frac[1]) * n else 'test'
               for i, g in enumerate(groups)}
        part = {s: cut[group[s]] for s in usable}
        note = f'random {pcol or "subject"}-level 80/10/10 split (seed {seed})'
    splits = {k: [s for s in usable if part[s] == k] for k in ('train', 'val', 'test')}
    owners = {}
    for s in usable:
        owners.setdefault(group[s], set()).add(part[s])
    leaks = sorted(g for g, ks in owners.items() if len(ks) > 1)
    return splits, note, pcol, leaks


def exclusion_reason(r):
    if r['error']:
        return r['error']
    if r['mismatch']:
        return 'mask on a different grid than the CT: ' + ', '.join(r['mismatch'])
    return 'no labelled voxels'


def stats(values):
    v = np.asarray(values, float)
    return f'{v.min():g} / {np.median(v):g} / {v.max():g}' if len(v) else 'n/a'


def write_reports(out, root, classes, recs, meta, split_info, seconds):
    splits, note, pcol, leaks = split_info
    split_of = {s: k for k, ids in splits.items() for s in ids}
    ok = [r for r in recs if not r['error']]
    meta_cols = list(next(iter(meta.values())).keys()) if meta else []

    with open(out / 'subjects.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        base = ['id', 'split', 'error', 'axial_slices', 'labelled_slices', 'inplane', 'spacing_xyz', 'orientation',
                'pixel_type', 'hu_min', 'hu_max', 'hu_mean', 'classes_present', 'missing_masks', 'mismatched_masks',
                'invalid_values', 'overlap_voxels']
        w.writerow(base + [f'meta_{c}' for c in meta_cols])
        for r in recs:
            w.writerow([r['id'], split_of.get(r['id'], 'excluded'), r['error'], r.get('axial_slices'),
                        r['labelled_slices'], r.get('inplane'), r.get('spacing_xyz'), r.get('orientation'),
                        r.get('pixel_type'), r.get('hu_min'), r.get('hu_max'), r.get('hu_mean'), len(r['voxels']),
                        len(r['missing']), len(r['mismatch']), r['invalid_values'], r['overlap_voxels']]
                       + [meta.get(r['id'], {}).get(c, '') for c in meta_cols])

    n_sub = Counter(n for r in ok for n in r['voxels'])
    vox = Counter()
    sl = Counter()
    for r in ok:
        vox.update(r['voxels'])
        sl.update(r['slices'])
    with open(out / 'class_stats.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['class_id', 'class', 'subjects', 'voxels', 'axial_slices'])
        for i, c in enumerate(classes, 1):
            w.writerow([i, c, n_sub[c], vox[c], sl[c]])

    excluded = {r['id']: exclusion_reason(r) for r in recs if r['id'] not in split_of}
    audit = dict(root=str(root), subjects_found=len(recs), subjects_with_meta=sum(r['id'] in meta for r in recs),
                 meta_columns=meta_cols, classes=len(classes), excluded=excluded,
                 subjects_missing_masks=sum(bool(r['missing']) for r in recs),
                 orientation=Counter(r.get('orientation') for r in ok), pixel_type=Counter(r.get('pixel_type') for r in ok),
                 invalid_label_values=sum(r['invalid_values'] for r in recs),
                 overlap_voxels=sum(r['overlap_voxels'] for r in recs),
                 subjects_with_overlap=sum(r['overlap_voxels'] > 0 for r in recs),
                 split_note=note, patient_column=pcol, patient_leaks=leaks,
                 split_sizes={k: len(v) for k, v in splits.items()},
                 split_labelled_slices={k: sum(r['labelled_slices'] for r in recs if split_of.get(r['id']) == k)
                                        for k in splits}, seconds=round(seconds))
    (out / 'audit.json').write_text(json.dumps(audit, indent=1, default=dict), encoding='utf-8')

    sp = np.array([r['spacing_xyz'] for r in ok]) if ok else np.zeros((0, 3))
    lines = [
        '# Dataset audit', '', f'- Root: `{root}`', '- Format: NIfTI (`ct.nii.gz` + one binary `segmentations/<structure>.nii.gz` per structure)',
        f'- Subjects found: {len(recs)}; with a meta.csv row: {audit["subjects_with_meta"]}; meta columns: {", ".join(meta_cols) or "none"}',
        f'- Unreadable subjects: {sum(bool(r["error"]) for r in recs)}; with a mask on a different grid: {sum(bool(r["mismatch"]) for r in recs)}; '
        f'missing some mask files: {audit["subjects_missing_masks"]}; excluded from splits: {len(excluded)}',
        f'- Structures (classes): {len(classes)} + background; ids = 1 + alphabetical index (see `classes.json`)',
        f'- Channels: 1 (CT, HU); pixel types: {dict(audit["pixel_type"])}; orientations: {dict(audit["orientation"])}',
        f'- Axial slices min/median/max: {stats([r["axial_slices"] for r in ok])}; labelled slices: {stats([r["labelled_slices"] for r in ok])}',
        f'- Spacing x / y / z in mm (min/median/max): {stats(sp[:, 0])} | {stats(sp[:, 1])} | {stats(sp[:, 2])}',
        f'- HU range: min {min((r["hu_min"] for r in ok), default="n/a")}, max {max((r["hu_max"] for r in ok), default="n/a")}; '
        f'subjects with values below -1024: {sum(r["hu_min"] < -1024 for r in ok)}',
        f'- Non-binary mask voxels: {audit["invalid_label_values"]}; overlapping structure voxels: {audit["overlap_voxels"]} '
        f'in {audit["subjects_with_overlap"]} subjects (later class id wins)',
        f'- Split: {note}. Sizes: {audit["split_sizes"]}; labelled axial slices: {audit["split_labelled_slices"]}',
        f'- Patient identifier column: {pcol or "none, so each image is treated as its own patient and leakage between scans of the same patient cannot be ruled out"}; '
        f'groups spanning splits: {len(leaks)}',
        '']
    for col in [c for c in GROUP_COLUMNS if c in meta_cols]:
        counts = {k: Counter(meta[s].get(col, '') for s in ids) for k, ids in splits.items()}
        lines += [f'## `{col}` per split', '', '| value | ' + ' | '.join(splits) + ' |', '|---|' + '---|' * len(splits)]
        for v in sorted({v for c in counts.values() for v in c}):
            lines.append(f'| {v or "(blank)"} | ' + ' | '.join(str(counts[k][v]) for k in splits) + ' |')
        lines.append('')
    lines += ['## Class frequencies (subjects containing the class)', '', '| id | class | subjects | voxels | axial slices |',
              '|---|---|---|---|---|']
    lines += [f'| {i} | {c} | {n_sub[c]} | {vox[c]} | {sl[c]} |' for i, c in enumerate(classes, 1)]
    if excluded:
        lines += ['', '## Excluded subjects', ''] + [f'- {k}: {v}' for k, v in sorted(excluded.items())]
    (out / 'audit.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='folder containing the TotalSegmentator subject folders')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='only the first N subjects (quick checks)')
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    subjects = find_subjects(root)
    if a.limit:
        subjects = dict(list(subjects.items())[:a.limit])
    if not subjects:
        raise SystemExit(f'no <subject>/ct.nii.gz found under {root}')
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    meta = read_meta(root)
    classes = sorted({p.name[:-7] for f in subjects.values() for p in (f / 'segmentations').glob('*.nii.gz')})
    print(f'{len(subjects)} subjects, {len(classes)} structures, meta rows: {len(meta)}, workers: {a.workers}', flush=True)
    t0, recs = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(process, [(s, f, classes, out) for s, f in subjects.items()], chunksize=2):
            recs.append(r)
            if len(recs) % 50 == 0 or len(recs) == len(subjects):
                print(f'{len(recs)}/{len(subjects)} subjects, {time.time() - t0:.0f}s', flush=True)
    split_info = make_splits(recs, meta, a.seed)
    (out / 'classes.json').write_text(json.dumps({'background': 0, **{c: i for i, c in enumerate(classes, 1)}}, indent=1),
                                      encoding='utf-8')
    (out / 'splits.json').write_text(json.dumps(dict(note=split_info[1], seed=a.seed, patient_column=split_info[2],
                                                     leaks=split_info[3], splits=split_info[0]), indent=1),
                                     encoding='utf-8')
    write_reports(out, root, classes, recs, meta, split_info, time.time() - t0)
    print((out / 'audit.md').read_text(encoding='utf-8')[:3000])


if __name__ == '__main__':
    main()
