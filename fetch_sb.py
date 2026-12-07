"""Scenario S-B (real federation, CT): every external dataset fetched server to server inside a Kaggle CPU kernel and
packaged the way prepare_data.py packages TotalSegmentator, so training and evaluation run on it unchanged. Nothing
passes through this PC, and a dataset fits a kernel's 20 GB output. One kernel per dataset (each < 12 h), e.g.

    python kaggle_run.py push fedmed-sb-kits23 --cpu -- bash -c "python fetch_sb.py kits23 --classes {PREPARED}/classes.json --out /kaggle/working/sb"
    python kaggle_run.py push fedmed-sb-amos --cpu -- bash -c "python fetch_sb.py amos --classes {PREPARED}/classes.json --out /kaggle/working/sb"
    python kaggle_run.py push fedmed-sb-ped-0 --cpu -- bash -c "pip install -q 'pydicom<3' dcmrtstruct2nii &&
        python fetch_sb.py pediatric --part 0 --parts 2 --workers 4 --classes {PREPARED}/classes.json --out /kaggle/working/sb"
    (and fedmed-sb-ped-1 with --part 1: all 359 patients in one kernel ran past Kaggle's 12 h limit)

(paths inside one quoted bash -c string: Git Bash rewrites a lone /kaggle/... argument into a Windows path; the
RTSTRUCT converter dcmrtstruct2nii 5 still calls pydicom.read_file, which pydicom 3 removed.)

A package: <out>/ct/<id>/ct.nii.gz (LPS, 1.5 mm isotropic, int16) and <out>/prepared/labels/<id>.nii.gz (uint8, our 117
TotalSegmentator class ids from --classes, on exactly the CT's grid), subjects.csv (id, split, labelled_slices,
meta_dataset), splits.json (seeded 70/10/20 per dataset; one scan per patient in all three datasets) and classes.json.
Labels map per configs/label_sets/sb_maps.yaml; what a dataset does not label stays background and is not annotated at
that site (configs/label_sets/sb.yaml). Cases already written are kept, so a kernel can be run again.
In a training session, `merge` links TotalSegmentator (site `totalseg`, its own splits) and the packages into one
data.root / data.prepared; train with federated.client_key=dataset federated.label_sets=configs/label_sets/sb.yaml.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml
from scipy import ndimage

from fedmed_lora.data import find_subjects, label_path

HERE = Path(__file__).resolve().parent
MAPS = yaml.safe_load((HERE / 'configs' / 'label_sets' / 'sb_maps.yaml').read_text(encoding='utf-8'))
NBIA = 'https://services.cancerimagingarchive.net/nbia-api/services/v1'  # TCIA's public API: no login for open collections
AMOS_ZIP = 'https://zenodo.org/api/records/7155725/files/amos22.zip/content', '67717b2a483ac0744c89c3016b7aaef7'
AMOS_NAMES = {1: 'spleen', 2: 'right kidney', 3: 'left kidney', 4: 'gall bladder', 5: 'esophagus', 6: 'liver',
              7: 'stomach', 8: 'arota', 9: 'postcava', 10: 'pancreas', 11: 'right adrenal gland',
              12: 'left adrenal gland', 13: 'duodenum', 14: 'bladder', 15: 'prostate/uterus'}  # what sb_maps.yaml assumes
# ('arota': the release's own spelling of label 8, the aorta)
UNMAPPED = ('Bones', 'Femoral-Head', 'Lung', 'Spinal-Canal', 'Skin', 'Gonads', 'Thymus', 'Uterus', 'UteroCervix', 'Breast')
SPACING, SPLIT = 1.5, (0.7, 0.1)  # train, validation; the rest is test


def resample(img, label=False, ref=None, spacing=SPACING):
    """img on an isotropic `spacing` grid with its origin and direction (or on `ref`'s grid): CT linear to int16 (air
    outside), labels nearest neighbour to uint8."""
    if ref is None:
        size = [max(1, math.ceil(n * s / spacing)) for n, s in zip(img.GetSize(), img.GetSpacing())]
        ref = sitk.Image(size, sitk.sitkUInt8)
        ref.SetSpacing([spacing] * 3)
        ref.SetOrigin(img.GetOrigin())
        ref.SetDirection(img.GetDirection())
    return sitk.Resample(img, ref, sitk.Transform(), sitk.sitkNearestNeighbor if label else sitk.sitkLinear,
                         0 if label else -1024, sitk.sitkUInt8 if label else sitk.sitkInt16)


def load_ct(path):
    """A CT on our grid: reoriented to LPS (as data.read_lps reads it), then 1.5 mm isotropic."""
    return resample(sitk.DICOMOrient(sitk.ReadImage(str(path)), 'LPS'))


def mapped(lab, table):
    """{class name: mask} from a label array and {source id: class name or None}; several sources may share a class."""
    out = {}
    for src, name in table.items():
        if name:
            out[name] = out.get(name, False) | (lab == int(src))
    return out


def sided(lab, ct, table):
    """As mapped(), for labels drawn on both sides at once (`<side>` in the class name): every connected piece of these
    labels together (so a tumour or cyst goes with its kidney) is the patient's left if its centre lies left of the
    body's centre (LPS arrays: x grows towards the patient's left; body = voxels above -500 HU)."""
    pieces, n = ndimage.label(np.isin(lab, [int(s) for s in table]))
    mid = np.nonzero(ct > -500)[2].mean()
    left = np.zeros(n + 1, bool)
    left[1:] = np.array(ndimage.center_of_mass(pieces > 0, pieces, range(1, n + 1))).reshape(-1, 3)[:, 2] > mid if n else []
    out = {}
    for src, name in table.items():
        for side, keep in (('left', left[pieces]), ('right', ~left[pieces] & (pieces > 0))):
            c = name.replace('<side>', side)
            out[c] = out.get(c, False) | ((lab == int(src)) & keep)
    return out


def write_case(out, sid, dataset, ct, masks, ids):
    """CT + one uint8 label map (larger structures first, so a smaller one keeps the voxels two of them share)."""
    lab = np.zeros(sitk.GetArrayViewFromImage(ct).shape, np.uint8)
    for name, m in sorted(masks.items(), key=lambda kv: -int(np.sum(kv[1]))):
        lab[np.asarray(m, bool)] = ids[name]
    img = sitk.GetImageFromArray(lab)
    img.CopyInformation(ct)
    (Path(out) / 'ct' / sid).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'prepared' / 'labels').mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(Path(out) / 'ct' / sid / 'ct.nii.gz'), useCompression=True)
    sitk.WriteImage(img, str(Path(out) / 'prepared' / 'labels' / f'{sid}.nii.gz'), useCompression=True)
    case = dict(dataset=dataset, labelled_slices=int(lab.reshape(len(lab), -1).any(1).sum()),
                classes=sorted(n for n, m in masks.items() if np.any(m)))
    (Path(out) / 'prepared' / 'cases').mkdir(parents=True, exist_ok=True)
    (Path(out) / 'prepared' / 'cases' / f'{sid}.json').write_text(json.dumps(case), encoding='utf-8')


def done(out, sid):
    return (Path(out) / 'prepared' / 'cases' / f'{sid}.json').exists()


def write_index(out, classes, seed=0):
    """subjects.csv, splits.json and classes.json of a package, from its cases/*.json: a seeded 70/10/20 split within
    every dataset."""
    prep = Path(out) / 'prepared'
    cases = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in sorted((prep / 'cases').glob('*.json'))}
    splits = {'train': [], 'val': [], 'test': []}
    for ds in sorted({c['dataset'] for c in cases.values()}):
        ids = sorted(s for s, c in cases.items() if c['dataset'] == ds)
        order = [ids[k] for k in np.random.default_rng([seed, zlib.crc32(ds.encode())]).permutation(len(ids))]
        a, b = round(SPLIT[0] * len(ids)), round((SPLIT[0] + SPLIT[1]) * len(ids))
        for k, part in zip(splits, (order[:a], order[a:b], order[b:])):
            splits[k] += sorted(part)
    split_of = {s: k for k, ids in splits.items() for s in ids}
    with open(prep / 'subjects.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'split', 'labelled_slices', 'meta_dataset'])
        for s, c in cases.items():
            w.writerow([s, split_of[s], c['labelled_slices'], c['dataset']])
    (prep / 'splits.json').write_text(json.dumps(dict(note=f'seeded {SPLIT[0]:.0%}/{SPLIT[1]:.0%}/rest per dataset',
                                                      seed=seed, splits=splits), indent=1), encoding='utf-8')
    shutil.copyfile(classes, prep / 'classes.json')
    print({ds: {k: sum(cases[s]['dataset'] == ds for s in v) for k, v in splits.items()}
           for ds in sorted({c['dataset'] for c in cases.values()})}, flush=True)


def class_ids(classes):
    ids = {n: i for n, i in json.loads(Path(classes).read_text(encoding='utf-8')).items() if i}
    names = {n.replace('<side>', s) for t in MAPS.values() for n in t.values() if n for s in ('left', 'right')}
    missing = sorted(n for n in names if n not in ids)
    if missing:
        raise SystemExit(f'sb_maps.yaml names classes that {classes} does not have: {missing}')
    return ids


def kits23(out, classes, src=None):
    """KiTS23 (489 cases, CC BY-NC-SA): the official repository holds the segmentations, its download script the CTs."""
    ids = class_ids(classes)
    if src is None:
        src = Path('/tmp/kits23')
        if not src.exists():
            subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/neheller/kits23', str(src)], check=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', str(src)], check=True)
        subprocess.run(['kits23_download_data'], cwd=src, check=True)
    cases = sorted(p for p in (Path(src) / 'dataset').glob('case_*') if (p / 'imaging.nii.gz').exists())
    print(f'{len(cases)} KiTS23 cases', flush=True)
    for k, case in enumerate(cases, 1):
        sid = f'kits23_{case.name}'
        if not done(out, sid):
            ct = load_ct(case / 'imaging.nii.gz')
            lab = sitk.GetArrayFromImage(resample(sitk.ReadImage(str(case / 'segmentation.nii.gz')), label=True, ref=ct))
            write_case(out, sid, 'kits23', ct, sided(lab, sitk.GetArrayViewFromImage(ct), MAPS['kits23']), ids)
        if k % 50 == 0 or k == len(cases):
            print(f'{k}/{len(cases)}', flush=True)
    write_index(out, classes)


def fetch(url, md5, dst):
    subprocess.run(['curl', '-fL', '--retry', '10', '--retry-delay', '30', '--retry-all-errors', '-C', '-', '-o', str(dst),
                    url], check=True)
    subprocess.run(['bash', '-c', f"echo '{md5}  {dst}' | md5sum -c -"], check=True)


def amos(out, classes, src=None):
    """AMOS22 (CC BY 4.0): the CT scans with public labels (ids up to 500; train + validation, 300 scans)."""
    ids = class_ids(classes)
    if src is None:
        src, zp = Path('/tmp/amos/amos22'), Path('/tmp/amos/amos22.zip')
        if not (src / 'dataset.json').exists():
            zp.parent.mkdir(parents=True, exist_ok=True)
            fetch(*AMOS_ZIP, zp)
            with zipfile.ZipFile(zp) as z:
                z.extractall(zp.parent, [n for n in z.namelist() if n.startswith('amos22/') and '__MACOSX' not in n
                                         and (n.endswith('dataset.json') or '/labels' in n or '/imagesTr/' in n
                                              or '/imagesVa/' in n)])
    names = {int(k): v.strip().lower() for k, v in json.loads((Path(src) / 'dataset.json').read_text())['labels'].items()
             if int(k)}
    if names != AMOS_NAMES:  # the label ids sb_maps.yaml maps are not the ones this release uses
        raise SystemExit(f'AMOS labels differ from those sb_maps.yaml assumes: {names}')
    scans = sorted(p for d in ('labelsTr', 'labelsVa') for p in (Path(src) / d).glob('amos_*.nii.gz')
                   if int(p.name[5:9]) <= 500)  # 501-600 are MRI
    print(f'{len(scans)} AMOS CT scans with labels', flush=True)
    for k, lp in enumerate(scans, 1):
        sid = f'amos_{lp.name[5:9]}'
        if not done(out, sid):
            ct = load_ct(lp.parent.parent / lp.parent.name.replace('labels', 'images') / lp.name)
            lab = sitk.GetArrayFromImage(resample(sitk.ReadImage(str(lp)), label=True, ref=ct))
            write_case(out, sid, 'amos', ct, mapped(lab, MAPS['amos']), ids)
        if k % 50 == 0 or k == len(scans):
            print(f'{k}/{len(scans)}', flush=True)
    write_index(out, classes)


def pairs(series):
    """{patient: (CT series UID, RTSTRUCT series UID)} for the patients with exactly one of each."""
    by = {}
    for s in series:
        by.setdefault(s['PatientID'], {}).setdefault(s['Modality'], []).append(s['SeriesInstanceUID'])
    return {p: (m['CT'][0], m['RTSTRUCT'][0]) for p, m in sorted(by.items())
            if len(m.get('CT', [])) == 1 and len(m.get('RTSTRUCT', [])) == 1}


def get_series(uid, dst, tries=8):
    """Unzip one series (DICOM files) from TCIA into dst."""
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.zip')
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(f'{NBIA}/getImage?SeriesInstanceUID={uid}', timeout=600) as r, open(tmp, 'wb') as fh:
                shutil.copyfileobj(r, fh, 1 << 22)
            with zipfile.ZipFile(tmp) as z:
                z.extractall(dst)
            tmp.unlink()
            return
        except Exception as err:  # TCIA answers 5xx now and then
            if attempt == tries:
                raise
            print(f'{uid}: {err}; retry {attempt} in {30 * attempt} s', flush=True)
            time.sleep(30 * attempt)


def roi_key(name):
    """A contour's name as sb_maps.yaml writes it: the RTSTRUCT holds 'Kidney Right', dcmrtstruct2nii's file 'Kidney-Right'
    (18 Nov: matching the raw names dropped every two-word organ)."""
    return name.replace(' ', '-')


def unknown(names):
    """Contour names neither mapped (sb_maps.yaml) nor known to be left out: reported, to extend the map if needed."""
    return [n for n in names if roi_key(n) not in MAPS['pediatric'] and not roi_key(n).startswith(UNMAPPED)]


def named_masks(files, ct):
    """{class name: mask on ct's grid} from mask_<contour name>.nii.gz files, per sb_maps.yaml, and the names among
    them that unknown() reports."""
    out, names = {}, [Path(f).name[len('mask_'):].removesuffix('.nii.gz') for f in files]
    for f, name in zip(files, names):
        target = MAPS['pediatric'].get(roi_key(name))
        if target:
            m = sitk.GetArrayFromImage(resample(sitk.ReadImage(str(f)), label=True, ref=ct)) > 0
            out[target] = out.get(target, False) | m
    return out, unknown(names)


def one_patient(job):
    pid, ct_uid, rt_uid, out, ids = job
    from dcmrtstruct2nii import dcmrtstruct2nii, list_rt_structs  # installed in the kernel only
    work = Path('/tmp/ped') / pid
    shutil.rmtree(work, ignore_errors=True)
    try:
        get_series(ct_uid, work / 'ct')
        get_series(rt_uid, work / 'rt')
        rt, ct_dir = next((work / 'rt').rglob('*.dcm')), next((work / 'ct').rglob('*.dcm')).parent
        names = list_rt_structs(str(rt))  # only the mapped contours: rasterising skin and bones took most of the time
        dcmrtstruct2nii(str(rt), str(ct_dir), str(work / 'nii'), mask_foreground_value=1,
                        structures=[n for n in names if roi_key(n) in MAPS['pediatric']])
        ct = load_ct(work / 'nii' / 'image.nii.gz')
        masks, _ = named_masks(sorted((work / 'nii').glob('mask_*.nii.gz')), ct)
        write_case(out, f'pediatric_{pid}', 'pediatric', ct, masks, ids)
        new = unknown(names)
        return pid, f'{len(masks)} classes' + (f'; unknown contours {new}' if new else '')
    except Exception as err:  # reported; the patient is simply missing from the package (rerun the kernel to retry)
        return pid, f'FAILED: {err!r}'
    finally:
        shutil.rmtree(work, ignore_errors=True)


def pediatric(out, classes, part=0, parts=1, limit=0, workers=1):
    """Pediatric-CT-SEG (TCIA, 359 patients, CC BY 4.0): CT series + RTSTRUCT contours, one patient per worker."""
    ids = class_ids(classes)
    with urllib.request.urlopen(f'{NBIA}/getSeries?Collection=Pediatric-CT-SEG', timeout=300) as r:
        todo = list(pairs(json.load(r)).items())[part::parts]
    todo = [(p, c, s, out, ids) for p, (c, s) in (todo[:limit] if limit else todo) if not done(out, f'pediatric_{p}')]
    print(f'part {part}/{parts}: {len(todo)} patients to convert', flush=True)
    t0, failed = time.time(), []
    with ProcessPoolExecutor(workers) as pool:
        for k, (pid, note) in enumerate(pool.map(one_patient, todo), 1):
            failed += [pid] if note.startswith('FAILED') else []
            print(f'{k}/{len(todo)} {pid}: {note} ({(time.time() - t0) / 60:.0f} min)', flush=True)
    write_index(out, classes)
    if failed:
        print(f'{len(failed)} patients failed: {failed}', flush=True)


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:  # no symlink privilege (Windows tests): copy instead
        shutil.copyfile(src, dst)


def merge(out, ts_root, ts_prepared, packages):
    """One data.root (<out>/root) and data.prepared (<out>/prepared) for S-B training in a session, by links:
    TotalSegmentator as site `totalseg` with its own splits, plus every package's subjects as they are."""
    root, prep, ts_prepared = Path(out) / 'root', Path(out) / 'prepared', Path(ts_prepared)
    rows, splits = [], {'train': [], 'val': [], 'test': []}
    folders = find_subjects(ts_root)
    with open(ts_prepared / 'subjects.csv', encoding='utf-8') as fh:
        ts_rows = {r['id']: r for r in csv.DictReader(fh)}
    sources = [(folders, ts_prepared, json.loads((ts_prepared / 'splits.json').read_text(encoding='utf-8'))['splits'],
                lambda s: dict(labelled_slices=ts_rows[s]['labelled_slices'], meta_dataset='totalseg'))]
    for pkg in map(Path, packages):
        with open(pkg / 'prepared' / 'subjects.csv', encoding='utf-8') as fh:
            pr = {r['id']: r for r in csv.DictReader(fh)}
        if json.loads((pkg / 'prepared' / 'classes.json').read_text()) != json.loads((ts_prepared / 'classes.json').read_text()):
            raise SystemExit(f'{pkg}: classes.json differs from TotalSegmentator\'s')
        sources.append((find_subjects(pkg / 'ct'), pkg / 'prepared',
                        json.loads((pkg / 'prepared' / 'splits.json').read_text(encoding='utf-8'))['splits'],
                        lambda s, pr=pr: dict(labelled_slices=pr[s]['labelled_slices'], meta_dataset=pr[s]['meta_dataset'])))
    for folders_, prep_, split_, row in sources:
        for k, sids in split_.items():
            for s in sids:
                lab = label_path(prep_, s)
                link(folders_[s] / 'ct.nii.gz', root / s / 'ct.nii.gz')
                link(lab, prep / 'labels' / (s + ('.nii.gz' if lab.name.endswith('.gz') else '.nii')))
                rows.append(dict(id=s, split=k, **row(s)))
                splits[k].append(s)
    with open(prep / 'subjects.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, ['id', 'split', 'labelled_slices', 'meta_dataset'])
        w.writeheader()
        w.writerows(rows)
    (prep / 'splits.json').write_text(json.dumps(dict(note='TotalSegmentator splits + S-B packages', splits=splits),
                                                 indent=1), encoding='utf-8')
    shutil.copyfile(ts_prepared / 'classes.json', prep / 'classes.json')
    print({k: len(v) for k, v in splits.items()}, 'subjects in', root, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', choices=['kits23', 'amos', 'pediatric', 'merge'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--classes', help='classes.json of the TotalSegmentator preparation (our 117 class ids)')
    ap.add_argument('--src', help='kits23 / amos: an existing download (skips fetching)')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='pediatric: only the first N patients of this part (a trial run)')
    ap.add_argument('--workers', type=int, default=1, help='pediatric: patients converted in parallel')
    ap.add_argument('--ts-root', help='merge: TotalSegmentator CT root')
    ap.add_argument('--ts-prepared', help='merge: TotalSegmentator prepared folder')
    ap.add_argument('--packages', nargs='*', default=[], help='merge: package folders (each with ct/ and prepared/)')
    a = ap.parse_args()
    if not Path(a.out).is_absolute():  # 17 Nov: Git Bash turned /kaggle/working/kits23 into C:/Program Files/Git/..., which
        sys.exit(f'--out must be an absolute path (on Kaggle under /kaggle/working), got {a.out!r}')  # Kaggle did not keep
    if a.dataset == 'merge':
        return merge(a.out, a.ts_root, a.ts_prepared, a.packages)
    if not a.classes:
        sys.exit('--classes is needed: the classes.json of the TotalSegmentator preparation')
    if a.dataset == 'kits23':
        kits23(a.out, a.classes, a.src)
    elif a.dataset == 'amos':
        amos(a.out, a.classes, a.src)
    else:
        pediatric(a.out, a.classes, a.part, a.parts, a.limit, a.workers)
    size = sum(p.stat().st_size for p in Path(a.out).rglob('*') if p.is_file())
    print(f'{a.out}: {size / 1e9:.2f} GB', flush=True)


if __name__ == '__main__':
    main()
