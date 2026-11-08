"""Label maps from TotalSegmentator's released CT model (task 'total') for the evaluation scans, in our class ids.

    python totalseg_predict.py --root <folder with <id>/ct.nii.gz> --prepared data/prepared --out preds/totalseg

Use TotalSegmentator 2.18.0: its 'total' weights are the v2.0 ones (the changelog lists no retraining of the CT
'total' task since), trained on the training split of dataset v2.0.1, whose test split holds 65 of our 109 test scans
and none of its training scans. Runs at full resolution. Class ids are mapped to classes.json by structure name; a
class TotalSegmentator does not segment (vertebrae_L6 of dataset v3) stays background, so comparisons use the shared
classes. Scans already predicted are skipped, so a run stopped at --deadline continues where it left off.
"""
import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from totalsegmentator.map_to_binary import class_map
from totalsegmentator.python_api import totalsegmentator

from fedmed_lora import data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--prepared', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--deadline', type=float, default=0, help='unix time: stop (exit code 3) before starting a scan after it')
    a = ap.parse_args()
    classes = json.loads((Path(a.prepared) / 'classes.json').read_text(encoding='utf-8'))
    ts = class_map['total']
    lut = np.zeros(max(ts) + 1, np.uint8)
    for k, name in ts.items():
        lut[k] = classes.get(name, 0)
    print('our classes TotalSegmentator does not segment:', sorted(set(classes) - {'background'} - set(ts.values())))
    print('TotalSegmentator classes we do not have:', sorted(set(ts.values()) - set(classes)), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids, items = data.split_items(a.root, a.prepared, a.split)
    t0 = time.time()
    for k, (sid, (ct_path, lab_path)) in enumerate(zip(ids, items)):
        dst = out / f'{sid}.nii.gz'
        if dst.exists():
            continue
        if a.deadline and time.time() > a.deadline:
            print(f'deadline reached after {k} of {len(ids)} scans; run again to continue', flush=True)
            raise SystemExit(3)
        seg = totalsegmentator(str(ct_path), None, ml=True, task='total', device=a.device, quiet=True)
        img = nib.Nifti1Image(lut[np.asarray(seg.dataobj).astype(np.int64)], seg.affine, seg.header)
        img.set_data_dtype(np.uint8)
        tmp = out / f'{sid}.tmp.nii.gz'
        nib.save(img, tmp)
        tmp.replace(dst)
        if k == 0:  # orientation / mapping self-check on the first scan
            pr, _ = data.read_lps(dst)
            lab, _ = data.read_lps(lab_path)
            assert pr.shape == lab.shape, f'{sid}: prediction {pr.shape} vs reference {lab.shape}'
            cs = [c for c in np.unique(lab) if c]
            dice = np.mean([2 * ((pr == c) & (lab == c)).sum() / ((pr == c).sum() + (lab == c).sum()) for c in cs])
            print(f'self-check {sid}: mean Dice over {len(cs)} structures {dice:.3f}', flush=True)
            if dice < 0.5:
                dst.unlink()
                raise SystemExit(f'self-check failed (Dice {dice:.3f}): orientation or class mapping is wrong')
        print(f'{k + 1}/{len(ids)} {sid}: {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
