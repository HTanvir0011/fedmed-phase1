"""CT thumbnails for the two diagrams (real test scans of TotalSegmentator v3, already 1.5 mm isotropic, RAS).
Radiological display: patient right on image left, anterior up. Writes figures_src/assets/*.png.
Usage: <nnv python> make_thumbs.py"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

ROOT = Path(r'C:\RR AA')
CT = ROOT / 'data' / 'TotalSegmentator_v3' / 'Totalsegmentator_dataset_v300'
LAB = ROOT / 'data' / 'prepared' / 'labels'
OUT = ROOT / 'paper_springer' / 'figures_src' / 'assets'
OUT.mkdir(parents=True, exist_ok=True)
NPG = ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85']


def axial(vol, z):
    assert nib.aff2axcodes(vol.affine) == ('R', 'A', 'S'), nib.aff2axcodes(vol.affine)
    a = np.asarray(vol.dataobj[:, :, z])
    return a[::-1, ::-1].T  # rows: anterior -> posterior, columns: patient right -> left


def window(a, level, width):
    lo, hi = level - width / 2, level + width / 2
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def crop_body(img, ct, pad=6):
    from scipy import ndimage
    lab, n = ndimage.label(ndimage.binary_opening(ct > -300, iterations=2))
    body = lab == (1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)))))  # largest part: no table
    img = np.where(body[..., None] if img.ndim == 3 else body, img, 0).astype(img.dtype)
    ys, xs = np.where(body)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
    return img[y0:y1, x0:x1]


def square(img, fill=0):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.full((s, s) + img.shape[2:], fill, img.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return out


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def overlay(gray, lab, alpha=0.55):
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(float)
    for k, c in enumerate(sorted(set(np.unique(lab)) - {0})):
        m = lab == c
        rgb[m] = (1 - alpha) * rgb[m] + alpha * hexrgb(NPG[k % len(NPG)])
    return rgb.astype(np.uint8)


def save(img, name, size=512):
    Image.fromarray(img).resize((size, size), Image.LANCZOS).save(OUT / f'{name}.png')


def pick_slice(lab, classes):
    """Axial index with the most voxels of the given class ids."""
    area = np.stack([(np.asarray(lab.dataobj) == c).sum(axis=(0, 1)) for c in classes]).sum(0)
    return int(area.argmax())


if __name__ == '__main__':
    ids = json.loads((ROOT / 'data' / 'prepared' / 'classes.json').read_text())
    site_of = json.loads((ROOT / 'results' / 'phase1' / 'SA_fedclasp_s0' / 'run' / 'sites.json').read_text())['site_of']
    import pandas as pd
    subj = pd.read_csv(ROOT / 'data' / 'prepared' / 'subjects.csv', keep_default_na=False)
    test = subj[(subj.split == 'test')]
    organs = [ids['liver'], ids['kidney_left'], ids['kidney_right'], ids['spleen']]
    chosen = {}
    for site in ['J', 'other', 'unknown']:
        cand = test[test.id.map(site_of) == site]
        cand = cand[cand.meta_study_type.str.contains('abdomen|thorax|whole|chest', case=False, regex=True)]
        chosen[site] = cand.id.iloc[0] if len(cand) else test[test.id.map(site_of) == site].id.iloc[0]
    chosen['main'] = chosen['J']
    meta = {}
    for name, sid in chosen.items():
        ct = nib.load(CT / sid / 'ct.nii.gz')
        lab = nib.load(LAB / f'{sid}.nii.gz')
        z = pick_slice(lab, organs)
        a = axial(ct, z).astype(float)
        l = axial(lab, z)
        soft = window(a, 40, 400)
        img = square(crop_body(soft, a))
        save(img, f'ct_{name}')
        if name == 'main':
            save(square(crop_body(window(a, -600, 1500), a)), 'ct_main_lung')
            save(square(crop_body(window(a, 400, 1800), a)), 'ct_main_bone')
            save(square(crop_body(overlay(soft, l), a)), 'ct_main_overlay')
        meta[name] = dict(id=sid, site=site_of.get(sid), z=z, study=str(subj.set_index('id').loc[sid, 'meta_study_type']),
                          age=str(subj.set_index('id').loc[sid, 'meta_age']))
    (OUT / 'thumbs.json').write_text(json.dumps(meta, indent=1))
    print(meta)
