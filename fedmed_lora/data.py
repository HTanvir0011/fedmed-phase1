"""TotalSegmentator data: discovery, LPS volume I/O, slice preprocessing for SAM, box prompts, sample streams."""
import csv
import io
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# 209 TotalSegmentator v3 files have slightly non-orthonormal direction cosines, which ITK refuses by default;
# its permissive NIfTI reader orthonormalises them instead (ITK rereads this variable for every file).
os.environ.setdefault('ITK_NIFTI_SFORM_PERMISSIVE', '1')
sitk.ProcessObject.SetGlobalWarningDisplay(False)  # otherwise it warns on stderr at every read of those files
import torch
import torch.nn.functional as F
from scipy import ndimage

SAM_SIZE = 1024
PIXEL_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)  # SAM's ImageNet statistics on a 0-255 scale
PIXEL_STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)


def find_subjects(root):
    """Map subject id -> folder for every folder holding ct.nii.gz (the dataset root may be nested)."""
    root = Path(root)
    for pattern in ('*/ct.nii.gz', '*/*/ct.nii.gz', '*/*/*/ct.nii.gz'):
        cts = sorted(root.glob(pattern))
        if cts:
            return {p.parent.name: p.parent for p in cts}
    return {}


def read_meta(root):
    """meta.csv rows keyed by image id, {} if absent. The delimiter is sniffed (TotalSegmentator uses ';')."""
    root = Path(root)
    hits = [*root.glob('meta.csv'), *root.glob('*/meta.csv'), *root.glob('*/*/meta.csv')]
    if not hits:
        return {}
    text = hits[0].read_text(encoding='utf-8-sig')
    rows = list(csv.DictReader(io.StringIO(text), delimiter=';' if text.count(';') > text.count(',') else ','))
    if not rows:
        return {}
    key = 'image_id' if 'image_id' in rows[0] else next(iter(rows[0]))
    return {r[key]: r for r in rows}


def label_path(prepared, sid):
    """Merged label map of a subject: <id>.nii.gz as prepare_data.py writes it, or <id>.nii where a Kaggle dataset
    upload unpacked it."""
    p = Path(prepared) / 'labels' / f'{sid}.nii.gz'
    return p if p.exists() or not p.with_suffix('').exists() else p.with_suffix('')


def split_items(root, prepared, split):
    """Subject ids of a split and their (ct.nii.gz, merged label) paths, as written by prepare_data.py."""
    folders = find_subjects(root)
    ids = json.loads((Path(prepared) / 'splits.json').read_text(encoding='utf-8'))['splits'][split]
    return ids, [(folders[i] / 'ct.nii.gz', label_path(prepared, i)) for i in ids]


def read_lps(path):
    """Read a volume reoriented to LPS: array axes are (z inferior->superior, y anterior->posterior, x right->left)."""
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), 'LPS')
    return sitk.GetArrayFromImage(img), img


def spacing_zyx(img):
    return img.GetSpacing()[::-1]


def resized_hw(h, w, spacing_yx):
    """Size of the slice inside the 1024 canvas: the longest *physical* side becomes 1024 px (handles anisotropic pixels)."""
    ph, pw = h * spacing_yx[0], w * spacing_yx[1]
    s = SAM_SIZE / max(ph, pw)
    return min(SAM_SIZE, max(1, round(ph * s))), min(SAM_SIZE, max(1, round(pw * s)))


def sam_image(hu, windows, hw, norm='imagenet'):
    """HU slice (H, W) -> normalised, zero-padded SAM input (3, 1024, 1024). Channel i is CT window i scaled to 0-255,
    then normalised with SAM's pixel statistics ('imagenet') or scaled to 0-1 ('unit', what MedSAM was trained on)."""
    if norm not in ('imagenet', 'unit'):
        raise ValueError(f'pixel_norm must be imagenet or unit, got {norm!r}')
    x = torch.as_tensor(hu, dtype=torch.float32)
    rgb = torch.stack([((x - lo) / (hi - lo)).clamp(0, 1) * 255 for lo, hi in windows])
    rgb = F.interpolate(rgb[None], size=hw, mode='bilinear', align_corners=False)[0]
    out = torch.zeros(3, SAM_SIZE, SAM_SIZE)
    out[:, :hw[0], :hw[1]] = (rgb - PIXEL_MEAN) / PIXEL_STD if norm == 'imagenet' else rgb / 255
    return out


def class_boxes(lab, min_pixels=1):
    """{class id: (x0, y0, x1, y1)} tight boxes, inclusive pixel indices, one per class (all its components)."""
    counts = np.bincount(lab.ravel())
    boxes = {}
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl is not None and counts[i + 1] >= min_pixels:
            sy, sx = sl
            boxes[i + 1] = (sx.start, sy.start, sx.stop - 1, sy.stop - 1)
    return boxes


def to_sam_box(box, orig_hw, new_hw, rng=None, expand=0.0, shift=0.0):
    """Original-pixel box -> 1024-frame box. `expand`: each side grows by U(0, expand) px (the paper's perturbation);
    `shift`: each coordinate moves by U(-shift, shift) px (imperfect localisation, may cut the structure)."""
    (h, w), (nh, nw) = orig_hw, new_hw
    fy, fx = nh / h, nw / w
    b = np.array([box[0] * fx, box[1] * fy, (box[2] + 1) * fx - 1, (box[3] + 1) * fy - 1], np.float32)
    if expand:
        b += rng.uniform(0, expand, 4).astype(np.float32) * np.array([-1, -1, 1, 1], np.float32)
    if shift:
        b += rng.uniform(-shift, shift, 4).astype(np.float32)
    b[[0, 2]] = np.clip(np.sort(b[[0, 2]]), 0, nw - 1)
    b[[1, 3]] = np.clip(np.sort(b[[1, 3]]), 0, nh - 1)
    return b


def random_affine(hu, lab, rng, max_deg=10.0, scale=(0.9, 1.1)):
    """Paired rotation + scaling about the slice centre (bilinear HU, nearest labels). No flips: they swap left/right classes."""
    h, w = hu.shape
    a, s = np.deg2rad(rng.uniform(-max_deg, max_deg)), rng.uniform(*scale)
    c, n = np.cos(a) / s, np.sin(a) / s
    theta = torch.tensor([[[c, -n * h / w, 0.0], [n * w / h, c, 0.0]]], dtype=torch.float32)  # rigid in pixel space
    grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
    img = F.grid_sample(torch.as_tensor(hu, dtype=torch.float32)[None, None] + 1024, grid, align_corners=False) - 1024
    seg = F.grid_sample(torch.as_tensor(lab, dtype=torch.float32)[None, None], grid, mode='nearest', align_corners=False)
    return img[0, 0].numpy(), seg[0, 0].numpy().astype(np.uint8)


def make_sample(hu, lab, spacing_yx, dcfg, pcfg, rng, train):
    """One slice -> SAM image, one box prompt per present class, and the matching binary target masks (original res)."""
    if train and dcfg['augment']:
        hu, lab = random_affine(hu, lab, rng)
    boxes = class_boxes(lab, pcfg['min_pixels_train'] if train else 1)
    if not boxes:
        return None
    ids = sorted(boxes)
    if train and len(ids) > pcfg['max_prompts']:
        ids = sorted(rng.choice(ids, pcfg['max_prompts'], replace=False).tolist())
    hw = resized_hw(*hu.shape, spacing_yx)
    sam_boxes = np.stack([to_sam_box(boxes[c], hu.shape, hw, rng, expand=pcfg['expand_px']) for c in ids])
    return dict(image=sam_image(hu, dcfg['windows'], hw, dcfg.get('pixel_norm', 'imagenet')), boxes=torch.from_numpy(sam_boxes),
                classes=torch.tensor(ids), masks=torch.from_numpy(np.stack([lab == c for c in ids])), hw=hw, orig=hu.shape)


def labelled_slices(lab):
    return np.flatnonzero(lab.reshape(len(lab), -1).max(1))


class TrainStream(torch.utils.data.IterableDataset):
    """Endless training samples: load a random volume once, then yield `slices_per_volume` random labelled slices from it."""

    def __init__(self, items, dcfg, pcfg, seed):
        self.items, self.dcfg, self.pcfg, self.seed = items, dcfg, pcfg, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            ct_path, lab_path = self.items[rng.integers(len(self.items))]
            ct, img = read_lps(ct_path)
            lab, _ = read_lps(lab_path)
            zs = labelled_slices(lab)
            for z in rng.choice(zs, min(self.dcfg['slices_per_volume'], len(zs)), replace=False):
                s = make_sample(ct[z], lab[z], spacing_zyx(img)[1:], self.dcfg, self.pcfg, rng, train=True)
                if s is not None:
                    yield s


def load_val_slices(items, n, per_volume, seed):
    """Fixed validation set: `per_volume` random labelled slices from each of the first ceil(n / per_volume) volumes
    (n <= 0: from every volume)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(len(items))[: len(items) if n <= 0 else -(-n // per_volume)]:
        ct, img = read_lps(items[i][0])
        lab, _ = read_lps(items[i][1])
        zs = labelled_slices(lab)
        for z in sorted(rng.choice(zs, min(per_volume, len(zs)), replace=False)):
            out.append((ct[z].copy(), lab[z].copy(), spacing_zyx(img)[1:]))
    return out if n <= 0 else out[:n]
