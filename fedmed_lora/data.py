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


PROMPT_KINDS = ('tight', 'shift', 'loose', 'none')


def prompt_box(kind, c, box, box3d, orig_hw, hw, rng, pcfg):
    """One training prompt of the given kind: 'tight' (the paper's expanded box), 'shift' (each coordinate moves by up
    to prompt.shift_px), 'loose' (the slice's crop of the structure's 3D box, as one box drawn per scan would give;
    tight if unknown) or 'none' (NaN: a class token alone, for prompt-free decoding)."""
    if kind == 'none':
        return np.full(4, np.nan, np.float32)
    if kind == 'loose' and box3d is not None and c in box3d:
        return to_sam_box(box3d[c], orig_hw, hw)
    if kind == 'shift':
        return to_sam_box(box, orig_hw, hw, rng, shift=pcfg['shift_px'])
    return to_sam_box(box, orig_hw, hw, rng, expand=pcfg['expand_px'])


def add_absent(s, absent):
    """Naive partial-label baseline: classes this site does not annotate are trained as absent (token-only prompt,
    empty target), as when datasets with different label sets are merged without care."""
    if s is None or not len(absent):
        return s
    k = len(absent)
    return dict(s, boxes=torch.cat([s['boxes'], torch.full((k, 4), float('nan'))]),
                classes=torch.cat([s['classes'], torch.as_tensor(absent, dtype=s['classes'].dtype)]),
                masks=torch.cat([s['masks'], torch.zeros((k, *s['masks'].shape[1:]), dtype=s['masks'].dtype)]))


def absent_on_slice(lab_z, annotated, ncls):
    """Annotated class ids with no voxel on this slice: a token-only prompt for one of them must give an empty mask.
    annotated: the site's label set as an array (None: every class 1..ncls). Classes the site does not annotate are
    never used, since their absence on the slice is unknown there."""
    pool = np.arange(1, ncls + 1) if annotated is None else np.asarray(annotated)
    return np.setdiff1d(pool, np.unique(lab_z))


def make_sample(hu, lab, spacing_yx, dcfg, pcfg, rng, train, allowed=None, box3d=None):
    """One slice -> SAM image, one box prompt per present class, and the matching binary target masks (original res).
    allowed: the class ids this site annotates (None: all); other structures get no prompt and no target, so an
    unannotated structure is never taught as background. box3d: {class: in-plane box of its 3D extent}, for 'loose'
    prompts. prompt.mix (training only): probability of each kind in PROMPT_KINDS; default: tight boxes only."""
    if train and dcfg['augment']:
        hu, lab = random_affine(hu, lab, rng)
    boxes = class_boxes(lab, pcfg['min_pixels_train'] if train else 1)
    if allowed is not None:
        boxes = {c: b for c, b in boxes.items() if c in allowed}
    if not boxes:
        return None
    ids = sorted(boxes)
    if train and len(ids) > pcfg['max_prompts']:
        ids = sorted(rng.choice(ids, pcfg['max_prompts'], replace=False).tolist())
    hw = resized_hw(*hu.shape, spacing_yx)
    mix = pcfg.get('mix') if train else None
    if mix:
        p = np.array([mix.get(k, 0.0) for k in PROMPT_KINDS], float)
        kinds = rng.choice(PROMPT_KINDS, len(ids), p=p / p.sum())
        sam_boxes = np.stack([prompt_box(k, c, boxes[c], box3d, hu.shape, hw, rng, pcfg) for k, c in zip(kinds, ids)])
    else:
        sam_boxes = np.stack([to_sam_box(boxes[c], hu.shape, hw, rng, expand=pcfg['expand_px']) for c in ids])
    return dict(image=sam_image(hu, dcfg['windows'], hw, dcfg.get('pixel_norm', 'imagenet')), boxes=torch.from_numpy(sam_boxes),
                classes=torch.tensor(ids), masks=torch.from_numpy(np.stack([lab == c for c in ids])), hw=hw, orig=hu.shape,
                counts=np.bincount(lab.ravel()),  # pixels per class on the (augmented) slice: presence targets
                **({'coarse': coarse_target(lab, hw, pcfg['num_classes'])} if train and pcfg.get('locate') else {}))


def coarse_target(lab, hw, ncls, cell=16):
    """model.locate: the share of each cell of the image embedding's grid (cell x cell pixels of SAM's 1024 frame, in
    which the slice fills hw) covered by each class 1..ncls: (ncls, ceil(h / cell), ceil(w / cell)) float16.
    (Cell-occupancy targets, 1 wherever the class has a pixel, were no better on frozen features, thin structures
    included: probe of 15 Nov.)"""
    # shortcut: every cell needs a pixel centre in it (slices of >= 64 px a side, as CT/MR); smaller images get empty cells
    gh, gw = -(-hw[0] // cell), -(-hw[1] // cell)
    ys = ((np.arange(lab.shape[0]) + 0.5) * hw[0] / lab.shape[0] // cell).astype(np.int64)  # each pixel's grid row
    xs = ((np.arange(lab.shape[1]) + 0.5) * hw[1] / lab.shape[1] // cell).astype(np.int64)
    ids = np.where(lab <= ncls, lab, 0).astype(np.int64)
    n = np.bincount(((ys[:, None] * gw + xs) * (ncls + 1) + ids).ravel(), minlength=gh * gw * (ncls + 1))
    n = n.reshape(gh, gw, ncls + 1)
    return torch.from_numpy((n[..., 1:] / n.sum(-1, keepdims=True).clip(min=1)).transpose(2, 0, 1).astype(np.float16))


def presence_target(counts, annotated, ncls, min_px, naive=False):
    """Presence targets of classes 1..ncls on a slice (model.presence): 1 = on it (>= min_px pixels), 0 = annotated and
    absent, -1 = unknown (no loss): a class this site does not annotate (the naive baseline instead calls it absent),
    or a speck under min_px. counts: pixels per class id (lab already masked to the annotated classes)."""
    c = np.zeros(ncls + 1, np.int64)
    c[:min(len(counts), ncls + 1)] = counts[:ncls + 1]
    t = np.where(c >= min_px, 1, np.where(c == 0, 0, -1))[1:]
    if annotated is not None and not naive:
        t[~np.isin(np.arange(1, ncls + 1), annotated)] = -1
    return torch.from_numpy(t.astype(np.int8))


def labelled_slices(lab):
    return np.flatnonzero(lab.reshape(len(lab), -1).max(1))


def boxes_3d(lab, allowed=None):
    """{class: (z0, z1, (x0, y0, x1, y1))}: each structure's 3D extent, inclusive indices."""
    return {c + 1: (s[0].start, s[0].stop - 1, (s[2].start, s[1].start, s[2].stop - 1, s[1].stop - 1))
            for c, s in enumerate(ndimage.find_objects(lab)) if s is not None and (allowed is None or c + 1 in allowed)}


class TrainStream(torch.utils.data.IterableDataset):
    """Endless training samples: load a random volume once, then yield `slices_per_volume` random labelled slices from it.
    allowed: the class ids annotated (None: all), either one set for every item or a list with one set per item (pooled
    data from sites with different label sets); slices are drawn among those that show an annotated structure."""

    def __init__(self, items, dcfg, pcfg, seed, allowed=None):
        self.items, self.dcfg, self.pcfg, self.seed = items, dcfg, pcfg, seed
        per_item = allowed if isinstance(allowed, (list, tuple)) else [allowed] * len(items)
        self.keep = [None if a is None else np.array(sorted(a)) for a in per_item]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        loose = (self.pcfg.get('mix') or {}).get('loose', 0) > 0
        while True:
            k = rng.integers(len(self.items))
            ct_path, lab_path = self.items[k]
            ct, img = read_lps(ct_path)
            lab, _ = read_lps(lab_path)
            keep = self.keep[k]
            if keep is not None:
                lab = np.where(np.isin(lab, keep), lab, 0).astype(lab.dtype)  # what this site's annotators labelled
            zs = labelled_slices(lab)
            b3 = boxes_3d(lab) if loose else None
            n_absent = self.pcfg.get('absent_per_slice', 0) if keep is not None else 0
            n_neg = self.pcfg.get('negatives_per_slice', 0)
            for z in rng.choice(zs, min(self.dcfg['slices_per_volume'], len(zs)), replace=False):
                box3d = {c: b for c, (z0, z1, b) in b3.items() if z0 <= z <= z1} if b3 is not None else None
                s = make_sample(ct[z], lab[z], spacing_zyx(img)[1:], self.dcfg, self.pcfg, rng, train=True, box3d=box3d)
                if s is not None and n_absent:
                    s = add_absent(s, rng.choice(self.absent_ids(keep), n_absent, replace=False))
                if s is not None and n_neg:  # teach each token "not on this slice": automatic mode depends on it
                    pool = absent_on_slice(lab[z], keep, self.pcfg['num_classes'])
                    s = add_absent(s, rng.choice(pool, min(n_neg, len(pool)), replace=False))
                if s is not None:
                    counts = s.pop('counts')
                    if 'num_classes' in self.pcfg:
                        s['presence'] = presence_target(counts, keep, self.pcfg['num_classes'],
                                                        self.pcfg['min_pixels_train'], naive=bool(n_absent))
                    yield s

    def absent_ids(self, keep):
        """Class ids this site does not annotate (prompt.num_classes must be set for the naive baseline)."""
        return np.setdiff1d(np.arange(1, self.pcfg['num_classes'] + 1), keep)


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
