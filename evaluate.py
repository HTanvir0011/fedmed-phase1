"""Held-out evaluation with explicit prompt provenance. Only the 'auto' mode is automatic segmentation.

    python evaluate.py --run runs/E3_dual --split test            # every test scan, all five prompt modes
    python evaluate.py --run runs/fedclasp --prompts auto oracle  # class-token models: automatic, plus the oracle bound
    python evaluate.py --pred-dir preds/totalseg --pred-name totalseg --out runs/totalseg/eval --set data.root=... data.prepared=...

Prompt modes derived from the reference masks:
  oracle   per-slice tight box per structure, each side grown by U(0, prompt.expand_px) px: the paper's setting, an upper bound
  shiftN   per-slice box whose 4 coordinates each move by U(-N, N) px: imperfect localisation (prompt robustness, E5)
  box3d    one 3D box per structure, as if drawn once by a clinician; every slice in its z-range gets that box
Automatic (models with class tokens only; not in the default list):
  auto     self-prompting: every class token alone, then token + the box of its own mask; every slice, largest 3D
           component per structure; the reference is used only for scoring
Diagnostics of the automatic mode (each replaces one of its two decisions with the reference, all else as auto):
  auto_P   which structures are on the slice from the reference (P), their boxes from the model's coarse masks
  auto_B   the structures the presence head finds; those really on the slice get the oracle box (B), the others
           (false positives) keep their own box
  auto_PB  both from the reference: the oracle prompts with auto's largest-component step
           (auto_PB - auto splits into a presence part and a box part; 1 - auto_PB is what the masks lose)
Sensitivity of automatic mode to its two thresholds (revision; one presence and coarse-mask pass serves them all):
  auto_t<T>, auto_r<F>, auto_t<T>_r<F>   auto with presence threshold T (default: prompt.presence_threshold) and the
           candidate's region taken where its coarse probability exceeds min(F, F x its peak) (default F = 0.5)
A 3D model as SAM's localiser (automatic when that model is):
  pred3d   the oracle mode's prompts, but every box from an automatic 3D model's label map (--box-dir <id>.nii.gz,
           e.g. a federated nnU-Net's predictions) instead of the reference: what SAM adds to a 3D model's localisation
  hybrid   ribs and vertebrae boxed from the --box-dir label map (pred3d's rule), every other structure self-prompted as
           in auto: what a dedicated rib and vertebra labeller adds to automatic mode
--pred-dir scores label maps <subject>.nii.gz from an automatic method instead (class ids as in classes.json), for
example TotalSegmentator or nnU-Net, with exactly the same metrics.
Metrics: Dice, IoU, precision, recall, HD95 and NSD at --nsd-tol mm (TotalSegmentator's 3 mm), per 3D volume and per
(slice, structure) pair. Writes metrics_volume.csv, metrics_pairs.csv and summary.json into --out (default
<run>/eval_<split>) and appends one row per mode to the results table (default: next to the run, or to --out).
"""
import argparse
import csv
import itertools
import json
import multiprocessing
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image
from scipy import ndimage

from fedmed_lora import data
from fedmed_lora import model as M
from fedmed_lora.metrics import bootstrap_ci, boundary, overlap
from fedmed_lora.utils import amp_dtype, apply_overrides, load_config
from train import assign_sites, resolve_label_sets

PROMPTS = ['oracle', 'shift10', 'shift20', 'shift40', 'box3d']


def slice_prompts(mode, lab_z, boxes3d, z, hw, pcfg, rng):
    """(class ids, (K, 4) boxes in the 1024 frame) for one slice and one prompt mode."""
    if mode == 'box3d':
        ids = [c for c, (z0, z1, _) in boxes3d.items() if z0 <= z <= z1]
        boxes = [data.to_sam_box(boxes3d[c][2], lab_z.shape, hw) for c in ids]
    else:
        tight = data.class_boxes(lab_z)
        ids = sorted(tight)
        kw = dict(expand=pcfg['expand_px']) if mode == 'oracle' else dict(shift=float(mode[5:]))
        boxes = [data.to_sam_box(tight[c], lab_z.shape, hw, rng, **kw) for c in ids]
    return ids, (torch.from_numpy(np.stack(boxes)) if ids else None)


def overlay(hu, lab, palette):
    g = np.clip((hu + 160) / 400, 0, 1)[..., None].repeat(3, -1) * 255  # soft-tissue window
    a = (lab > 0)[..., None] * 0.45
    return (g * (1 - a) + palette[lab] * a).astype(np.uint8)


AUTO = 'auto'  # self-prompting (FedCLASP deployment): no reference is used, every slice is segmented
DECOMP = ('auto_P', 'auto_B', 'auto_PB')  # diagnostics: the reference stands in for presence (P) and/or boxes (B)
SELF = (AUTO, *DECOMP)  # modes with automatic mode's per-slice decoding and largest-component step
HYBRID = 'hybrid'  # ribs and vertebrae from a labeller's boxes (--box-dir), the rest self-prompted
VARIANT = re.compile(r'auto(?:_t(\d*\.?\d+))?(?:_r(\d*\.?\d+))?')


def variant(m, threshold):
    """(presence threshold, region fraction) of a sensitivity mode 'auto_t<T>', 'auto_r<F>' or 'auto_t<T>_r<F>', or None."""
    v = VARIANT.fullmatch(m)
    if not v or m == AUTO:
        return None
    return float(v[1]) if v[1] else threshold, float(v[2]) if v[2] else 0.5


def self_prompted(m):
    """Modes that segment every slice without the reference and end with the largest-component step."""
    return m in SELF or m == HYBRID or variant(m, 0.0) is not None


def region_box(fg, margin):
    """Box (x0, y0, x1, y1) of a stage-1 region (bool, original pixels): its components under 10 % of the largest are
    dropped as strays, and the bounding box of the rest grows by `margin` of its size per side."""
    comp, n = ndimage.label(fg)
    if n > 1:
        sizes = np.bincount(comp.ravel())[1:]
        fg = np.isin(comp, np.flatnonzero(sizes >= 0.1 * sizes.max()) + 1)
    ys, xs = np.nonzero(fg)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gx, gy = max(1, round(margin * (x1 - x0 + 1))), max(1, round(margin * (y1 - y0 + 1)))
    return max(0, x0 - gx), max(0, y0 - gy), min(fg.shape[1] - 1, x1 + gx), min(fg.shape[0] - 1, y1 + gy)


def auto_slice(sam, emb, hw, shape, dev, min_px=10, margin=0.1, chunk=32, threshold=0.5, classes=None, floor=0.05,
               exclude=None):
    """Self-prompting on one slice. The candidates: with a presence head (model.presence) the classes whose presence
    probability exceeds `threshold` (`classes`: these instead), else every class; `exclude`: class ids never prompted.
    Stage 1 finds each candidate's region:
    its coarse mask with model.locate (probability above 0.5, or above half its peak when that is lower; none when the
    peak is under `floor`: boxes from near-empty maps landed on noise, stage-2 Dice 0.03 in pilots5), else its class
    token decoded alone. A region of at least min_px pixels gives a box (region_box); stage 2 decodes token + box.
    Returns (class ids, stage-2 logits at original resolution), or ([], None) when nothing is found."""
    cls = classes if classes is not None else torch.arange(1, sam.class_tokens.shape[0], device=dev)
    coarse = None
    if getattr(sam, 'presence', False):
        plog, coarse = M.presence(sam, emb, coarse=True)
        if classes is None:
            cls = cls[plog.float().sigmoid() > threshold]
    if exclude is not None and len(cls):
        cls = cls[~torch.isin(cls, exclude)]
    if not len(cls):
        return [], None
    if coarse is not None:
        prob = torch.cat([M.to_original(coarse[c - 1], hw, shape).sigmoid() for c in cls.split(chunk)])
        peak = prob.flatten(1).amax(1)
        fg = (prob > peak.mul(0.5).clamp(max=0.5)[:, None, None]) & (peak >= floor)[:, None, None]
    else:
        nan = torch.full((len(cls), 4), float('nan'), device=dev)
        fg = torch.cat([M.to_original(M.decode(sam, emb, b, c), hw, shape) > 0 for b, c in zip(nan.split(chunk), cls.split(chunk))])
    found = (fg.flatten(1).sum(1) >= min_px).nonzero().flatten()
    if not len(found):
        return [], None
    ids = cls[found]
    boxes = torch.from_numpy(np.stack([data.to_sam_box(region_box(fg[k].cpu().numpy(), margin), shape, hw)
                                       for k in found.tolist()])).to(dev)
    return ids.tolist(), torch.cat([M.to_original(M.decode(sam, emb, b, c), hw, shape)
                                    for b, c in zip(boxes.split(16), ids.split(16))])


def auto_variants(sam, emb, hw, shape, dev, variants, floor=0.05, min_px=10, margin=0.1, chunk=32):
    """auto_slice under several (presence threshold, region fraction) settings from one presence and coarse-mask pass:
    variants = {mode: (threshold, fraction)}; a candidate's region is its coarse probability above
    min(fraction, fraction x peak) (auto_slice: 0.5). Each (class, box) is decoded once and shared by every setting that
    keeps it. Returns {mode: (class ids, stage-2 logits)}, ([], None) where a setting finds nothing."""
    out = {m: ([], None) for m in variants}
    plog, coarse = M.presence(sam, emb, coarse=True)
    p = plog.float().sigmoid()
    cls = torch.arange(1, sam.class_tokens.shape[0], device=dev)
    cls = cls[p > min(t for t, _ in variants.values())]
    if not len(cls):
        return out
    prob = torch.cat([M.to_original(coarse[c - 1], hw, shape).sigmoid() for c in cls.split(chunk)])
    peak = prob.flatten(1).amax(1)
    for frac in sorted({f for _, f in variants.values()}):
        fg = (prob > peak.mul(frac).clamp(max=frac)[:, None, None]) & (peak >= floor)[:, None, None]
        found = (fg.flatten(1).sum(1) >= min_px).nonzero().flatten()
        if not len(found):
            continue
        ids = cls[found]
        boxes = torch.from_numpy(np.stack([data.to_sam_box(region_box(fg[k].cpu().numpy(), margin), shape, hw)
                                           for k in found.tolist()])).to(dev)
        logits = torch.cat([M.to_original(M.decode(sam, emb, b, c), hw, shape)
                            for b, c in zip(boxes.split(16), ids.split(16))])
        for m, (t, f) in variants.items():
            keep = p[ids - 1] > t
            if f == frac and keep.any():
                out[m] = (ids[keep].tolist(), logits[keep])
    return out


def z_runs(prob, threshold, k):
    """prompt.presence_smooth_mm: per class (columns of prob, slices x classes), the slices of its longest run of
    presence probability above `threshold` after a moving mean over 2k + 1 slices. A structure is one stretch along z,
    so isolated detections go and short gaps close."""
    above = ndimage.uniform_filter1d(prob, 2 * k + 1, axis=0, mode='nearest') > threshold
    keep = np.zeros_like(above)
    for c in range(above.shape[1]):
        runs, n = ndimage.label(above[:, c])
        if n:
            keep[:, c] = runs == np.argmax(np.bincount(runs)[1:]) + 1
    return keep


def boxes_3d_auto(prob, grid, threshold, hw, shape, cell=16, floor=0.05):
    """prompt.auto_3d (model.locate): each class as one structure in 3D. On the slices where its presence probability
    (prob: slices x classes) exceeds `threshold` and its coarse peak reaches `floor` (as in auto_slice), its grid cells
    whose coarse probability (grid: slices x classes x 64 x 64) is above 0.5, or above half that slice's peak when
    lower, form a map over (slice, row, column); its largest 26-connected component is the structure, and on every slice
    it reaches, the box of its cells there (original pixels) prompts stage 2. Strays and wrong neighbours seen on single
    slices drop out. Returns {z: [(class id, box)]}."""
    gh, gw = -(-hw[0] // cell), -(-hw[1] // cell)
    fy, fx = hw[0] / shape[0], hw[1] / shape[1]
    out = {}
    for c in np.flatnonzero((prob > threshold).any(0)):
        g = grid[:, c, :gh, :gw].astype(np.float32)
        peak = g.max((1, 2))
        v = (g > np.minimum(0.5, 0.5 * peak)[:, None, None]) & ((prob[:, c] > threshold) & (peak >= floor))[:, None, None]
        comp, n = ndimage.label(v, structure=np.ones((3, 3, 3), bool))
        if not n:
            continue
        keep = comp == np.argmax(np.bincount(comp.ravel())[1:]) + 1
        for z in np.flatnonzero(keep.any((1, 2))):
            ys, xs = np.nonzero(keep[z])
            out.setdefault(int(z), []).append((int(c) + 1, (
                int(xs.min() * cell / fx), int(ys.min() * cell / fy),
                min(shape[1] - 1, int(np.ceil((xs.max() + 1) * cell / fx)) - 1),
                min(shape[0] - 1, int(np.ceil((ys.max() + 1) * cell / fy)) - 1))))
    return out


def largest_components(pred):
    """Keep each class's largest 3D connected component (removes stray self-prompted detections far from the organ)."""
    out = np.zeros_like(pred)
    for c, box in enumerate(ndimage.find_objects(pred), start=1):  # on each class's bounding box: same result, much faster
        if box is None:
            continue
        comp, n = ndimage.label(pred[box] == c)
        if n:
            out[box][comp == np.argmax(np.bincount(comp.ravel())[1:]) + 1] = c
    return out


@torch.no_grad()
def sam_predict(sam, ct, lab, sp, modes, j, d, p, dev, amp, boxmap=None, level_ids=None):
    """Label map per prompt mode: one encoder pass per slice serves every mode; overlapping boxes go to the highest logit.
    Mode 'auto' needs a model with class tokens and uses no reference: it runs on every slice (see auto_slice).
    boxmap: the source of boxes of modes 'pred3d' and 'hybrid', a 3D model's label map on lab's grid.
    level_ids: mode 'hybrid''s rib and vertebra class ids (tensor), boxed from boxmap instead of self-prompted."""
    if any(self_prompted(m) for m in modes) and getattr(sam, 'class_tokens', None) is None:
        raise SystemExit("prompt mode 'auto' needs a model trained with class tokens (model.class_tokens)")
    boxes3d = {c + 1: (s[0].start, s[0].stop - 1, (s[2].start, s[1].start, s[2].stop - 1, s[1].stop - 1))
               for c, s in enumerate(ndimage.find_objects(lab)) if s is not None}
    preds = {m: np.zeros_like(lab) for m in modes}
    thr, floor = p.get('presence_threshold', 0.5), p.get('coarse_floor', 0.05)
    sweep = {m: variant(m, thr) for m in modes if variant(m, thr) is not None}
    levels = None
    if HYBRID in modes:
        levels = level_ids.to(dev)
        boxlev = np.where(np.isin(boxmap, level_ids.numpy()), boxmap, 0).astype(boxmap.dtype)

    def put(m, z, ids, logits):
        best, arg = logits.max(0)
        preds[m][z] = np.where((best > 0).cpu().numpy(), np.asarray(ids)[arg.cpu().numpy()], 0)

    auto3d = AUTO in modes and bool(p.get('auto_3d'))
    if auto3d and not hasattr(getattr(sam, 'presence_head', None), 'pix'):
        raise SystemExit('prompt.auto_3d needs the coarse-mask head (a model trained with model.locate)')
    smooth = AUTO in modes and getattr(sam, 'presence', False) and (p.get('presence_smooth_mm', 0) > 0 or auto3d)
    if smooth and any(m in DECOMP for m in modes):
        raise SystemExit('the auto_P / auto_B / auto_PB diagnostics decompose per-slice automatic mode only')
    probs, embs = (np.zeros((len(lab), sam.class_tokens.shape[0] - 1), np.float32), {}) if smooth else (None, None)
    grids = np.zeros((len(lab), sam.class_tokens.shape[0] - 1, 64, 64), np.float16) if auto3d else None
    for z in range(len(lab)):
        hw = data.resized_hw(*lab[z].shape, sp[1:])
        # one generator per (subject, slice, mode): a mode's boxes do not depend on which other modes are run
        prompts = {m: slice_prompts('oracle' if m == 'pred3d' else m, boxmap[z] if m == 'pred3d' else lab[z], boxes3d, z,
                                    hw, p, np.random.default_rng([j, z, zlib.crc32(m.encode())]))
                   for m in modes if not self_prompted(m)}
        # the diagnostics' reference prompts: exactly the oracle mode's boxes (same generator)
        ref = (slice_prompts('oracle', lab[z], boxes3d, z, hw, p, np.random.default_rng([j, z, zlib.crc32(b'oracle')]))
               if any(m in DECOMP for m in modes) else ([], None))
        if (not any(m in (AUTO, 'auto_B', HYBRID) or m in sweep for m in modes)
                and not any(ids_ for ids_, _ in prompts.values()) and not ref[0]):
            continue
        image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with amp():
            emb = M.embed(sam, image[None])
            if smooth:  # presence (and coarse masks) of every slice first; what to decode follows from all of them (below)
                plog, coarse = M.presence(sam, emb, coarse=True)
                probs[z] = plog.float().sigmoid().cpu().numpy()
                if auto3d:
                    grids[z] = coarse.float().sigmoid().cpu().numpy()
                embs[z] = emb.cpu()
            elif AUTO in modes:
                cls, logits = auto_slice(sam, emb, hw, lab[z].shape, dev, threshold=thr, floor=floor)
                if cls:
                    best, arg = logits.max(0)
                    preds[AUTO][z] = np.where((best > 0).cpu().numpy(), np.asarray(cls)[arg.cpu().numpy()], 0)
            if any(m in DECOMP for m in modes):
                diagnose(sam, emb, hw, lab[z].shape, dev, ref, modes, preds, z, thr, floor)
            if sweep:
                for m, (cls, logits) in auto_variants(sam, emb, hw, lab[z].shape, dev, sweep, floor=floor).items():
                    if cls:
                        put(m, z, cls, logits)
            if HYBRID in modes:  # the labeller's rib and vertebra boxes (pred3d's rule) + auto for every other structure
                ids_a, log_a = auto_slice(sam, emb, hw, lab[z].shape, dev, threshold=thr, floor=floor, exclude=levels)
                ids_h, box_h = slice_prompts('oracle', boxlev[z], boxes3d, z, hw, p,
                                             np.random.default_rng([j, z, zlib.crc32(HYBRID.encode())]))
                parts = [log_a] if ids_a else []
                if ids_h:
                    idt = torch.as_tensor(ids_h, device=dev)
                    parts.append(torch.cat([M.to_original(M.decode(sam, emb, b, c), hw, lab[z].shape)
                                            for b, c in zip(box_h.to(dev).split(16), idt.split(16))]))
                if parts:
                    put(HYBRID, z, list(ids_a) + list(ids_h), torch.cat(parts))
            for m, (cls, boxes) in prompts.items():
                if not cls:
                    continue
                ids = torch.as_tensor(cls, device=dev)
                logits = torch.cat([M.to_original(M.decode(sam, emb, b, c), hw, lab[z].shape)
                                    for b, c in zip(boxes.to(dev).split(16), ids.split(16))])
                best, arg = logits.max(0)
                preds[m][z] = np.where((best > 0).cpu().numpy(), np.asarray(cls)[arg.cpu().numpy()], 0)
    if auto3d:
        hw = data.resized_hw(*lab[0].shape, sp[1:])  # every slice of a volume has the same grid
        for z, found in boxes_3d_auto(probs, grids, thr, hw, lab[0].shape, floor=floor).items():
            ids = torch.tensor([c for c, _ in found], device=dev)
            b = torch.from_numpy(np.stack([data.to_sam_box(x, lab[z].shape, hw) for _, x in found])).to(dev)
            with amp():
                emb = embs[z].to(dev)
                logits = torch.cat([M.to_original(M.decode(sam, emb, bb, cc), hw, lab[z].shape)
                                    for bb, cc in zip(b.split(16), ids.split(16))])
            best, arg = logits.max(0)
            preds[AUTO][z] = np.where((best > 0).cpu().numpy(), ids.cpu().numpy()[arg.cpu().numpy()], 0)
    elif smooth:
        keep = z_runs(probs, thr, max(0, round(p['presence_smooth_mm'] / 2 / sp[0])))
        for z in np.flatnonzero(keep.any(1)):
            hw = data.resized_hw(*lab[z].shape, sp[1:])
            with amp():
                cls, logits = auto_slice(sam, embs[z].to(dev), hw, lab[z].shape, dev, floor=floor,
                                         classes=torch.from_numpy(np.flatnonzero(keep[z]) + 1).to(dev))
            if cls:
                best, arg = logits.max(0)
                preds[AUTO][z] = np.where((best > 0).cpu().numpy(), np.asarray(cls)[arg.cpu().numpy()], 0)
    for m in modes:
        if self_prompted(m):
            preds[m] = largest_components(preds[m])
    return preds


def diagnose(sam, emb, hw, shape, dev, ref, modes, preds, z, thr, floor):
    """One slice of the auto_P / auto_B / auto_PB diagnostics (module docstring). ref: the oracle prompts (class ids,
    boxes) of the slice. Overlaps go to the highest logit, as in every mode."""
    ref_ids, ref_boxes = ref
    box_of = {c: ref_boxes[k] for k, c in enumerate(ref_ids)}

    def put(m, ids, logits):
        if ids:
            best, arg = logits.max(0)
            preds[m][z] = np.where((best > 0).cpu().numpy(), np.asarray(ids)[arg.cpu().numpy()], 0)

    def decode(ids):  # token + oracle box for structures on the slice
        b, c = torch.stack([box_of[i] for i in ids]).to(dev), torch.as_tensor(ids, device=dev)
        return torch.cat([M.to_original(M.decode(sam, emb, bb, cc), hw, shape) for bb, cc in zip(b.split(16), c.split(16))])

    if 'auto_P' in modes and ref_ids:
        put('auto_P', *auto_slice(sam, emb, hw, shape, dev, floor=floor, classes=torch.as_tensor(ref_ids, device=dev)))
    if 'auto_PB' in modes and ref_ids:
        put('auto_PB', list(ref_ids), decode(list(ref_ids)))
    if 'auto_B' in modes:
        found = (M.presence(sam, emb).float().sigmoid() > thr).nonzero().flatten() + 1  # the presence head's classes
        hit = [int(c) for c in found if int(c) in box_of]
        miss = torch.as_tensor([int(c) for c in found if int(c) not in box_of], device=dev, dtype=torch.long)
        fp_ids, fp_logits = auto_slice(sam, emb, hw, shape, dev, floor=floor, classes=miss) if len(miss) else ([], None)
        parts = ([decode(hit)] if hit else []) + ([fp_logits] if fp_ids else [])
        if parts:
            put('auto_B', hit + list(fp_ids), torch.cat(parts))


def crop(shape, *boxes):
    """Union of find_objects boxes (None = absent) plus a 1-voxel margin, clipped to the array: the metrics of a
    structure on this crop equal those on the whole array (boundary() itself works on the same box)."""
    boxes = [b for b in boxes if b is not None]
    return tuple(slice(max(min(b[i].start for b in boxes) - 1, 0), min(max(b[i].stop for b in boxes) + 1, n))
                 for i, n in enumerate(shape))


def score_volume(sid, site, lab, preds, sp, names, tol, dice_only=False):
    """3D rows per (mode, structure) and per-mode slice-pair sums [n, dice, hd95, hd95 n, nsd, missed] for one scan.
    Each structure is scored on its crop: the same numbers as on whole slices and volumes, twice as fast.
    dice_only: overlap metrics per volume only (no slice pairs, HD95 or NSD), for sweeps over many modes."""
    rows, pairs = [], {m: {} for m in preds}
    box = lambda boxes, c: boxes[c - 1] if c <= len(boxes) else None
    gt_slices, gt_vol = [ndimage.find_objects(s) for s in lab], ndimage.find_objects(lab)  # every structure's box
    for m, pred in preds.items():
        for z, bg in enumerate([] if dice_only else gt_slices):
            bp = ndimage.find_objects(pred[z])
            for c in [i + 1 for i, b in enumerate(bg) if b is not None]:  # paper-style (slice, structure) pairs
                cut = crop(lab[z].shape, bg[c - 1], box(bp, c))
                pr, gt = pred[z][cut] == c, lab[z][cut] == c
                h, n = boundary(pr, gt, sp[1:], tol)
                acc = pairs[m].setdefault(int(c), [0, 0.0, 0.0, 0, 0.0, 0])
                acc[0] += 1
                acc[1] += overlap(pr, gt)['dice']
                acc[2] += 0 if np.isnan(h) else h
                acc[3] += 0 if np.isnan(h) else 1
                acc[4] += n
                acc[5] += 0 if pr.any() else 1
        bp = ndimage.find_objects(pred)
        for c in sorted({i + 1 for boxes in (gt_vol, bp) for i, b in enumerate(boxes) if b is not None}):
            cut = crop(lab.shape, box(gt_vol, c), box(bp, c))
            pr, gt = pred[cut] == c, lab[cut] == c
            h, n = (float('nan'), float('nan')) if dice_only else boundary(pr, gt, sp, tol)
            rows.append(dict(mode=m, subject=sid, site=site, class_id=int(c), structure=names[int(c)],
                             gt_voxels=int(gt.sum()), pred_voxels=int(pr.sum()), **overlap(pr, gt), hd95_mm=h, nsd=n))
    return rows, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', help='training output folder (config.json + best.pt); not needed with --pred-dir')
    ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    ap.add_argument('--prompts', nargs='+', default=PROMPTS)
    ap.add_argument('--pred-dir', help='label maps <subject>.nii.gz from an automatic method, scored instead of SAM')
    ap.add_argument('--pred-name', default='auto', help='mode name for the --pred-dir results')
    ap.add_argument('--box-dir', help="prompt mode pred3d: a 3D model's label maps <subject>.nii.gz, the source of its boxes")
    ap.add_argument('--nsd-tol', type=float, default=3.0, help='NSD tolerance in mm (TotalSegmentator uses 3 mm)')
    ap.add_argument('--max-volumes', type=int, default=0, help='0 = whole split; otherwise a fixed site-balanced subset')
    ap.add_argument('--skip-volumes', type=int, default=0, help='leave out the first N scans of that site-balanced order '
                    '(the scans --max-volumes N scored), e.g. to score the rest of a split later')
    ap.add_argument('--save-nifti', type=int, default=2, help='save predicted label maps for the first N subjects')
    ap.add_argument('--overlays', type=int, default=3, help='save PNG overlays for the first N subjects')
    ap.add_argument('--workers', type=int, default=2, help='processes computing metrics while the GPU predicts')
    ap.add_argument('--dice-only', action='store_true', help='per-volume overlap metrics only (no slice pairs, HD95, '
                    'NSD): for the auto_t / auto_r sensitivity sweeps')
    ap.add_argument('--deadline', type=float, default=0, help='unix time: give up (exit code 3, nothing written) if a scan '
                    'would start after it, so a time-limited session can rerun the evaluation later')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override run config (e.g. data paths)')
    ap.add_argument('--out', default=None, help='output folder (default <run>/eval_<split>; needed if <run> is read-only)')
    ap.add_argument('--results', default=None, help='results table to append to (default: next to the run, or to --out)')
    a = ap.parse_args()
    if not a.run and not (a.pred_dir and a.out):
        ap.error('give --run, or --pred-dir with --out')
    if {'pred3d', HYBRID} & set(a.prompts) and not a.pred_dir and not a.box_dir:
        ap.error('prompt modes pred3d and hybrid need --box-dir')
    run = Path(a.run) if a.run else None
    base = (json.loads((run / 'config.json').read_text(encoding='utf-8')) if run
            else load_config([Path(__file__).parent / 'configs' / 'default.yaml']))
    cfg = apply_overrides(base, a.set)
    d, p = cfg['data'], cfg['prompt']
    out = Path(a.out) if a.out else run / f'eval_{a.split}'
    (out / 'nifti').mkdir(parents=True, exist_ok=True)
    (out / 'overlays').mkdir(exist_ok=True)
    modes = [a.pred_name] if a.pred_dir else a.prompts
    classes = json.loads((Path(d['prepared']) / 'classes.json').read_text(encoding='utf-8'))
    names = {v: k for k, v in classes.items()}
    level_ids = torch.tensor(sorted(v for k, v in classes.items() if k.startswith(('rib_', 'vertebrae_'))))
    palette = np.random.default_rng(0).integers(40, 256, (len(classes), 3)).astype(np.float32)
    palette[0] = 0

    sites = json.loads((run / 'sites.json').read_text(encoding='utf-8')) if run and (run / 'sites.json').exists() else None
    with open(Path(d['prepared']) / 'subjects.csv', encoding='utf-8') as fh:
        subjects = {r['id']: r for r in csv.DictReader(fh)}
    f = cfg['federated']  # centralised runs get the same sites, so every model is scored on the same volumes
    site_of = sites['site_of'] if sites else assign_sites(subjects, f['client_key'], f['num_clients'], f['min_test'],
                                                          cfg['train']['seed'])[0]
    per_site = sites is not None and (not sites['aggregate'] or sites.get('personal'))  # one model per site
    scored = None  # federated.score_site_labels (S-B): a scan's reference holds only its own dataset's structures, so the
    # others, predicted there, have no reference to be scored on. federated.score_label_sets: each dataset's real labels
    # when the run trained on fewer (S-B P2), so structures hidden from a site in training are scored where they exist
    spec = f.get('score_label_sets') or f.get('label_sets')
    if f.get('score_site_labels') and spec:
        scored = {s: np.array(sorted(v)) for s, v in resolve_label_sets(
            spec, sorted(set(site_of.values())), [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]).items()}
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sam, amp = None, None
    if not a.pred_dir:
        sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
        if not per_site:
            M.load_trainable(sam, torch.load(run / a.ckpt, map_location='cpu'))
        sam.to(dev).eval()
        dtype = amp_dtype(cfg['train']['amp'])
        amp = lambda: torch.autocast(dev.type, dtype=dtype, enabled=dtype is not None)

    ids, items = data.split_items(d['root'], d['prepared'], a.split)
    order = np.random.default_rng(0).permutation(len(ids))  # same subset for every model
    if a.max_volumes or a.skip_volumes:  # round-robin over sites so every site is equally represented
        by_site = {}
        for j in order:
            by_site.setdefault(site_of.get(ids[j], '?'), []).append(j)
        order = [j for row in itertools.zip_longest(*by_site.values()) for j in row if j is not None]
        order = order[a.skip_volumes:][:a.max_volumes or None]
    vol_rows, pairs = [], {m: {} for m in modes}
    t0, pending = time.time(), []
    pool = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context('spawn')) if a.workers else None

    def collect(job):
        rows, prs = job.result() if pool else job
        vol_rows.extend(rows)
        for m, per in prs.items():
            for c, acc in per.items():
                tot = pairs[m].setdefault(c, [0, 0.0, 0.0, 0, 0.0, 0])
                for i, v in enumerate(acc):
                    tot[i] += v

    for k, j in enumerate(order):
        if a.deadline and time.time() > a.deadline:
            if pool:
                pool.shutdown(cancel_futures=True)
            print(f'deadline reached after {k} of {len(order)} scans; nothing written', flush=True)
            raise SystemExit(3)
        sid, (ct_path, lab_path) = ids[j], items[j]
        site = site_of.get(sid, '')
        ct, img = data.read_lps(ct_path)
        lab, _ = data.read_lps(lab_path)
        sp = data.spacing_zyx(img)
        if a.pred_dir:
            pr, _ = data.read_lps(Path(a.pred_dir) / f'{sid}.nii.gz')
            assert pr.shape == lab.shape, f'{sid}: prediction {pr.shape} vs reference {lab.shape}'
            preds = {a.pred_name: pr.astype(lab.dtype)}
        else:
            if per_site:
                if site not in sites['files'] or not (run / 'sites' / sites['files'][site]).exists():
                    print(f'skipping {sid}: no model for site {site!r}', flush=True)
                    continue
                M.load_trainable(sam, torch.load(run / 'sites' / sites['files'][site], map_location='cpu'))
            boxmap = data.read_lps(Path(a.box_dir) / f'{sid}.nii.gz')[0] if {'pred3d', HYBRID} & set(modes) else None
            assert boxmap is None or boxmap.shape == lab.shape, f'{sid}: box map {boxmap.shape} vs reference {lab.shape}'
            preds = sam_predict(sam, ct, lab, sp, modes, j, d, p, dev, amp, boxmap, level_ids)
        if scored is not None and site in scored:
            preds = {m: np.where(np.isin(v, scored[site]), v, 0).astype(v.dtype) for m, v in preds.items()}
        args = (sid, site, lab, preds, sp, names, a.nsd_tol, a.dice_only)
        pending.append(pool.submit(score_volume, *args) if pool else score_volume(*args))
        while len(pending) > a.workers:  # bounded queue: at most `workers` scans waiting for metrics
            collect(pending.pop(0))
        for m in modes:
            if k < a.save_nifti:
                o = sitk.GetImageFromArray(preds[m])
                o.CopyInformation(img)
                sitk.WriteImage(o, str(out / 'nifti' / f'{sid}_{m}.nii.gz'), True)
            if k < a.overlays:
                zs = data.labelled_slices(lab)
                rows = [np.concatenate([overlay(ct[z], lab[z], palette), overlay(ct[z], preds[m][z], palette)], 1)
                        for z in zs[[len(zs) // 4, len(zs) // 2, 3 * len(zs) // 4]]]
                Image.fromarray(np.concatenate(rows, 0)).save(out / 'overlays' / f'{sid}_{m}_gt-left_pred-right.png')
        print(f'{k + 1}/{len(order)} {sid}: {len(lab)} slices, {time.time() - t0:.0f}s', flush=True)
    for job in pending:
        collect(job)
    if pool:
        pool.shutdown()
    if not vol_rows:
        raise SystemExit('no scan was evaluated')

    order_of = {ids[j]: k for k, j in enumerate(order)}
    vol_rows.sort(key=lambda r: (order_of[r['subject']], r['mode'], r['class_id']))
    with open(out / 'metrics_volume.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(vol_rows[0]))
        w.writeheader()
        w.writerows(vol_rows)
    with open(out / 'metrics_pairs.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['mode', 'class_id', 'structure', 'pairs', 'dice_mean', 'hd95_mm_mean', 'nsd_mean', 'missed'])
        for m, per in pairs.items():
            for c, (n, ds, hs, hn, ns, miss) in sorted(per.items()):
                w.writerow([m, c, names[c], n, ds / n, hs / hn if hn else float('nan'), ns / n, miss])

    meta = json.loads((run / 'summary.json').read_text(encoding='utf-8')) if run and (run / 'summary.json').exists() else {}
    summary, table = {}, []
    for m in modes:
        rows = [r for r in vol_rows if r['mode'] == m and r['gt_voxels'] > 0]
        per_class, per_subject = {}, {}
        for r in rows:
            per_class.setdefault(r['structure'], []).append(r)
            per_subject.setdefault(r['subject'], []).append(r)
        subj = [np.mean([r['dice'] for r in v]) for v in per_subject.values()]
        subj_nsd = [np.mean([r['nsd'] for r in v]) for v in per_subject.values()]
        acc = pairs[m].values()
        n = sum(v[0] for v in acc) or float('nan')  # no slice pairs with --dice-only
        macro = lambda key: float(np.nanmean([np.nanmean([r[key] for r in v]) for v in per_class.values()]))
        s = dict(volumes=len(per_subject), dice_volume_macro=macro('dice'), nsd_volume_macro=macro('nsd'),
                 hd95_volume_macro_mm=macro('hd95_mm'),
                 dice_subject_mean=float(np.mean(subj)), dice_subject_std=float(np.std(subj)),
                 dice_subject_ci95=bootstrap_ci(subj), nsd_subject_mean=float(np.mean(subj_nsd)),
                 missed_volumes=sum(r['pred_voxels'] == 0 for r in rows),
                 false_positive_volumes=sum(1 for r in vol_rows if r['mode'] == m and r['gt_voxels'] == 0),
                 dice_pairs=sum(v[1] for v in acc) / n, nsd_pairs=sum(v[4] for v in acc) / n,
                 hd95_pairs_mm=sum(v[2] for v in acc) / max(1, sum(v[3] for v in acc)),
                 per_structure_dice={c: round(float(np.mean([r['dice'] for r in v])), 4) for c, v in sorted(per_class.items())},
                 per_structure_nsd={c: round(float(np.mean([r['nsd'] for r in v])), 4) for c, v in sorted(per_class.items())},
                 subjects=sorted(per_subject))
        summary[m] = s
        table.append(dict(run=run.name if run else a.pred_name, lora=cfg['model']['lora'] if run else '',
                          rank=cfg['model']['rank'] if run else '', mode=m, split=a.split, volumes=s['volumes'],
                          trainable_params=meta.get('trainable_params'), train_hours=meta.get('hours'),
                          peak_gpu_gb=meta.get('peak_gpu_gb'), dice_volume_macro=round(s['dice_volume_macro'], 4),
                          dice_subject_mean=round(s['dice_subject_mean'], 4), dice_pairs=round(s['dice_pairs'], 4),
                          nsd_volume_macro=round(s['nsd_volume_macro'], 4), nsd_pairs=round(s['nsd_pairs'], 4),
                          hd95_volume_macro_mm=round(s['hd95_volume_macro_mm'], 2), hd95_pairs_mm=round(s['hd95_pairs_mm'], 2)))
        print(m, {k: v for k, v in s.items() if not k.startswith('per_structure') and k != 'subjects'}, flush=True)
    (out / 'summary.json').write_text(json.dumps(dict(prompt_provenance=__doc__, ckpt=a.ckpt if run else None,
                                                      pred_dir=a.pred_dir, split=a.split, nsd_tol_mm=a.nsd_tol,
                                                      modes=summary), indent=1), encoding='utf-8')
    res = Path(a.results) if a.results else (out.parent if a.out else run.parent) / 'results.csv'
    new = not res.exists()
    with open(res, 'a', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        if new:
            w.writeheader()
        w.writerows(table)


if __name__ == '__main__':
    main()
