"""Overlap and boundary metrics.

Empty-mask rules: a (structure, volume) or (structure, slice) pair is evaluable only when the reference is non-empty.
An empty prediction then scores Dice = IoU = recall = NSD = 0, while precision and HD95 are NaN and the pair is counted
as 'missed'. A prediction with an empty reference is counted as a false-positive volume and is not averaged.
"""
import numpy as np
from scipy import ndimage


def _div(a, b):
    return a / b if b else float('nan')


def overlap(pred, gt):
    tp = int(np.count_nonzero(pred & gt))
    fp, fn = int(np.count_nonzero(pred)) - tp, int(np.count_nonzero(gt)) - tp
    return dict(dice=_div(2 * tp, 2 * tp + fp + fn), iou=_div(tp, tp + fp + fn),
                precision=_div(tp, tp + fp), recall=_div(tp, tp + fn))


def boundary(pred, gt, spacing, tol):
    """(HD95, NSD) in the units of `spacing`. HD95 is the 95th percentile of the pooled symmetric surface distances
    (MedPy's hd95); NSD is the fraction of both surfaces' voxels within `tol` of the other surface (normalised surface
    Dice, voxel-surface variant as in MONAI). Computed on the bounding box of pred | gt plus a 1-voxel margin, which
    gives the same result as the full array."""
    if not gt.any():
        return float('nan'), float('nan')
    if not pred.any():
        return float('nan'), 0.0
    box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in ndimage.find_objects((pred | gt).astype(np.uint8))[0])
    p, g = pred[box], gt[box]
    ps, gs = p & ~ndimage.binary_erosion(p), g & ~ndimage.binary_erosion(g)
    dp = ndimage.distance_transform_edt(~gs, sampling=spacing)[ps]  # pred surface -> gt surface
    dg = ndimage.distance_transform_edt(~ps, sampling=spacing)[gs]  # gt surface -> pred surface
    return float(np.percentile(np.concatenate([dp, dg]), 95)), float(((dp <= tol).sum() + (dg <= tol).sum()) / (len(dp) + len(dg)))


def hd95(pred, gt, spacing):
    if not pred.any() or not gt.any():
        return float('nan')
    return boundary(pred, gt, spacing, 0.0)[0]


def bootstrap_ci(values, n=1000, seed=0):
    """95% percentile-bootstrap CI of the mean over finite values (e.g. per-patient mean Dice)."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) < 2:
        return float('nan'), float('nan')
    means = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
