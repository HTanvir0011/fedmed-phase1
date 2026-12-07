"""Read-only: how much stray fragments in Phase 1 nnU-Net's label maps inflate per-slice boxes. For 12 test scans,
per (slice, class) present in both maps: IoU of the tight box from the raw nnU-Net map, and from the map with each class's
components under 10 % of its largest dropped in that slice (automatic mode's stage-1 rule), with the reference box."""
import sys
import numpy as np
from pathlib import Path
from scipy import ndimage
sys.path.insert(0, '.')
from fedmed_lora import data  # noqa: E402

def box(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max(), ys.max()

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    ar = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return ix * iy / (ar(a) + ar(b) - ix * iy)

def clean(m):
    comp, n = ndimage.label(m)
    if n < 2:
        return m
    s = np.bincount(comp.ravel())[1:]
    return np.isin(comp, np.flatnonzero(s >= 0.1 * s.max()) + 1)

P = Path('results/phase1/nnUNet/run/preds')
raw, cl, ref_multi = [], [], 0
for f in sorted(P.glob('*.nii.gz'))[:12]:
    pr = data.read_lps(f)[0]
    lab = data.read_lps(Path('data/prepared/labels') / f.name)[0]
    for z in range(len(lab)):
        for c in set(np.unique(lab[z])) & set(np.unique(pr[z])) - {0}:
            r = box(lab[z] == c)
            raw.append(iou(box(pr[z] == c), r)); cl.append(iou(box(clean(pr[z] == c)), r))
            ref_multi += ndimage.label(lab[z] == c)[1] > 1
print(f'pairs {len(raw)}: box IoU raw {np.mean(raw):.3f} (median {np.median(raw):.3f}, <0.5: {np.mean(np.array(raw) < .5):.1%}); '
      f'cleaned {np.mean(cl):.3f} (median {np.median(cl):.3f}, <0.5: {np.mean(np.array(cl) < .5):.1%}); '
      f'reference itself multi-component in {ref_multi / len(raw):.1%} of pairs')
