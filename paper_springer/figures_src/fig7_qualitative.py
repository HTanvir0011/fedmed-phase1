"""Fig. 7: qualitative results and what the self-prompting head 'sees' (explainability), from xai_<scan>.npz written by
xai_infer.py (FedCLASP seed 0, S-A test scan; FedAvg-3D seed 0). Rows: kidney level, thorax, and the slice with the most
rib/vertebra level confusion. Columns: reference, FedCLASP automatic, FedCLASP with oracle boxes, FedAvg-3D, and the
coarse maps of the head. Usage: <nnv python> fig7_qualitative.py [scan id]"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as fs  # noqa: E402
from figstyle import NPG, plt  # noqa: E402

A = Path(__file__).parent / 'assets'
SID = sys.argv[1] if len(sys.argv) > 1 else 's0038'
z = np.load(A / f'xai_{SID}.npz')
names = {int(k): v for k, v in json.loads(str(z['names'])).items()}
ids = {v: k for k, v in names.items()}
PAL = [NPG[k] for k in ['red', 'cyan', 'teal', 'navy', 'salmon', 'greyblue', 'lteal', 'dred', 'brown', 'beige']]
fs.setup()


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def body_box(ct, pad=3):
    lab, n = ndimage.label(ndimage.binary_opening(ct > -300, iterations=2))
    big = lab == 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))))
    ys, xs = np.where(big)
    return big, (ys.min() - pad, ys.max() + pad, xs.min() - pad, xs.max() + pad)


def show(ax, ct, lab=None, heat=None, color='#E64B35', alpha=0.55, box=None, body=None, contour=None):
    g = np.clip((ct + 160) / 400, 0, 1) * (body if body is not None else 1)
    im = np.repeat(g[..., None], 3, 2)
    if lab is not None:
        for c in set(np.unique(lab)) - {0}:
            m = lab == c
            im[m] = (1 - alpha) * im[m] + alpha * rgb(PAL[c % len(PAL)])
    if heat is not None:
        a = np.clip(heat, 0, 1)[..., None] * 0.85
        im = (1 - a) * im * 0.9 + a * rgb(color)
    y0, y1, x0, x1 = box
    ax.imshow(im[y0:y1, x0:x1], interpolation='lanczos')
    if contour is not None:
        ax.contour(contour[y0:y1, x0:x1], levels=[0.5], colors='white', linewidths=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def slice_dice(pred, gt):
    v = []
    for c in set(np.unique(gt)) - {0}:
        a, b = pred == c, gt == c
        v.append(2 * (a & b).sum() / (a.sum() + b.sum()))
    return float(np.mean(v)) if v else np.nan


# the level-confusion example on the 'level' slice: a vertebra or rib labelled as the next level
gt_l, au_l = z['level_gt'], z['level_auto']
best = None
for c in set(np.unique(au_l)) - {0}:
    if not names[c].startswith(('vertebrae_', 'rib_')):
        continue
    under = gt_l[(au_l == c) & (gt_l > 0)]
    for o in set(np.unique(under)) - {c}:
        if names[o].split('_')[0] == names[c].split('_')[0] and (best is None or (under == o).sum() > best[2]):
            best = (c, o, int((under == o).sum()))
pred_c, true_c, npx = best
prob_l = z['level_prob']
info = dict(slice_z={k: int(z[f'{k}_z']) for k in ['abdomen', 'thorax', 'level']}, predicted=names[pred_c],
            truth=names[true_c], pixels=npx, presence_pred=float(prob_l[pred_c - 1]), presence_true=float(prob_l[true_c - 1]),
            peak_pred=float(z['level_maps'][pred_c - 1].max()), peak_true=float(z['level_maps'][true_c - 1].max()))

rows = ['abdomen', 'thorax', 'level']
cols = ['Reference', 'FedCLASP|automatic', 'FedCLASP|oracle boxes', 'FedAvg-3D|automatic', 'FedCLASP|coarse maps']
fig, axs = plt.subplots(3, 5, figsize=(fs.FULL, 80 * fs.MM), gridspec_kw=dict(wspace=0.03, hspace=0.04))
for r, key in enumerate(rows):
    ct = z[f'{key}_ct'].astype(float)
    gt = z[f'{key}_gt']
    body, box = body_box(ct)
    panels = [gt, z[f'{key}_auto'], z[f'{key}_oracle'], z[f'{key}_fed3d']]
    for c, lab in enumerate(panels):
        show(axs[r, c], ct, lab, box=box, body=body)
        if c:
            axs[r, c].text(0.02, 0.03, f'{slice_dice(lab, gt):.2f}', transform=axs[r, c].transAxes, color='white',
                           fontsize=7, fontweight='bold', va='bottom')
    maps = z[f'{key}_maps'].astype(float)
    if key == 'level':
        show(axs[r, 4], ct, heat=maps[pred_c - 1], color=NPG['red'], box=box, body=body, contour=gt == true_c)
        axs[r, 4].text(0.02, 0.97, f"map of {names[pred_c].replace('vertebrae_', '').replace('rib_', 'rib ')}"
                       f"\npresence {prob_l[pred_c - 1]:.2f}", transform=axs[r, 4].transAxes, color='white', fontsize=6.3,
                       va='top')
        axs[r, 4].text(0.02, 0.03, f"white: {names[true_c].replace('vertebrae_', '').replace('rib_', 'rib ')}",
                       transform=axs[r, 4].transAxes, color='white', fontsize=6.3, va='bottom')
    else:
        present = sorted(set(np.unique(gt)) - {0}, key=lambda k: -(gt == k).sum())[:3]
        heat = np.zeros_like(ct)
        im_cols = [NPG['red'], NPG['teal'], NPG['cyan']]
        g = np.clip((ct + 160) / 400, 0, 1) * body
        im = np.repeat(g[..., None], 3, 2) * 0.9
        for k, cc in zip(present, im_cols):
            a = np.clip(maps[k - 1], 0, 1)[..., None] * 0.8
            im = (1 - a) * im + a * rgb(cc)
        y0, y1, x0, x1 = box
        axs[r, 4].imshow(im[y0:y1, x0:x1], interpolation='lanczos')
        for k in present:
            axs[r, 4].contour((gt == k)[y0:y1, x0:x1], levels=[0.5], colors='white', linewidths=0.5)
        axs[r, 4].set_xticks([])
        axs[r, 4].set_yticks([])
        for sp in axs[r, 4].spines.values():
            sp.set_visible(False)
        info[f'{key}_maps_of'] = [names[k] for k in present]
for c, t in enumerate(cols):
    axs[0, c].set_title(t.replace('|', chr(10)), fontsize=7.2, pad=3)
for r, t in enumerate(['kidney level', 'thorax', 'level confusion']):
    axs[r, 0].set_ylabel(t, fontsize=7.2, labelpad=3)
    axs[r, 0].text(-0.2, 1.0, f'({"abc"[r]})', transform=axs[r, 0].transAxes, fontsize=8.5, fontweight='bold',
                   ha='right', va='top')
fs.save(fig, 'Fig7')
info['scan_dice'] = {k: float(np.nanmean([v[i] for v in json.loads(str(z['dice3d'])).values()]))
                     for i, k in enumerate(['auto', 'oracle', 'fed3d'])}
(A / 'fig7_info.json').write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
