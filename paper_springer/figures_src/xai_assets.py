"""Image assets for Fig. 3 from the saved inference (xai_<scan>.npz): the automatic masks and three coarse maps of the
trained FedCLASP model, and the box that the automatic rule derives from one map. Display: radiological convention
(read_lps arrays are already patient-right on image-left, anterior up). Usage: <nnv python> xai_assets.py [scan id]"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

A = Path(r'C:\RR AA\paper_springer\figures_src\assets')
SID = sys.argv[1] if len(sys.argv) > 1 else 's0038'
z = np.load(A / f'xai_{SID}.npz')
names = {int(k): v for k, v in json.loads(str(z['names'])).items()}
ids = {v: k for k, v in names.items()}
NPG = ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85']


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def gray(ct):
    return np.clip((ct + 160) / 400, 0, 1)


def body_box(ct, pad=4):
    lab, n = ndimage.label(ndimage.binary_opening(ct > -300, iterations=2))
    big = lab == 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))))
    ys, xs = np.where(big)
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad, xs.min() - pad, xs.max() + pad
    h, w = y1 - y0, x1 - x0
    s = max(h, w)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    return big, (max(cy - s // 2, 0), max(cx - s // 2, 0), s)


def crop(img, box):
    y0, x0, s = box
    out = np.zeros((s, s) + img.shape[2:], img.dtype)
    part = img[y0:y0 + s, x0:x0 + s]
    out[:part.shape[0], :part.shape[1]] = part
    return out


def masks_rgb(ct, lab, body, alpha=0.6):
    g = gray(ct) * body
    im = np.repeat(g[..., None] * 255, 3, 2)
    for k, c in enumerate(sorted(set(np.unique(lab)) - {0})):
        m = lab == c
        im[m] = (1 - alpha) * im[m] + alpha * rgb(NPG[c % len(NPG)])
    return im.astype(np.uint8)


def heat_rgb(ct, prob, body, color='#E64B35'):
    g = gray(ct) * body
    im = np.repeat(g[..., None] * 255, 3, 2) * 0.85
    a = np.clip(prob, 0, 1)[..., None] * 0.85
    im = (1 - a) * im + a * rgb(color)
    return im.astype(np.uint8)


def auto_box(prob, margin=0.1, min_px=10):
    peak = prob.max()
    fg = prob > min(0.5, 0.5 * peak)
    if peak < 0.05 or fg.sum() < min_px:
        return None
    lab, n = ndimage.label(fg)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max()))
    ys, xs = np.where(keep)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    my, mx = max(1, round(margin * (y1 - y0 + 1))), max(1, round(margin * (x1 - x0 + 1)))
    return y0 - my, x0 - mx, y1 + my, x1 + mx


def save(im, name, size=600):
    Image.fromarray(im).resize((size, size), Image.LANCZOS).save(A / f'{name}.png')


key = 'abdomen'
ct, gt, auto = z[f'{key}_ct'].astype(float), z[f'{key}_gt'], z[f'{key}_auto']
maps, prob = z[f'{key}_maps'].astype(float), z[f'{key}_prob']
body, box = body_box(ct)
save(crop(masks_rgb(ct, auto, body), box), 'xai_auto_abdomen')
present = sorted(set(np.unique(gt)) - {0})
kid = max((c for c in present if names[c] in ('kidney_left', 'kidney_right')), key=lambda c: (gt == c).sum())
third = max((c for c in present if c not in (ids['liver'], kid) and (gt == c).sum() > 300), key=lambda c: maps[c - 1].max())
info = {}
for nm, c, col in [('liver', ids['liver'], '#E64B35'), ('kidney', kid, '#00A087'), ('vertebra', third, '#3C5488')]:
    save(crop(heat_rgb(ct, maps[c - 1], body, col), box), f'xai_map_{nm}')
    info[nm] = dict(cls=names[c], presence=float(prob[c - 1]), peak=float(maps[c - 1].max()))
b = auto_box(maps[ids['liver'] - 1])
im = Image.fromarray(heat_rgb(ct, maps[ids['liver'] - 1], body))
d = ImageDraw.Draw(im)
d.rectangle([b[1], b[0], b[3], b[2]], outline=(255, 255, 255), width=2)
save(crop(np.asarray(im), box), 'xai_box_liver')
(A / 'xai_assets.json').write_text(json.dumps(info, indent=1))
print(info)
