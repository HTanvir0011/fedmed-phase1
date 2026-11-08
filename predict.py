"""Segment a new CT from user-supplied boxes (e.g. drawn by a clinician or produced by a separate localiser).

    python predict.py --run runs/E3_dual --ct scan.nii.gz --boxes boxes.json --out scan_pred.nii.gz

boxes.json maps structure names (see <prepared>/classes.json) to one 3D box in world coordinates (mm, LPS as in ITK):
    {"liver": [x0, y0, z0, x1, y1, z1], "spleen": [...]}
Every axial slice inside a box's z-range is prompted with that box's in-plane extent; the output label map uses the
class ids of classes.json and the input CT's grid (reoriented to LPS).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from fedmed_lora import data
from fedmed_lora import model as M
from fedmed_lora.utils import amp_dtype, apply_overrides


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--ct', required=True)
    ap.add_argument('--boxes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    a = ap.parse_args()
    cfg = apply_overrides(json.loads((Path(a.run) / 'config.json').read_text(encoding='utf-8')), a.set)
    classes = json.loads((Path(cfg['data']['prepared']) / 'classes.json').read_text(encoding='utf-8'))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
    M.load_trainable(sam, torch.load(Path(a.run) / a.ckpt, map_location='cpu'))
    sam.to(dev).eval()
    dtype = amp_dtype(cfg['train']['amp'])

    ct, img = data.read_lps(a.ct)
    boxes = {}
    for name, b in json.loads(Path(a.boxes).read_text(encoding='utf-8')).items():
        if name not in classes or name == 'background':
            raise SystemExit(f'unknown structure {name!r}; valid names are in classes.json')
        lo, hi = (np.array(img.TransformPhysicalPointToIndex([float(v) for v in p])) for p in (b[:3], b[3:]))
        lo, hi = np.clip(np.minimum(lo, hi), 0, np.array(img.GetSize()) - 1), np.clip(np.maximum(lo, hi), 0, np.array(img.GetSize()) - 1)
        boxes[classes[name]] = (int(lo[2]), int(hi[2]), (int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])))  # z0, z1, xy box
    pred = np.zeros(ct.shape, np.uint8)
    for z in range(len(ct)):
        ids = [c for c, (z0, z1, _) in boxes.items() if z0 <= z <= z1]
        if not ids:
            continue
        hw = data.resized_hw(*ct[z].shape, data.spacing_zyx(img)[1:])
        sam_boxes = torch.from_numpy(np.stack([data.to_sam_box(boxes[c][2], ct[z].shape, hw) for c in ids]))
        with torch.autocast(dev.type, dtype=dtype, enabled=dtype is not None):
            image = data.sam_image(ct[z], cfg['data']['windows'], hw, cfg['data'].get('pixel_norm', 'imagenet'))
            logits = M.predict(sam, image.to(dev), sam_boxes.to(dev), hw, ct[z].shape)
        best, arg = logits.max(0)
        pred[z] = np.where((best > 0).cpu().numpy(), np.asarray(ids)[arg.cpu().numpy()], 0)
    out = sitk.GetImageFromArray(pred)
    out.CopyInformation(img)
    sitk.WriteImage(out, a.out, True)
    print(f'wrote {a.out}: {len(boxes)} structures, {int((pred > 0).sum())} labelled voxels')


if __name__ == '__main__':
    main()
