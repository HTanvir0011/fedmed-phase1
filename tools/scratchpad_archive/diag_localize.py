"""How well does a class token alone localise its structure? On validation slices where a class is present, the Dice
of the token-only mask (stage 1 of automatic mode) and of the box-prompted mask (tight box, as oracle) with the
reference. Presence heads are not loaded (only stage-1 masks matter here).
Usage: python diag_localize.py <repo> <run dir> [scans] [slices per scan]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
n_scans = int(sys.argv[3]) if len(sys.argv) > 3 else 4
n_slices = int(sys.argv[4]) if len(sys.argv) > 4 else 12
sys.path.insert(0, str(repo))
from fedmed_lora import data, model as M  # noqa: E402

cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
dev = torch.device('cuda')
sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False, presence=False))
state = torch.load(run / 'best.pt', map_location='cpu')
names = {n for n, p in sam.named_parameters() if p.requires_grad}
M.load_trainable(sam, {n: v for n, v in state.items() if n in names})
sam.to(dev).eval()

ids, items = data.split_items(d['root'], d['prepared'], 'val')
tok, box = [], []
for j in np.random.default_rng(0).permutation(len(ids))[:n_scans]:
    ct, img = data.read_lps(items[j][0])
    lab, _ = data.read_lps(items[j][1])
    sp = data.spacing_zyx(img)
    zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
    for z in np.linspace(zs.min(), zs.max(), n_slices).round().astype(int):
        hw = data.resized_hw(*lab[z].shape, sp[1:])
        boxes = data.class_boxes(lab[z], 10)
        if not boxes:
            continue
        cls = torch.tensor(sorted(boxes), device=dev)
        b = torch.from_numpy(np.stack([data.to_sam_box(boxes[c], lab[z].shape, hw) for c in sorted(boxes)])).to(dev)
        image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None])
            t = M.to_original(M.decode(sam, emb, torch.full_like(b, float('nan')), cls), hw, lab[z].shape) > 0
            o = M.to_original(M.decode(sam, emb, b, cls), hw, lab[z].shape) > 0
        gt = torch.stack([torch.from_numpy(lab[z] == c) for c in sorted(boxes)]).to(dev)
        for pred, out in ((t, tok), (o, box)):
            inter = (pred & gt).flatten(1).sum(1).float()
            out += (2 * inter / (pred.flatten(1).sum(1) + gt.flatten(1).sum(1)).float()).tolist()
    print(ids[j], 'done', flush=True)
tok, box = np.array(tok), np.array(box)
print(f'{run.parent.name}: {len(tok)} present (slice, class) pairs')
print(f'token alone: mean Dice {tok.mean():.3f}, median {np.median(tok):.3f}, share > 0.5: {np.mean(tok > 0.5):.3f}')
print(f'tight box:   mean Dice {box.mean():.3f}, median {np.median(box):.3f}, share > 0.5: {np.mean(box > 0.5):.3f}')
