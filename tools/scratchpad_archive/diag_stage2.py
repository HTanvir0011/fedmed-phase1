"""Ceiling of the two-stage automatic mode: on validation slices, for the classes truly present (reference presence,
no presence head), Dice of stage 1 (token alone) and stage 2 (token + box grown from the stage-1 mask), per pair.
Usage: python diag_stage2.py <repo> <run dir> [scans] [slices per scan]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
n_scans = int(sys.argv[3]) if len(sys.argv) > 3 else 8
n_slices = int(sys.argv[4]) if len(sys.argv) > 4 else 16
sys.path.insert(0, str(repo))
from fedmed_lora import data, model as M  # noqa: E402
from evaluate import auto_slice  # noqa: E402

cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
dev = torch.device('cuda')
sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
M.load_trainable(sam, torch.load(run / 'best.pt', map_location='cpu'))
sam.to(dev).eval()
dice = lambda p, g: (2 * (p & g).flatten(1).sum(1) / (p.flatten(1).sum(1) + g.flatten(1).sum(1)).clamp(min=1)).float()

ids, items = data.split_items(d['root'], d['prepared'], 'val')
s1, s2, lost = [], [], 0
for j in np.random.default_rng(0).permutation(len(ids))[:n_scans]:
    ct, img = data.read_lps(items[j][0])
    lab, _ = data.read_lps(items[j][1])
    sp = data.spacing_zyx(img)
    zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
    for z in np.linspace(zs.min(), zs.max(), n_slices).round().astype(int):
        hw = data.resized_hw(*lab[z].shape, sp[1:])
        present = sorted(data.class_boxes(lab[z], 10))
        if not present:
            continue
        cls = torch.tensor(present, device=dev)
        image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        gt = torch.stack([torch.from_numpy(lab[z] == c) for c in present]).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None])
            t = M.to_original(M.decode(sam, emb, torch.full((len(cls), 4), float('nan'), device=dev), cls), hw, lab[z].shape) > 0
            found, logits = auto_slice(sam, emb, hw, lab[z].shape, dev, classes=cls)
        s1 += dice(t, gt).tolist()
        got = dict(zip(found, (logits > 0) if logits is not None else []))
        for k, c in enumerate(present):
            s2.append(dice(got[c][None], gt[k][None]).item() if c in got else 0.0)
            lost += c not in got
    print(ids[j], 'done', flush=True)
s1, s2 = np.array(s1), np.array(s2)
print(f'{run.parent.name}: {len(s1)} present pairs; stage 1 mean {s1.mean():.3f} (median {np.median(s1):.3f}); '
      f'stage 2 mean {s2.mean():.3f} (median {np.median(s2):.3f}, share > 0.5 {np.mean(s2 > 0.5):.3f}); '
      f'no stage-1 mask for {lost}')
