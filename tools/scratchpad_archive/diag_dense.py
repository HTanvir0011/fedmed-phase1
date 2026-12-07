"""Dense presence head on validation slices: AUC overall and per anatomical group (vertebrae and ribs apart), hit rates
per threshold (found share of present (slice, class) pairs, false detections per slice), and the token-alone Dice of
stage 1 on present pairs. Usage: python diag_dense.py <repo> <run dir> [scans] [slices per scan]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
n_scans = int(sys.argv[3]) if len(sys.argv) > 3 else 8
n_slices = int(sys.argv[4]) if len(sys.argv) > 4 else 16
sys.path.insert(0, str(repo))
from fedmed_lora import data, model as M  # noqa: E402
from train import resolve_label_sets  # noqa: E402

cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
dev = torch.device('cuda')
sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
M.load_trainable(sam, torch.load(run / 'best.pt', map_location='cpu'))
sam.to(dev).eval()
classes = json.loads((Path(d['prepared']) / 'classes.json').read_text(encoding='utf-8'))
names = [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]
groups = yaml.safe_load((repo / 'configs/label_sets/groups.yaml').read_text(encoding='utf-8'))
group_of = {c: g for g, ids in resolve_label_sets(groups, list(groups), names).items() for c in ids}
for c, n in enumerate(names):
    if n.startswith(('vertebrae_', 'rib_')):
        group_of[c] = n.split('_')[0]

ids, items = data.split_items(d['root'], d['prepared'], 'val')
rows, tok = [], []
for j in np.random.default_rng(0).permutation(len(ids))[:n_scans]:
    ct, img = data.read_lps(items[j][0])
    lab, _ = data.read_lps(items[j][1])
    sp = data.spacing_zyx(img)
    zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
    for z in np.linspace(zs.min(), zs.max(), n_slices).round().astype(int):
        hw = data.resized_hw(*lab[z].shape, sp[1:])
        image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        boxes = data.class_boxes(lab[z], 10)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None])
            prob = M.presence(sam, emb).float().sigmoid().cpu().numpy()
            if boxes:
                cls = torch.tensor(sorted(boxes), device=dev)
                t = M.to_original(M.decode(sam, emb, torch.full((len(cls), 4), float('nan'), device=dev), cls), hw,
                                  lab[z].shape) > 0
                gt = torch.stack([torch.from_numpy(lab[z] == c) for c in sorted(boxes)]).to(dev)
                inter = (t & gt).flatten(1).sum(1).float()
                tok += (2 * inter / (t.flatten(1).sum(1) + gt.flatten(1).sum(1)).float()).tolist()
        present = np.isin(np.arange(1, len(prob) + 1), np.unique(lab[z]))
        rows += [(c + 1, present[c], prob[c]) for c in range(len(prob))]
    print(ids[j], 'done', flush=True)

from scipy.stats import mannwhitneyu  # noqa: E402
r = np.array(rows, dtype=float)
cls_, pres, sc = r[:, 0].astype(int), r[:, 1].astype(bool), r[:, 2]
auc = lambda m: mannwhitneyu(sc[m & pres], sc[m & ~pres]).statistic / ((m & pres).sum() * (m & ~pres).sum())
n_slices_total = len(r) / len(set(cls_))
print(f'{run.parent.name}: {len(r)} (slice, class) pairs, {pres.sum()} present; presence AUC {auc(np.ones_like(pres)):.3f}')
for g in sorted(set(group_of.values())):
    m = np.array([group_of.get(c) == g for c in cls_])
    if (m & pres).any() and (m & ~pres).any():
        print(f'  {g:18s} AUC {auc(m):.3f}  ({(m & pres).sum()} present)')
for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    print(f'p > {t}: found {np.mean(sc[pres] > t):.3f} of present, {(sc[~pres] > t).sum() / n_slices_total:.2f} false '
          f'detections per slice')
tok = np.array(tok)
print(f'token alone on present pairs: mean Dice {tok.mean():.3f}, median {np.median(tok):.3f}, share > 0.5 {np.mean(tok > 0.5):.3f}')
