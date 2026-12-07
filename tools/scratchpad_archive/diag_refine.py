"""Where automatic mode loses, per anatomical group (vertebrae and ribs apart): on validation slices, for each structure
truly present, the Dice of stage 2 (token + box) with boxes from (a) the token-alone mask, (b) the probe's coarse mask
(probe_locate.py head), (c) the reference box grown 10 % (the box approach's ceiling), plus the tight reference box.
Usage: python diag_groups.py <repo> <run dir> <probe head .pt> [scans] [slices per scan]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

repo, run, head_pt = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n_scans = int(sys.argv[4]) if len(sys.argv) > 4 else 8
n_slices = int(sys.argv[5]) if len(sys.argv) > 5 else 16
sys.path.insert(0, str(repo))
sys.path.insert(0, str(Path(__file__).parent))
from fedmed_lora import data, model as M  # noqa: E402
from train import resolve_label_sets  # noqa: E402
from probe_locate import Head, box_of  # noqa: E402

cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
dev = torch.device('cuda')
sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False, presence=False))
state = torch.load(run / 'best.pt', map_location='cpu')
M.load_trainable(sam, {n: v for n, v in state.items() if n in {n for n, p in sam.named_parameters() if p.requires_grad}})
sam.to(dev).eval()
head = Head().to(dev).eval()
head.load_state_dict(torch.load(head_pt, map_location='cpu'))
tokens, pos = sam.class_tokens[1:].detach().float(), sam.get_image_wide_positional_embeddings().float()
classes = json.loads((Path(d['prepared']) / 'classes.json').read_text(encoding='utf-8'))
names = [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]
groups = yaml.safe_load((repo / 'configs/label_sets/groups.yaml').read_text(encoding='utf-8'))
group_of = {c: g for g, ids in resolve_label_sets(groups, list(groups), names).items() for c in ids}
for c, n in enumerate(names):
    if n.startswith(('vertebrae_', 'rib_')):
        group_of[c] = n.split('_')[0]


def stage2(emb, boxes, cls, hw, shape):
    b = torch.from_numpy(np.stack([data.to_sam_box(x, shape, hw) for x in boxes])).to(dev)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        return (M.to_original(M.decode(sam, emb, b, cls), hw, shape) > 0).cpu().numpy()


dice = lambda p, g: 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)
ids, items = data.split_items(d['root'], d['prepared'], 'val')
rows = []
for j in np.random.default_rng(0).permutation(len(ids))[:n_scans]:
    ct, img = data.read_lps(items[j][0])
    lab, _ = data.read_lps(items[j][1])
    sp = data.spacing_zyx(img)
    zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
    for z in np.linspace(zs.min(), zs.max(), n_slices).round().astype(int):
        shape, hw = lab[z].shape, data.resized_hw(*lab[z].shape, sp[1:])
        gtb = data.class_boxes(lab[z], 10)
        if not gtb:
            continue
        present = sorted(gtb)
        cls = torch.tensor(present, device=dev)
        image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None])
            tok = (M.to_original(M.decode(sam, emb, torch.full((len(cls), 4), float('nan'), device=dev), cls), hw, shape) > 0).cpu().numpy()
        with torch.no_grad():
            _, coarse = head(tokens, emb.float(), pos)
            up = M.to_original(coarse[cls - 1], hw, shape).sigmoid().cpu().numpy()
        fg_c = [u > min(0.5, 0.5 * u.max()) for u in up]
        box_t = [box_of(t, shape) if t.sum() >= 10 else gtb[c] for t, c in zip(tok, present)]  # (empty token mask: rare)
        box_c = [box_of(f, shape) if f.any() else gtb[c] for f, c in zip(fg_c, present)]
        box_g = [box_of(lab[z] == c, shape) for c in present]
        tight = stage2(emb, [gtb[c] for c in present], cls, hw, shape)
        s2t, s2c, s2g = stage2(emb, box_t, cls, hw, shape), stage2(emb, box_c, cls, hw, shape), stage2(emb, box_g, cls, hw, shape)
        s3c = stage2(emb, [box_of(m, shape) if m.sum() >= 10 else bx for m, bx in zip(s2c, box_c)], cls, hw, shape)
        s3t = stage2(emb, [box_of(m, shape) if m.sum() >= 10 else bx for m, bx in zip(s2t, box_t)], cls, hw, shape)
        for k, c in enumerate(present):
            g = lab[z] == c
            rows.append(dict(cls=c, group=group_of.get(c, '?'), token=dice(tok[k], g),
                             s2_token_box=dice(s2t[k], g), coarse=dice(fg_c[k], g), s2_coarse_box=dice(s2c[k], g),
                             s2_ref_box_10pct=dice(s2g[k], g), tight_box=dice(tight[k], g), s3_coarse=dice(s3c[k], g), s3_token=dice(s3t[k], g)))
    print(ids[j], 'done', flush=True)
df = pd.DataFrame(rows)
cols = ['s2_token_box', 's3_token', 's2_coarse_box', 's3_coarse', 's2_ref_box_10pct']
out = df.groupby('group')[cols].mean().assign(pairs=df.groupby('group').size())
out.loc['ALL'] = [*df[cols].mean(), len(df)]
pd.set_option('display.width', 200)
print(out.round(3).to_string())
df.to_csv(Path(__file__).with_name(f'diag_refine_{run.parent.name}.csv'), index=False)
