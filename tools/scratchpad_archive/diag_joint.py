"""The jointly trained presence + coarse-mask head of a round-5 pilot (model.locate) on validation slices, per anatomical
group (vertebrae and ribs apart): presence AUC and found share at p > thr, the same for the coarse mask's peak as the
presence score, coarse-mask Dice and box IoU on present pairs, stage-2 (token + box) Dice with the coarse box and with
the reference box grown 10 % (the box ceiling), and automatic per pair (stage 2 with the coarse box if found, else 0).
Usage: python diag_joint.py <repo> <run dir> [scans] [slices per scan] [thr]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import mannwhitneyu

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
n_scans = int(sys.argv[3]) if len(sys.argv) > 3 else 8
n_slices = int(sys.argv[4]) if len(sys.argv) > 4 else 16
thr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
sys.path.insert(0, str(repo))
sys.path.insert(0, str(Path(__file__).parent))
from fedmed_lora import data, model as M  # noqa: E402
from train import resolve_label_sets  # noqa: E402
from probe_locate import box_of, iou  # noqa: E402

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


def stage2(emb, boxes, cls, hw, shape):
    b = torch.from_numpy(np.stack([data.to_sam_box(x, shape, hw) for x in boxes])).to(dev)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        return (M.to_original(M.decode(sam, emb, b, cls), hw, shape) > 0).cpu().numpy()


dice = lambda p, g: 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)
ids, items = data.split_items(d['root'], d['prepared'], 'val')
rows, scores = [], []  # scores: (class, present, presence prob, coarse peak) for every class on every slice
for j in np.random.default_rng(0).permutation(len(ids))[:n_scans]:
    ct, img = data.read_lps(items[j][0])
    lab, _ = data.read_lps(items[j][1])
    sp = data.spacing_zyx(img)
    zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
    for z in np.linspace(zs.min(), zs.max(), n_slices).round().astype(int):
        shape, hw = lab[z].shape, data.resized_hw(*lab[z].shape, sp[1:])
        image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None])
            plog, coarse = M.presence(sam, emb, coarse=True)
        g = (-(-hw[0] // 16), -(-hw[1] // 16))
        prob = plog.float().sigmoid().cpu().numpy()
        peak = coarse[:, :g[0], :g[1]].float().amax((1, 2)).sigmoid().cpu().numpy()
        on = np.isin(np.arange(1, len(prob) + 1), np.unique(lab[z]))
        scores += [(c + 1, on[c], prob[c], peak[c]) for c in range(len(prob))]
        gtb = data.class_boxes(lab[z], 10)
        if not gtb:
            continue
        present = sorted(gtb)
        cls = torch.tensor(present, device=dev)
        with torch.no_grad():
            up = M.to_original(coarse[cls - 1].float(), hw, shape).sigmoid().cpu().numpy()
        fg = [u > min(0.5, 0.5 * u.max()) for u in up]
        box_c = [box_of(f, shape) if f.any() else (0, 0, shape[1] - 1, shape[0] - 1) for f in fg]
        box_g = [box_of(lab[z] == c, shape) for c in present]
        s2c, s2g = stage2(emb, box_c, cls, hw, shape), stage2(emb, box_g, cls, hw, shape)
        for k, c in enumerate(present):
            gt = lab[z] == c
            rows.append(dict(cls=c, group=group_of.get(c, '?'), p=prob[c - 1], peak=peak[c - 1], coarse=dice(fg[k], gt),
                             box_iou=iou(box_c[k], gtb[c]), s2_coarse_box=dice(s2c[k], gt), s2_ref_box_10pct=dice(s2g[k], gt)))
    print(ids[j], 'done', flush=True)

s = pd.DataFrame(scores, columns=['cls', 'on', 'p', 'peak'])
s['group'] = s.cls.map(lambda c: group_of.get(c, '?'))
auc = lambda x, col: mannwhitneyu(x[x.on][col], x[~x.on][col]).statistic / (x.on.sum() * (~x.on).sum()) \
    if x.on.any() and (~x.on).any() else np.nan
df = pd.DataFrame(rows)
df['auto'] = df.s2_coarse_box * (df.p > thr)
cols = ['coarse', 'box_iou', 's2_coarse_box', 's2_ref_box_10pct', 'auto']
out = df.groupby('group')[cols].mean()
out.insert(0, 'found', df.groupby('group').p.apply(lambda v: np.mean(v > thr)))
out.insert(0, 'p_median', df.groupby('group').p.median())
out.insert(0, 'auc_peak', [auc(s[s.group == k], 'peak') for k in out.index])
out.insert(0, 'auc_p', [auc(s[s.group == k], 'p') for k in out.index])
out['pairs'] = df.groupby('group').size()
out.loc['ALL'] = [auc(s, 'p'), auc(s, 'peak'), df.p.median(), np.mean(df.p > thr), *df[cols].mean(), len(df)]
pd.set_option('display.width', 220)
print(f'{run.parent.name}: threshold {thr}')
print(out.round(3).to_string())
n_sl = len(s) / s.cls.nunique()
for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
    print(f'p > {t}: found {np.mean(s.p[s.on] > t):.3f}, false {np.sum(s.p[~s.on] > t) / n_sl:.2f}/slice | '
          f'peak > {t}: found {np.mean(s.peak[s.on] > t):.3f}, false {np.sum(s.peak[~s.on] > t) / n_sl:.2f}/slice')
df.to_csv(Path(__file__).with_name(f'diag_joint_{run.parent.name}.csv'), index=False)
