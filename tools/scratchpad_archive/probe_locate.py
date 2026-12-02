"""Dense query head that both detects and coarsely localises every class: each class token (detached) attends over the
image embedding, then reads out a presence logit and a mask embedding whose dot product with per-pixel features gives a
64 x 64 coarse mask per class. Encoder, tokens and decoder frozen (a pilot's best.pt); only the head trains (presence
BCE + coarse BCE/Dice on every class). Then on validation slices: presence AUC, and with the box grown from the coarse
mask, stage-2 (token + box) Dice of the frozen decoder, for the reference-present pairs and in full automatic mode.
Usage: python probe_locate.py <repo> <run dir> [steps]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
steps = int(sys.argv[3]) if __name__ == '__main__' and len(sys.argv) > 3 else 3000
occ = __name__ == '__main__' and len(sys.argv) > 4 and sys.argv[4] == 'occ'  # binary cell occupancy targets
sys.path.insert(0, str(repo))
from fedmed_lora import data, model as M  # noqa: E402
NC = 117


class Head(nn.Module):
    def __init__(self, dim=256, heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.mask = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.pix = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 1))

    def forward(self, tokens, emb, pos):
        a, _ = self.attn(tokens[None], (emb + pos).flatten(2).transpose(1, 2), emb.flatten(2).transpose(1, 2))
        q = self.norm(tokens[None] + a)[0]
        coarse = (self.mask(q) @ self.pix(emb)[0].flatten(1)) / q.shape[1] ** 0.5
        return self.out(q)[:, 0], coarse.view(len(q), *emb.shape[-2:])


def box_of(fg, shape, margin=0.1):
    """Bounding box of the foreground after dropping components under 10 % of the largest, grown by margin per side."""
    comp, n = ndimage.label(fg)
    if n > 1:
        sizes = np.bincount(comp.ravel())[1:]
        fg = np.isin(comp, np.flatnonzero(sizes >= 0.1 * sizes.max()) + 1)
    ys, xs = np.nonzero(fg)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gx, gy = max(1, round(margin * (x1 - x0 + 1))), max(1, round(margin * (y1 - y0 + 1)))
    return (max(0, x0 - gx), max(0, y0 - gy), min(shape[1] - 1, x1 + gx), min(shape[0] - 1, y1 + gy))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1) * max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return ix / (area(a) + area(b) - ix)


def main():
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
    dev = torch.device('cuda')
    sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False, presence=False))
    state = torch.load(run / 'best.pt', map_location='cpu')
    names = {n for n, p in sam.named_parameters() if p.requires_grad}
    M.load_trainable(sam, {n: v for n, v in state.items() if n in names})
    sam.requires_grad_(False)
    sam.to(dev).eval()
    head = Head().to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    tokens = sam.class_tokens[1:].detach().float()
    pos = sam.get_image_wide_positional_embeddings().float()

    def prep(ct_z, lab_z, sp):
        hw = data.resized_hw(*lab_z.shape, sp[1:])
        image = data.sam_image(ct_z, d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None]).float()
        g = (-(-hw[0] // 16), -(-hw[1] // 16))
        oh = F.one_hot(torch.from_numpy(lab_z.astype(np.int64)).to(dev), NC + 1).permute(2, 0, 1).float()
        t = F.interpolate(oh[None, 1:], size=g, mode='area')[0]
        t = (t > 0).float() if occ else t
        return hw, emb, g, t

    _, items = data.split_items(d['root'], d['prepared'], 'train')
    rng = np.random.default_rng(0)
    step, hist = 0, []
    head.train()
    while step < steps:
        ct_path, lab_path = items[rng.integers(len(items))]
        ct, img = data.read_lps(ct_path)
        lab, _ = data.read_lps(lab_path)
        sp = data.spacing_zyx(img)
        zs = data.labelled_slices(lab)
        for z in rng.choice(zs, min(8, len(zs)), replace=False):
            hw, emb, g, t = prep(ct[z], lab[z], sp)
            counts = np.bincount(lab[z].ravel(), minlength=NC + 1)[1:NC + 1]
            y = torch.tensor(counts >= 10, dtype=torch.float32, device=dev)
            ok = torch.tensor((counts >= 10) | (counts == 0), device=dev)
            plog, coarse = head(tokens, emb, pos)
            c = coarse[:, :g[0], :g[1]]
            pres = F.binary_cross_entropy_with_logits(plog[ok], y[ok])
            bce = F.binary_cross_entropy_with_logits(c, t)
            p = c.sigmoid()[y.bool()]
            tp = t[y.bool()]
            dice = (1 - (2 * (p * tp).flatten(1).sum(1) + 1) / (p.flatten(1).sum(1) + tp.flatten(1).sum(1) + 1)).mean()
            loss = pres + bce * 10 + dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append([pres.item(), bce.item(), dice.item()])
            step += 1
            if step % 250 == 0:
                print(step, np.round(np.mean(hist[-250:], 0), 4).tolist(), flush=True)

    torch.save(head.state_dict(), Path(__file__).with_name(f'probe_locate_{run.parent.name}{"_occ" if occ else ""}.pt'))
    head.eval()
    ids, items = data.split_items(d['root'], d['prepared'], 'val')
    rows, cd, s2, bi, auto, fps, nsl = [], [], [], [], [], 0, 0
    for j in np.random.default_rng(0).permutation(len(ids))[:8]:
        ct, img = data.read_lps(items[j][0])
        lab, _ = data.read_lps(items[j][1])
        sp = data.spacing_zyx(img)
        zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
        for z in np.linspace(zs.min(), zs.max(), 16).round().astype(int):
            hw, emb, g, _ = prep(ct[z], lab[z], sp)
            shape = lab[z].shape
            gtb = data.class_boxes(lab[z], 10)
            with torch.no_grad():
                plog, coarse = head(tokens, emb, pos)
                prob = plog.sigmoid().cpu().numpy()
            nsl += 1
            rows += list(zip(np.isin(np.arange(1, NC + 1), np.unique(lab[z])), prob))
            pred = set((np.flatnonzero(prob > 0.5) + 1).tolist())
            want = sorted(set(gtb) | pred)
            if not want:
                continue
            with torch.no_grad():
                up = M.to_original(coarse[torch.tensor(want, device=dev) - 1], hw, shape).sigmoid().cpu().numpy()
            boxes = {}
            for k, c in enumerate(want):
                fg = up[k] > min(0.5, 0.5 * up[k].max())
                boxes[c] = box_of(fg, shape)
                if c in gtb:
                    gt = lab[z] == c
                    cd.append(2 * (fg & gt).sum() / (fg.sum() + gt.sum()))
                    bi.append(iou(boxes[c], gtb[c]))
            b = torch.from_numpy(np.stack([data.to_sam_box(boxes[c], shape, hw) for c in want])).to(dev)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                m = (M.to_original(M.decode(sam, emb, b, torch.tensor(want, device=dev)), hw, shape) > 0).cpu().numpy()
            for k, c in enumerate(want):
                if c in gtb:
                    gt = lab[z] == c
                    dc = 2 * (m[k] & gt).sum() / (m[k].sum() + gt.sum())
                    s2.append(dc)
                    auto.append(dc if c in pred else 0.0)
                elif c in pred:
                    fps += 1
        print(ids[j], 'done', flush=True)
    r = np.array(rows, dtype=float)
    pres, sc = r[:, 0].astype(bool), r[:, 1]
    from scipy.stats import mannwhitneyu
    print(f'presence AUC {mannwhitneyu(sc[pres], sc[~pres]).statistic / (pres.sum() * (~pres).sum()):.3f}; '
          f'p > 0.5 finds {np.mean(sc[pres] > 0.5):.3f} of present, {(sc[~pres] > 0.5).sum() / nsl:.2f} false per slice')
    for name, v in (('coarse mask Dice', cd), ('box IoU', bi), ('stage 2 with coarse box', s2), ('automatic', auto)):
        v = np.array(v)
        print(f'{name:24s} mean {v.mean():.3f} median {np.median(v):.3f} share > 0.5 {np.mean(v > 0.5):.3f} (n {len(v)})')
    print(f'false detections (absent, stage-2 mask decoded): {fps / nsl:.2f} per slice')


if __name__ == '__main__':
    main()
