"""probe_locate.py with a stronger head, to choose its design on frozen first-pilot features: `layers` query-decoder
layers (cross-attention over the image, then self-attention among the class queries and an MLP, DETR-style), and
`hr`: pixel features upsampled 64 -> 256 by a copy of SAM's own mask-decoder upscaling (32 channels), mask embeddings
from a SAM-style hypernetwork MLP, so coarse masks are 256 x 256 instead of 64 x 64. Same evaluation as probe_locate.
Usage: python probe_locate2.py <repo> <run dir> <steps> <layers> <hr 0/1> [tag]"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
steps, n_layers, hr = int(sys.argv[3]), int(sys.argv[4]), bool(int(sys.argv[5]))
tag = sys.argv[6] if len(sys.argv) > 6 else f'L{n_layers}{"hr" if hr else ""}'
sys.path.insert(0, str(repo))
sys.path.insert(0, str(Path(__file__).parent))
from fedmed_lora import data, model as M  # noqa: E402
from probe_locate import box_of, iou  # noqa: E402
NC = 117


class Layer(nn.Module):
    def __init__(self, dim, heads, self_attn):
        super().__init__()
        self.cross, self.n1 = nn.MultiheadAttention(dim, heads, batch_first=True), nn.LayerNorm(dim)
        if self_attn:
            self.self_, self.n2 = nn.MultiheadAttention(dim, heads, batch_first=True), nn.LayerNorm(dim)
            self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
            self.n3 = nn.LayerNorm(dim)

    def forward(self, q, k, v):
        q = self.n1(q + self.cross(q, k, v)[0])
        if hasattr(self, 'self_'):
            q = self.n2(q + self.self_(q, q, q)[0])
            q = self.n3(q + self.ffn(q))
        return q


class Head(nn.Module):
    def __init__(self, sam, layers=1, hr=False, dim=256, heads=8):
        super().__init__()
        self.layers = nn.ModuleList([Layer(dim, heads, layers > 1) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        md = sam.mask_decoder
        if hr:  # SAM's own upscaling, copied (trainable): 64 x 64 x 256 -> 256 x 256 x 32
            self.up1, self.upn, self.up2 = (copy.deepcopy(md.upscale_conv1), copy.deepcopy(md.upscale_layer_norm),
                                            copy.deepcopy(md.upscale_conv2))
            self.mask = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 32))
        else:
            self.mask = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.pix = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.hr = hr

    def forward(self, tokens, emb, pos):
        q, k, v = tokens[None], (emb + pos).flatten(2).transpose(1, 2), emb.flatten(2).transpose(1, 2)
        for layer in self.layers:
            q = layer(q, k, v)
        q = q[0]
        if self.hr:
            pix = F.gelu(self.up2(F.gelu(self.upn(self.up1(emb)))))[0]  # (32, 256, 256)
        else:
            pix = self.pix(emb)[0]
        coarse = (self.mask(q) @ pix.flatten(1)) / pix.shape[0] ** 0.5
        return self.out(q)[:, 0], coarse.view(len(q), *pix.shape[-2:])


def main():
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
    dev = torch.device('cuda')
    sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False, presence=False, locate=False))
    state = torch.load(run / 'best.pt', map_location='cpu')
    names = {n for n, p in sam.named_parameters() if p.requires_grad}
    M.load_trainable(sam, {n: v for n, v in state.items() if n in names})
    sam.requires_grad_(False)
    sam.to(dev).eval()
    head = Head(sam, n_layers, hr).to(dev).requires_grad_(True)
    print(tag, 'head parameters', sum(p.numel() for p in head.parameters()), flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    tokens = sam.class_tokens[1:].detach().float()
    pos = sam.get_image_wide_positional_embeddings().float()
    cell = 4 if hr else 16

    def prep(ct_z, lab_z, sp):
        hw = data.resized_hw(*lab_z.shape, sp[1:])
        image = data.sam_image(ct_z, d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None]).float()
        g = (-(-hw[0] // cell), -(-hw[1] // cell))
        oh = F.one_hot(torch.from_numpy(lab_z.astype(np.int64)).to(dev), NC + 1).permute(2, 0, 1).float()
        return hw, emb, g, F.interpolate(oh[None, 1:], size=g, mode='area')[0]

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
            bce = F.binary_cross_entropy_with_logits(c[ok], t[ok])
            on = y.bool()
            p, tp = c[on].sigmoid(), t[on]
            dice = (1 - (2 * (p * tp).flatten(1).sum(1) + 1) / (p.flatten(1).sum(1) + tp.flatten(1).sum(1) + 1)).mean() \
                if on.any() else c.sum() * 0
            loss = pres + bce * 10 + dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append([pres.item(), bce.item(), dice.item()])
            step += 1
            if step % 500 == 0:
                print(step, np.round(np.mean(hist[-500:], 0), 4).tolist(), flush=True)

    torch.save(head.state_dict(), Path(__file__).with_name(f'probe_locate2_{tag}.pt'))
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
    r = np.array(rows, dtype=float)
    pres, sc = r[:, 0].astype(bool), r[:, 1]
    from scipy.stats import mannwhitneyu
    print(f'{tag}: presence AUC {mannwhitneyu(sc[pres], sc[~pres]).statistic / (pres.sum() * (~pres).sum()):.3f}; '
          f'p > 0.5 finds {np.mean(sc[pres] > 0.5):.3f} of present, {(sc[~pres] > 0.5).sum() / nsl:.2f} false per slice')
    for name, v in (('coarse mask Dice', cd), ('box IoU', bi), ('stage 2 with coarse box', s2), ('automatic', auto)):
        v = np.array(v)
        print(f'{tag}: {name:24s} mean {v.mean():.3f} median {np.median(v):.3f} share > 0.5 {np.mean(v > 0.5):.3f}')
    print(f'{tag}: false detections (absent, stage-2 mask decoded): {fps / nsl:.2f} per slice', flush=True)


if __name__ == '__main__':
    main()
