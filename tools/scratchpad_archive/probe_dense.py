"""Dense presence head probe: each class token attends over the slice's image embedding (one cross-attention layer +
MLP readout) -> a presence logit for every class at once, BCE on every class (present >= 10 px = 1, absent = 0, specks
ignored). Encoder, tokens and decoder frozen (a pilot's best.pt); only the head trains. Then the AUC on validation
slices, as diag_presence.py. Usage: python probe_dense.py <repo> <run dir> [steps]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
sys.path.insert(0, str(repo))
from fedmed_lora import data, model as M  # noqa: E402


class Head(nn.Module):
    def __init__(self, dim=256, heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, tokens, emb, pos):
        k = (emb + pos).flatten(2).transpose(1, 2)
        a, _ = self.attn(tokens[None], k, emb.flatten(2).transpose(1, 2))
        return self.out(self.norm(tokens[None] + a))[0, :, 0]


def main():
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
    dev = torch.device('cuda')
    sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
    M.load_trainable(sam, torch.load(run / 'best.pt', map_location='cpu'))
    sam.requires_grad_(False)
    sam.to(dev).eval()
    head = Head().to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    tokens = sam.class_tokens[1:].detach().float()
    pos = sam.get_image_wide_positional_embeddings().float()
    _, items = data.split_items(d['root'], d['prepared'], 'train')
    rng = np.random.default_rng(0)

    def embed(ct_z, lab_z, sp):
        hw = data.resized_hw(*lab_z.shape, sp[1:])
        image = data.sam_image(ct_z, d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            return M.embed(sam, image[None]).float()

    step, losses = 0, []
    while step < steps:
        ct_path, lab_path = items[rng.integers(len(items))]
        ct, img = data.read_lps(ct_path)
        lab, _ = data.read_lps(lab_path)
        sp = data.spacing_zyx(img)
        zs = data.labelled_slices(lab)
        for z in rng.choice(zs, min(8, len(zs)), replace=False):
            counts = np.bincount(lab[z].ravel(), minlength=118)[1:118]
            y = torch.tensor(counts >= 10, dtype=torch.float32, device=dev)
            ok = torch.tensor((counts >= 10) | (counts == 0), device=dev)
            loss = F.binary_cross_entropy_with_logits(head(tokens, embed(ct[z], lab[z], sp), pos)[ok], y[ok])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0:
                print(step, round(float(np.mean(losses[-100:])), 4), flush=True)

    ids, items = data.split_items(d['root'], d['prepared'], 'val')
    rows = []
    head.eval()
    for j in np.random.default_rng(0).permutation(len(ids))[:6]:
        ct, img = data.read_lps(items[j][0])
        lab, _ = data.read_lps(items[j][1])
        sp = data.spacing_zyx(img)
        zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
        for z in np.linspace(zs.min(), zs.max(), 16).round().astype(int):
            with torch.no_grad():
                p = head(tokens, embed(ct[z], lab[z], sp), pos).sigmoid().cpu().numpy()
            rows += list(zip(np.isin(np.arange(1, 118), np.unique(lab[z])), p))
    r = np.array(rows, dtype=float)
    pres, sc = r[:, 0].astype(bool), r[:, 1]
    from scipy.stats import mannwhitneyu
    print(f'dense presence AUC {mannwhitneyu(sc[pres], sc[~pres]).statistic / (pres.sum() * (~pres).sum()):.3f} '
          f'over {len(r)} pairs, {pres.sum()} present')
    for t in [0.3, 0.5, 0.7, 0.9]:
        print(f'p > {t}: found {np.mean(sc[pres] > t):.3f} of present, {np.mean(sc[~pres] > t):.4f} of absent '
              f'= {(sc[~pres] > t).sum() / 96:.2f} false detections per slice')


if __name__ == '__main__':
    main()
