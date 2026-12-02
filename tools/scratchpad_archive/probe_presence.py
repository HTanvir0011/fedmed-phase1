"""Can SAM's IoU token + head learn "is this class on the slice" from a class token alone? Everything else frozen (the
first pilot's weights); the head trains with BCE on token-only prompts: present classes (1) vs annotated-absent (0).
Then the AUC on validation slices, as diag_presence.py. Usage: python probe_presence.py <repo> <run dir> [steps]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
sys.path.insert(0, str(repo))
from fedmed_lora import data, model as M  # noqa: E402


def main():
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
    p = dict(cfg['prompt'], num_classes=117, negatives_per_slice=8, mix={'tight': .3, 'shift': .15, 'loose': .15, 'none': .4})
    dev = torch.device('cuda')
    sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
    M.load_trainable(sam, torch.load(run / 'best.pt', map_location='cpu'))
    sam.requires_grad_(False)
    head = [sam.mask_decoder.iou_token, sam.mask_decoder.iou_prediction_head]
    for m in head:
        m.requires_grad_(True)
    sam.to(dev).eval()
    params = [q for m in head for q in m.parameters()]
    opt = torch.optim.AdamW(params, lr=3e-4)
    scaler = torch.amp.GradScaler()
    _, items = data.split_items(d['root'], d['prepared'], 'train')
    stream = iter(torch.utils.data.DataLoader(data.TrainStream(items, d, p, seed=0), batch_size=None, num_workers=3))
    for step in range(1, steps + 1):
        s = next(stream)
        tok = torch.isnan(s['boxes']).any(1).to(dev)
        y = s['masks'].flatten(1).any(1).float().to(dev)
        with torch.autocast('cuda', dtype=torch.float16):
            with torch.no_grad():
                emb = M.embed(sam, s['image'][None].to(dev))
            _, score = M.decode(sam, emb, s['boxes'].to(dev), s['classes'].to(dev), score=True)
        loss = F.binary_cross_entropy_with_logits(score[tok].float(), y[tok])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0:
            print(step, round(loss.item(), 4), f'{int(y[tok].sum())}/{int(tok.sum())} present', flush=True)

    ids, items = data.split_items(d['root'], d['prepared'], 'val')
    rows = []
    for j in np.random.default_rng(0).permutation(len(ids))[:6]:
        ct, img = data.read_lps(items[j][0])
        lab, _ = data.read_lps(items[j][1])
        sp = data.spacing_zyx(img)
        zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
        for z in np.linspace(zs.min(), zs.max(), 16).round().astype(int):
            hw = data.resized_hw(*lab[z].shape, sp[1:])
            image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
            cls = torch.arange(1, 118, device=dev)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                emb = M.embed(sam, image[None])
                score = torch.cat([M.decode(sam, emb, torch.full((len(c), 4), float('nan'), device=dev), c, score=True)[1]
                                   for c in cls.split(39)]).float().sigmoid().cpu().numpy()
            present = np.isin(np.arange(1, 118), np.unique(lab[z]))
            rows += list(zip(present, score))
    r = np.array(rows, dtype=float)
    pres, sc = r[:, 0].astype(bool), r[:, 1]
    from scipy.stats import mannwhitneyu
    print(f'presence AUC {mannwhitneyu(sc[pres], sc[~pres]).statistic / (pres.sum() * (~pres).sum()):.3f} '
          f'over {len(r)} pairs, {pres.sum()} present')
    for t in [0.3, 0.5, 0.7, 0.9]:
        print(f'p > {t}: found {np.mean(sc[pres] > t):.3f} of present, {np.mean(sc[~pres] > t):.4f} of absent')


if __name__ == '__main__':
    main()
