"""Does a class token alone still tell present from absent structures? For a few validation scans, decode every class
token alone on evenly spaced slices and record, per (slice, class): the reference presence, the mask's max logit and
foreground pixels (logit > 0), and SAM's IoU-head output. Prints the AUC of each score and the hit rates per threshold.
Usage: python diag_presence.py <repo> <run dir> [scans] [slices per scan]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

repo, run = Path(sys.argv[1]), Path(sys.argv[2])
n_scans = int(sys.argv[3]) if len(sys.argv) > 3 else 6
n_slices = int(sys.argv[4]) if len(sys.argv) > 4 else 16
sys.path.insert(0, str(repo))
from fedmed_lora import data, model as M  # noqa: E402

cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
d = dict(cfg['data'], root=str(repo / 'data/TotalSegmentator_v3'), prepared=str(repo / 'data/prepared'))
dev = torch.device('cuda')
sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
M.load_trainable(sam, torch.load(run / 'best.pt', map_location='cpu'))
sam.to(dev).eval()
ncls = sam.class_tokens.shape[0] - 1


@torch.no_grad()
def token_only(emb, cls):
    """M.decode for prompts without a box, also returning the IoU head's output."""
    pe = sam.prompt_encoder
    k = len(cls)
    corners = pe.not_a_point_embed.weight.reshape(1, 1, 1, -1).expand(1, k, 2, -1)
    sparse = torch.cat([corners, sam.class_tokens[cls][None, :, None, :].to(corners.dtype)], dim=2)
    dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, *emb.shape[-2:])
    pos = sam.get_image_wide_positional_embeddings().repeat(emb.shape[0], 1, 1, 1)
    masks, iou = sam.mask_decoder(image_embeddings=emb, image_positional_embeddings=pos, sparse_prompt_embeddings=sparse,
                                  dense_prompt_embeddings=dense, multimask_output=False)
    return masks[0, :, 0], iou[0, :, 0]


ids, items = data.split_items(d['root'], d['prepared'], 'val')
order = np.random.default_rng(0).permutation(len(ids))[:n_scans]
rows = []
for j in order:
    ct, img = data.read_lps(items[j][0])
    lab, _ = data.read_lps(items[j][1])
    sp = data.spacing_zyx(img)
    zs = np.nonzero(lab.reshape(len(lab), -1).any(1))[0]
    for z in np.linspace(zs.min(), zs.max(), n_slices).round().astype(int):
        hw = data.resized_hw(*lab[z].shape, sp[1:])
        image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            emb = M.embed(sam, image[None])
            out = [token_only(emb, c) for c in torch.arange(1, ncls + 1, device=dev).split(39)]
        logits = M.to_original(torch.cat([o[0] for o in out]), hw, lab[z].shape).float()
        iou = torch.cat([o[1] for o in out]).float()
        present = np.isin(np.arange(1, ncls + 1), np.unique(lab[z]))
        mx = logits.flatten(1).max(1).values.cpu().numpy()
        fg = (logits > 0).flatten(1).sum(1).cpu().numpy()
        for c in range(ncls):
            rows.append((ids[j], int(z), c + 1, bool(present[c]), float(mx[c]), int(fg[c]), float(iou[c])))
    print(ids[j], 'done', flush=True)

r = np.array([x[3:] for x in rows], dtype=float)
pres, mx, fg, iou = r[:, 0].astype(bool), r[:, 1], r[:, 2], r[:, 3]


def auc(score):
    from scipy.stats import mannwhitneyu
    return mannwhitneyu(score[pres], score[~pres]).statistic / (pres.sum() * (~pres).sum())


print(f'{run.name}: {len(rows)} (slice, class) pairs, {pres.sum()} present')
print(f'AUC  max logit {auc(mx):.3f}   IoU head {auc(iou):.3f}   fg pixels {auc(fg):.3f}')
print('present: max-logit quantiles', np.quantile(mx[pres], [.1, .25, .5, .75, .9]).round(2))
print('absent : max-logit quantiles', np.quantile(mx[~pres], [.1, .25, .5, .75, .9, .99]).round(2))
for t in [-6, -4, -3, -2, -1, 0]:
    print(f'max logit > {t:3d}: found {np.mean(mx[pres] > t):.3f} of present, {np.mean(mx[~pres] > t):.4f} of absent')
if sam.presence:  # what automatic mode keeps: presence probability over the threshold and a mask of >= 10 pixels
    prob = 1 / (1 + np.exp(-iou))
    for t in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
        keep = (prob > t) & (fg >= 10)
        print(f'presence > {t:.2f} (+mask): found {np.mean(keep[pres]):.3f} of present, {np.mean(keep[~pres]):.4f} of absent '
              f'= {keep[~pres].sum() / len(set((x[0], x[1]) for x in rows)):.2f} false detections per slice')
np.save(Path(sys.argv[0]).with_name(f'diag_{run.parent.name}.npy'), r)
