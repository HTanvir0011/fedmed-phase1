"""Local inference for the qualitative / explainability figure (Fig. 7), with the repository's own evaluation code.
FedCLASP seed 0 (S-A, P1, final model = best.pt with train.keep=last) on one adult S-A test scan:
  - evaluate.sam_predict in modes auto and oracle (exactly the evaluation pipeline, incl. largest 3D components);
  - presence probabilities and 64x64 coarse localisation maps on two chosen slices (what the self-prompting sees);
  - the FedAvg-3D (SA3D_fedavg_s0) prediction on the same grid.
Writes figures_src/assets/xai_<scan>.npz. Usage: <nnv python> xai_infer.py [scan id]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r'C:\RR AA')
sys.path.insert(0, str(ROOT))
import evaluate as E  # noqa: E402
from fedmed_lora import data  # noqa: E402
from fedmed_lora import model as M  # noqa: E402

SID = sys.argv[1] if len(sys.argv) > 1 else 's0038'
RUN = ROOT / 'results' / 'phase1' / 'SA_fedclasp_s0' / 'run'
OUT = ROOT / 'paper_springer' / 'figures_src' / 'assets'
CT = ROOT / 'data' / 'TotalSegmentator_v3' / 'Totalsegmentator_dataset_v300'
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

cfg = json.loads((RUN / 'config.json').read_text(encoding='utf-8'))
mcfg = dict(cfg['model'], checkpoint=str(ROOT / 'checkpoints' / 'sam-vit-base'), revision=None)
sam, _ = M.build_model(mcfg)
M.load_trainable(sam, torch.load(RUN / 'best.pt', map_location='cpu'))
sam.to(dev).eval()
amp = lambda: torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda')  # noqa: E731
d, p = cfg['data'], cfg['prompt']
assert p['presence_threshold'] == 0.3

ct, img = data.read_lps(CT / SID / 'ct.nii.gz')
lab, limg = data.read_lps(ROOT / 'data' / 'prepared' / 'labels' / f'{SID}.nii.gz')
assert ct.shape == lab.shape, (ct.shape, lab.shape)
sp = data.spacing_zyx(img)
ids = json.loads((ROOT / 'data' / 'prepared' / 'classes.json').read_text())
names = {v: k for k, v in ids.items()}

t0 = time.time()
with torch.no_grad():
    preds = E.sam_predict(sam, ct, lab, sp, ['auto', 'oracle'], 0, d, p, dev, amp)
print(f'sam_predict {time.time() - t0:.0f} s for {len(lab)} slices')

fed3d = data.read_lps(ROOT / 'results' / 'phase1' / 'SA3D_fedavg_s0' / 'run' / 'preds' / f'{SID}.nii.gz')[0]
assert fed3d.shape == lab.shape


def area(z, names_):
    return sum(int((lab[z] == ids[n]).sum()) for n in names_)


def level_confusion(z):
    """Pixels on slice z where the automatic mode labels a vertebra or rib with the class of the next level."""
    a, g, n = preds['auto'][z], lab[z], 0
    for c in set(np.unique(a)) - {0}:
        nm = names[c]
        if nm.startswith(('vertebrae_', 'rib_')):
            other = g[(a == c) & (g != c) & (g > 0)]
            n += sum(int((other == o).sum()) for o in set(np.unique(other)) if names[o].split('_')[0] == nm.split('_')[0])
    return n


zs = {'abdomen': max(range(len(lab)), key=lambda z: area(z, ['kidney_left', 'kidney_right']) * (area(z, ['liver']) > 0)),
      'thorax': max(range(len(lab)), key=lambda z: area(z, ['heart', 'aorta'])),
      'level': max(range(len(lab)), key=level_confusion)}
out = dict(sid=SID, spacing=np.array(sp), names=json.dumps(names), vol_auto=preds['auto'], vol_oracle=preds['oracle'],
           vol_fed3d=fed3d, vol_gt=lab, vol_ct=ct.astype(np.int16))
for key, z in zs.items():
    hw = data.resized_hw(*lab[z].shape, sp[1:])
    image = data.sam_image(ct[z], d['windows'], hw, d.get('pixel_norm', 'imagenet')).to(dev)
    with torch.no_grad(), amp():
        emb = M.embed(sam, image[None])
        plog, coarse = M.presence(sam, emb, coarse=True)
        prob = plog.float().sigmoid().cpu().numpy()  # index k = class k + 1
        maps = torch.stack([M.to_original(coarse[k:k + 1], hw, lab[z].shape)[0] for k in range(coarse.shape[0])])
        maps = maps.float().sigmoid().cpu().numpy().astype(np.float16)
    out.update({f'{key}_z': z, f'{key}_ct': ct[z], f'{key}_gt': lab[z], f'{key}_auto': preds['auto'][z],
                f'{key}_oracle': preds['oracle'][z], f'{key}_fed3d': fed3d[z], f'{key}_prob': prob,
                f'{key}_maps': maps})
    present = sorted(set(np.unique(lab[z])) - {0})
    print(key, 'z', z, 'present', len(present), 'detected', int((prob > 0.3).sum()),
          'auto labels', len(set(np.unique(preds['auto'][z])) - {0}))


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan


# per-structure 3D Dice of this scan (auto / oracle / FedAvg-3D), for the caption and for choosing examples
rows = {}
for c in sorted(set(np.unique(lab)) - {0}):
    g = lab == c
    rows[names[c]] = [float(dice(preds['auto'] == c, g)), float(dice(preds['oracle'] == c, g)), float(dice(fed3d == c, g))]
out['dice3d'] = json.dumps(rows)
np.savez_compressed(OUT / f'xai_{SID}.npz', **out)
m = np.array(list(rows.values()))
print('scan mean Dice auto/oracle/fed3d', np.nanmean(m, 0).round(3), 'structures', len(rows))
