"""Gradient alignment between sites, the assumption of the paper's Proposition 2 (every site that annotates a structure
has the same expected gradient for it). For each structure annotated at two or more sites: at each such site, the
gradient of that structure's loss (Dice + CE of its mask on a tight-box prompt, as in training) with respect to all
trainable (shared) parameters, on N training slices containing it, averaged in two halves of N/2 slices.

Per site pair: cross = mean cosine between the two sites' half-means (4 pairs), within = cosine between one site's two
half-means, alignment = cross / sqrt(within_a * within_b): the cross-site cosine corrected for gradient noise (both
cosines use N/2 slices), about 1 when the sites share the expected gradient, lower when it is site-specific.

    python phase2_grad.py collect --run results/phase1/SB_fedavg_s0/run --out results/phase2_grad --set data.root=... data.prepared=...
    python phase2_grad.py report results/phase2_grad      # S-A vs S-B: alignment per structure, CIs, Mann-Whitney
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from fedmed_lora import data
from fedmed_lora import model as M
from fedmed_lora.utils import apply_overrides
from train import assign_sites, resolve_label_sets, seg_loss


def cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-30))


def align(halves):
    """halves: {site: (h1, h2)} half-mean gradients of one structure -> one row per site pair (see the module doc)."""
    w = {s: cos(*h) for s, h in halves.items()}
    rows, sites = [], sorted(halves)
    for i, a in enumerate(sites):
        for b in sites[i + 1:]:
            cross = float(np.mean([cos(x, y) for x in halves[a] for y in halves[b]]))
            full = cos(halves[a][0] + halves[a][1], halves[b][0] + halves[b][1])
            al = cross / np.sqrt(w[a] * w[b]) if w[a] > 0 and w[b] > 0 else float('nan')
            rows.append(dict(site_a=a, site_b=b, within_a=w[a], within_b=w[b], cross=cross, alignment=al, cos_full=full))
    return rows


def collect(a):
    run = Path(a.run)
    cfg = apply_overrides(json.loads((run / 'config.json').read_text(encoding='utf-8')), a.set)
    d, p, f = cfg['data'], cfg['prompt'], cfg['federated']
    prep = Path(d['prepared'])
    classes = json.loads((prep / 'classes.json').read_text(encoding='utf-8'))
    names = [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]
    with open(prep / 'subjects.csv', encoding='utf-8') as fh:
        subjects = {r['id']: r for r in csv.DictReader(fh)}
    site_of = assign_sites(subjects, f['client_key'], f['num_clients'], f['min_test'], cfg['train']['seed'])[0]
    ids, items = data.split_items(d['root'], prep, 'train')
    sites = sorted({site_of[i] for i in ids})
    sets = resolve_label_sets(f['label_sets'], sites, names)
    shared = {c: [s for s in sites if c in sets[s]] for c in range(1, len(names))}
    shared = {c: ss for c, ss in shared.items() if len(ss) > 1}
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sam, _ = M.build_model(dict(cfg['model'], grad_checkpointing=False))
    M.load_trainable(sam, torch.load(run / a.ckpt, map_location='cpu'))
    sam.to(dev).eval()
    params = [q for q in sam.parameters() if q.requires_grad]
    rng = np.random.default_rng(a.seed)
    halves, count = {}, {}
    for site in sites:
        want = [c for c, ss in shared.items() if site in ss]
        pool = [items[j] for j in rng.permutation([k for k, i in enumerate(ids) if site_of[i] == site])[:a.volumes]]
        cand = {c: [] for c in want}  # (volume, slice) with at least prompt.min_pixels_train pixels of the structure
        vols = []
        for v, (ct_path, lab_path) in enumerate(pool):
            ct, img = data.read_lps(ct_path)
            lab = data.read_lps(lab_path)[0]
            vols.append((ct, lab, data.spacing_zyx(img)[1:]))
            n = np.stack([np.bincount(lab[z].ravel(), minlength=len(names)) for z in range(len(lab))])
            for c in want:
                cand[c] += [(v, z) for z in np.flatnonzero(n[:, c] >= p['min_pixels_train'])]
        print(f'{site}: {len(pool)} volumes, {len(want)} shared structures', flush=True)
        for c in want:
            picks = [cand[c][k] for k in rng.permutation(len(cand[c]))[:a.slices]]
            if len(picks) < 4:
                continue
            acc = [torch.zeros(sum(q.numel() for q in params)) for _ in range(2)]
            used = [0, 0]
            for k, (v, z) in enumerate(picks):
                ct, lab, sp = vols[v]
                s = data.make_sample(ct[z], lab[z], sp, d, p, rng, train=False, allowed={c})
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                    emb = M.embed(sam, s['image'][None].to(dev))
                    logits = M.decode(sam, emb, s['boxes'].to(dev), s['classes'].to(dev))
                loss = seg_loss(M.to_original(logits, s['hw'], s['orig']), s['masks'].to(dev), 1.0, 1.0)[0]
                sam.zero_grad(set_to_none=True)
                (loss * a.loss_scale).backward()  # static loss scale: fp16 gradients would underflow otherwise
                g = torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten().float() for q in params])
                if torch.isfinite(g).all():
                    acc[k % 2] += g.cpu() / a.loss_scale
                    used[k % 2] += 1
            if min(used):
                halves[(c, site)] = (acc[0] / used[0], acc[1] / used[1])
                count[(c, site)] = sum(used)
        del vols
    rows = []
    for c, ss in shared.items():
        h = {s: halves[(c, s)] for s in ss if (c, s) in halves}
        for r in align(h) if len(h) > 1 else []:
            rows.append(dict(run=run.parent.name, class_id=c, structure=names[c], n_a=count[(c, r['site_a'])],
                             n_b=count[(c, r['site_b'])], **r))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f'grad_{run.parent.name}.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} site pairs over {len({r["class_id"] for r in rows})} structures -> {out}', flush=True)


def report(a):
    import pandas as pd
    from scipy.stats import mannwhitneyu
    from fedmed_lora.metrics import bootstrap_ci
    t = pd.concat([pd.read_csv(f) for f in sorted(Path(a.dir).glob('grad_*.csv'))])
    noisy = t[['within_a', 'within_b']].min(axis=1) < 0.1  # half-means barely agree: the correction would divide by ~0
    print(f'{int(noisy.sum())} of {len(t)} site pairs left out (within-site cosine < 0.1)')
    t.loc[noisy, 'alignment'] = np.nan
    t['scenario'] = t.run.str.split('_').str[0]
    t['arm'] = t.run.str.rsplit('_s', n=1).str[0]
    per = t.groupby(['arm', 'scenario', 'structure'])[['alignment', 'cross', 'within_a', 'within_b', 'cos_full']].mean()
    rows = {}
    for arm, g in per.groupby(level='arm'):
        al = g['alignment'].dropna().to_numpy()
        lo, hi = bootstrap_ci(al)
        rows[arm] = {'structures': len(al), 'alignment median': np.median(al), 'alignment mean [95% CI]':
                     f'{al.mean():.3f} [{lo:.3f}, {hi:.3f}]', 'cross cosine': g['cross'].mean(),
                     'within-site cosine': g[['within_a', 'within_b']].mean().mean()}
    df = pd.DataFrame.from_dict(rows, orient='index')
    print(df.round(3).to_markdown())
    for a_, b_ in (('SA_fedavg', 'SB_fedavg'), ('SA_fedclasp', 'SB_fedclasp')):
        if a_ in per.index.get_level_values('arm') and b_ in per.index.get_level_values('arm'):
            x, y = per.loc[a_]['alignment'].dropna(), per.loc[b_]['alignment'].dropna()
            print(f'{a_} vs {b_}: median {x.median():.3f} vs {y.median():.3f}, Mann-Whitney p = '
                  f'{mannwhitneyu(x, y, alternative="greater").pvalue:.2g} (S-A greater)')
    out = Path(a.dir) / 'tables'
    out.mkdir(exist_ok=True)
    df.to_csv(out / 'grad_alignment.csv')
    per.to_csv(out / 'grad_alignment_per_structure.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--run', required=True, help='training output folder (config.json + best.pt)')
    c.add_argument('--ckpt', default='best.pt')
    c.add_argument('--out', required=True)
    c.add_argument('--slices', type=int, default=48, help='training slices per (structure, site), two halves')
    c.add_argument('--volumes', type=int, default=24, help='training volumes loaded per site')
    c.add_argument('--loss-scale', type=float, default=1024.0)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override run config (e.g. data paths)')
    r = sub.add_parser('report')
    r.add_argument('dir')
    a = ap.parse_args()
    collect(a) if a.cmd == 'collect' else report(a)


if __name__ == '__main__':
    sys.exit(main())
