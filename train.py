"""Train SAM + LoRA on TotalSegmentator: centralised (default), federated FedAvg / FedProx, or local-only per site.

    python train.py --out runs/E3_dual                              # Dual-LoRA, the paper's method
    python train.py --out runs/E1_attn --set model.lora=attn        # model.lora = none | attn | mlp | dual | full
    python train.py --out runs/E4_r16 --set model.rank=16 model.alpha=16
    python train.py --out runs/S1_fedavg --mode federated           # FedAvg over sites (federated.mu>0 for FedProx)
    python train.py --out runs/S1_local --mode local                # local-only: every site trains its own model

Every model trains until the validation `train.select_metric` has not gained `train.min_delta` for `train.patience`
validations (every `train.val_every` steps), or until `train.max_steps`. The best checkpoint is kept as best.pt; the
test split is never touched here. Runs resume: state.pt (weights, optimiser, counters) is saved at every validation and
at a pause, and starting train.py again with the same --out continues from it. `train.deadline` (unix time) or
`train.max_hours` pauses a run without writing summary.json, so a time-limited session can stop cleanly.
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fedmed_lora import data
from fedmed_lora import model as M
from fedmed_lora.utils import JsonlLog, amp_dtype, env_info, load_config


def seg_loss(logits, target, w_ce, w_dice):
    """lambda_CE * BCE + lambda_Dice * soft Dice. Each box prompt is one binary task; both terms average over prompts."""
    t = target.float()
    ce = F.binary_cross_entropy_with_logits(logits, t)
    p = logits.sigmoid()
    dice = 1 - ((2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)).mean()
    return w_ce * ce + w_dice * dice, ce, dice


def fedavg(states, weights):
    """Sample-size-weighted average of every LoRA factor separately (A with A, B with B), matched by tensor name.
    This is the paper's factor-space averaging, not an average of the dense products A @ B."""
    ref = states[0]
    assert all(s.keys() == ref.keys() and all(s[k].shape == ref[k].shape for k in ref) for s in states), 'unaligned'
    w = [x / sum(weights) for x in weights]
    return {k: sum(wi * s[k] for wi, s in zip(w, states)) for k in ref}


class Trainer:
    """One model with its optimiser and early-stopping counters, all saved to and restored from state.pt."""

    def __init__(self, cfg, out, num_classes, log=None, tag=None):
        self.cfg, self.out, self.ncls, self.tag = cfg, Path(out), num_classes, tag or {}
        self.out.mkdir(parents=True, exist_ok=True)
        t = cfg['train']
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sam, hits = M.build_model(cfg['model'])
        self.sam.to(self.dev)
        self.dtype = amp_dtype(t['amp'])
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.dtype == torch.float16)
        self.params = [p for p in self.sam.parameters() if p.requires_grad]
        self.opt = self.optimizer() if self.params else None
        self.log = JsonlLog(log or self.out / 'log.jsonl')
        self.step, self.best, self.ref, self.bad, self.resumes, self.hours0 = 0, -1.0, -math.inf, 0, 0, 0.0
        self.t0, self.paused = time.time(), False
        self.deadline = min(float(t.get('deadline') or math.inf),  # float(): YAML reads 1e-9 as a string
                            self.t0 + 3600 * float(t['max_hours']) if t.get('max_hours') else math.inf)
        total, trainable = M.param_counts(self.sam)
        self.info = dict(adapted_modules=hits, n_adapted=len(hits), total_params=total, trainable_params=trainable,
                         amp=str(self.dtype), env=env_info())
        (self.out / 'model_info.json').write_text(json.dumps(self.info, indent=1), encoding='utf-8')
        print(f'{len(hits)} adapted modules; trainable {trainable:,} of {total:,} parameters; amp {self.dtype}', flush=True)

    @property
    def hours(self):
        return self.hours0 + (time.time() - self.t0) / 3600

    def write(self, **rec):
        self.log(**self.tag, **rec)

    def amp(self):
        return torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dtype is not None)

    def stream(self, items, seed):
        nw = self.cfg['train']['num_workers']
        ds = data.TrainStream(items, self.cfg['data'], self.cfg['prompt'], seed)
        return iter(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=nw, persistent_workers=nw > 0))

    def optimizer(self):
        t = self.cfg['train']
        return torch.optim.AdamW(self.params, lr=t['lr'], weight_decay=t['weight_decay'])

    def train_steps(self, stream, n, opt, prox=None):
        """n optimiser steps, or fewer when the deadline passes (then self.paused is set)."""
        t = self.cfg['train']
        self.sam.train()
        for _ in range(n):
            if time.time() > self.deadline:
                self.paused = True
                return
            s = next(stream)
            with self.amp():
                emb = M.embed(self.sam, s['image'][None].to(self.dev))
                logits = M.decode(self.sam, emb, s['boxes'].to(self.dev))
            logits = M.to_original(logits, s['hw'], s['orig'])
            loss, ce, dice = seg_loss(logits, s['masks'].to(self.dev), t['lambda_ce'], t['lambda_dice'])
            if prox is not None:  # FedProx: + mu/2 * ||w - w_global||^2
                loss = loss + prox[0] / 2 * sum(((p - g) ** 2).sum() for p, g in zip(self.params, prox[1]))
            opt.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self.params, t['grad_clip'])
            self.scaler.step(opt)
            self.scaler.update()
            self.step += 1
            if self.step % t['log_every'] == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30 if self.dev.type == 'cuda' else 0.0
                self.write(step=self.step, loss=loss.item(), ce=ce.item(), dice_loss=dice.item(),
                           prompts=len(s['classes']), lr=opt.param_groups[0]['lr'], peak_gpu_gb=round(mem, 2),
                           hours=round(self.hours, 3))

    @torch.no_grad()
    def validate(self, cache):
        """Mean Dice over (slice, structure) pairs with oracle boxes; also the macro mean over structures."""
        self.sam.eval()
        dsum, cnt = np.zeros(self.ncls + 1), np.zeros(self.ncls + 1)
        for i, (hu, lab, sp) in enumerate(cache):
            rng = np.random.default_rng([self.cfg['train']['seed'], i])  # same prompts at every validation
            s = data.make_sample(hu, lab, sp, self.cfg['data'], self.cfg['prompt'], rng, train=False)
            with self.amp():
                logits = M.predict(self.sam, s['image'].to(self.dev), s['boxes'].to(self.dev), s['hw'], s['orig'])
            pred, gt = logits > 0, s['masks'].to(self.dev)
            dice = 2 * (pred & gt).sum((1, 2)).float() / (pred.sum((1, 2)) + gt.sum((1, 2))).float()
            np.add.at(dsum, s['classes'].numpy(), dice.cpu().numpy())
            np.add.at(cnt, s['classes'].numpy(), 1)
        seen = cnt > 0
        return dict(dice_pairs=float(dsum.sum() / cnt.sum()), dice_macro=float((dsum[seen] / cnt[seen]).mean()),
                    per_class={int(c): round(float(dsum[c] / cnt[c]), 4) for c in np.flatnonzero(seen)})

    def select(self, val, **extra):
        """Keep best.pt by the predeclared metric; return True when patience has run out. A validation only counts
        as progress when it beats the last reference point by min_delta, so slow gains still add up."""
        t = self.cfg['train']
        score = val[t['select_metric']]
        if score > self.best:
            self.best = score
            torch.save(M.trainable_state(self.sam), self.out / 'best.pt')
        if score > self.ref + t['min_delta']:
            self.ref, self.bad = score, 0
        else:
            self.bad += 1
        self.write(step=self.step, val_dice_pairs=val['dice_pairs'], val_dice_macro=val['dice_macro'], best=self.best,
                   no_gain=self.bad, val_per_class=val['per_class'], hours=round(self.hours, 3), **extra)
        print(f'step {self.step}: val dice pairs {val["dice_pairs"]:.4f}, macro {val["dice_macro"]:.4f} '
              f'(best {self.best:.4f}, no gain {self.bad}/{t["patience"]})', flush=True)
        return self.bad >= t['patience']

    def save_state(self, path, **extra):
        s = dict(trainable=M.trainable_state(self.sam), opt=self.opt.state_dict() if self.opt else None,
                 scaler=self.scaler.state_dict(), step=self.step, best=self.best, ref=self.ref, bad=self.bad,
                 resumes=self.resumes, hours=self.hours, rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if self.dev.type == 'cuda' else None, **extra)
        tmp = Path(f'{path}.tmp')
        torch.save(s, tmp)
        os.replace(tmp, path)  # atomic: a session killed mid-write keeps the previous state

    def restore(self, path):
        """Load state.pt if it exists; returns it (for extra fields) or None."""
        if not Path(path).exists():
            return None
        s = torch.load(path, map_location='cpu', weights_only=False)
        M.load_trainable(self.sam, s['trainable'])
        if self.opt and s['opt']:
            self.opt.load_state_dict(s['opt'])
        self.scaler.load_state_dict(s['scaler'])
        self.step, self.best, self.ref, self.bad, self.hours0 = s['step'], s['best'], s['ref'], s['bad'], s['hours']
        self.resumes = s['resumes'] + 1
        torch.set_rng_state(s['rng'])
        if s['cuda_rng'] is not None and self.dev.type == 'cuda':
            torch.cuda.set_rng_state(s['cuda_rng'])
        print(f'resumed from {path} at step {self.step} (best {self.best:.4f}, resume {self.resumes})', flush=True)
        return s


def run_central(tr, items, cache):
    """Train to early stopping or max_steps. Returns False when paused at the deadline (state saved), else True."""
    t, state = tr.cfg['train'], tr.out / 'state.pt'
    if not tr.params:  # E0 frozen SAM: nothing to train, one validation for the record
        tr.select(tr.validate(cache))
        return True
    tr.restore(state)
    stream = tr.stream(items, t['seed'] + 1000 * tr.resumes)  # fresh sample order after a resume
    while tr.step < t['max_steps'] and tr.bad < t['patience']:
        tr.train_steps(stream, min(t['val_every'] - tr.step % t['val_every'], t['max_steps'] - tr.step), tr.opt)
        if tr.paused:
            tr.save_state(state)
            return False
        tr.select(tr.validate(cache))
        tr.save_state(state)
    return True


def assign_sites(subjects, key, num_clients, min_test, seed):
    """Site of every usable subject: its meta.csv `key` value, with values that have fewer than `min_test` test
    patients merged into "other"; a seeded random partition into `num_clients` sites if the column is unusable."""
    ids = sorted(i for i, r in subjects.items() if r['split'] in ('train', 'val', 'test'))
    vals = {i: subjects[i].get(f'meta_{key}', '') or 'unknown' for i in ids}
    if key and len(set(vals.values())) > 1:
        n_test = Counter(vals[i] for i in ids if subjects[i]['split'] == 'test')
        site = {i: v if n_test[v] >= min_test else 'other' for i, v in vals.items()}
        note = f'one site per meta.csv `{key}` value; values with < {min_test} test patients merged into "other"'
    else:
        order = np.random.default_rng(seed).permutation(len(ids))
        site = {ids[j]: f'site{k % num_clients}' for k, j in enumerate(order)}
        note = f'seeded random partition into {num_clients} sites (no usable `{key}` column)'
    return site, note


def site_file(site):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', site) + '.pt'


def run_fedavg(tr, ids, items, site, weights, cache):
    """FedAvg / FedProx rounds: every site trains federated.local_steps from the global model, then the factors are
    averaged. Validation of the global model every train.val_every steps (summed over sites), early stopping as
    centralised. state.pt is saved after every round; a pause discards the unfinished round."""
    f, t, state = tr.cfg['federated'], tr.cfg['train'], tr.out / 'state.pt'
    sites = sorted(weights)
    s = tr.restore(state)
    rnd = s['round'] if s else 0
    g = M.trainable_state(tr.sam)
    streams = {c: tr.stream([it for i, it in zip(ids, items) if site[i] == c], t['seed'] + k + 1000 * tr.resumes)
               for k, c in enumerate(sites)}
    payload = sum(v.numel() * v.element_size() for v in g.values())  # bytes per site per direction
    while tr.step < t['max_steps'] and tr.bad < t['patience']:
        rnd += 1
        start, states = tr.step, []
        for c in sites:
            M.load_trainable(tr.sam, g)  # every site starts the round from the global model
            prox = (f['mu'], list(g.values())) if f['mu'] > 0 else None
            tr.train_steps(streams[c], f['local_steps'], tr.optimizer(), prox)
            if tr.paused:
                return False
            states.append(M.trainable_state(tr.sam))
        g = fedavg(states, [weights[c] for c in sites])
        M.load_trainable(tr.sam, g)
        if tr.step // t['val_every'] > start // t['val_every'] or tr.step >= t['max_steps']:
            tr.select(tr.validate(cache), round=rnd, comm_mb_round=round(2 * payload * len(sites) / 1e6, 2))
        tr.save_state(state, round=rnd)
    return True


def run_local(cfg, out, ncls, ids, items, site, val):
    """Local-only: every site trains its own model from the same initialisation to early stopping on its own
    validation scans, one site after another (sites/<site>.pt). Returns False when paused at the deadline."""
    t = cfg['train']
    for c in sorted({site[i] for i in ids}):
        sub = out / 'sites_runs' / site_file(c)[:-3]
        if (sub / 'summary.json').exists():
            continue
        torch.manual_seed(t['seed'])  # same LoRA initialisation at every site
        tr = Trainer(cfg, sub, ncls, log=out / 'log.jsonl', tag={'site': c})
        mine = [it for i, it in val.items() if site.get(i) == c] or list(val.values())  # no val scans: use all
        print(f'site {c}: {sum(site[i] == c for i in ids)} training scans, {len(mine)} validation scans', flush=True)
        done = run_central(tr, [it for i, it in zip(ids, items) if site[i] == c],
                           data.load_val_slices(mine, t['val_slices'], t['val_slices_per_volume'], t['seed']))
        if not done:
            return False
        shutil.copy(sub / 'best.pt', out / 'sites' / site_file(c))
        (sub / 'summary.json').write_text(json.dumps(dict(site=c, steps=tr.step, best_val=tr.best, hours=round(tr.hours, 3),
                                                         resumes=tr.resumes, trainable_params=tr.info['trainable_params'])),
                                          encoding='utf-8')
        del tr
        torch.cuda.empty_cache()
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', nargs='+', default=['configs/default.yaml'])
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', choices=['central', 'federated', 'local'], default='central')
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists():
        print(f'{out} already finished; nothing to do', flush=True)
        return
    (out / 'config.json').write_text(json.dumps(dict(cfg, mode=a.mode), indent=1), encoding='utf-8')
    d, t = cfg['data'], cfg['train']
    torch.manual_seed(t['seed'])
    prep = Path(d['prepared'])
    ncls = len(json.loads((prep / 'classes.json').read_text(encoding='utf-8'))) - 1
    with open(prep / 'subjects.csv', encoding='utf-8') as fh:
        subjects = {r['id']: r for r in csv.DictReader(fh)}
    ids, items = data.split_items(d['root'], prep, 'train')
    if d.get('max_train_subjects'):  # quick runs only
        keep = sorted(np.random.default_rng(t['seed']).permutation(len(ids))[:d['max_train_subjects']])
        ids, items = [ids[k] for k in keep], [items[k] for k in keep]
    val_ids, val_items = data.split_items(d['root'], prep, 'val')
    print(f'{len(ids)} training subjects, {len(val_ids)} validation subjects', flush=True)
    load_val = lambda its: data.load_val_slices(its, t['val_slices'], t['val_slices_per_volume'], t['seed'])
    if a.mode == 'central':
        tr = Trainer(cfg, out, ncls)
        done = run_central(tr, items, load_val(val_items))
        trainers = [tr]
    else:
        f = cfg['federated']
        site, note = assign_sites(subjects, f['client_key'], f['num_clients'], f['min_test'], t['seed'])
        n = Counter()
        for i in ids:
            n[site[i]] += int(subjects[i]['labelled_slices'])  # FedAvg weights: labelled slices per site
        (out / 'sites').mkdir(exist_ok=True)
        (out / 'sites.json').write_text(json.dumps(dict(note=note, key=f['client_key'], aggregate=a.mode == 'federated',
                                                        local_steps=f['local_steps'] if a.mode == 'federated' else None,
                                                        samples=dict(n), files={c: site_file(c) for c in sorted(n)},
                                                        site_of=site), indent=1), encoding='utf-8')
        print(f'{len(n)} sites ({note}); labelled slices {dict(n)}', flush=True)
        if a.mode == 'federated':
            tr = Trainer(cfg, out, ncls)
            done = run_fedavg(tr, ids, items, site, dict(n), load_val(val_items))
            trainers = [tr]
        else:
            done = run_local(cfg, out, ncls, ids, items, site, dict(zip(val_ids, val_items)))
            trainers = []
    if not done:
        print(f'paused at the deadline; run train.py again with --out {out} to continue', flush=True)
        return
    mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    if trainers:
        tr = trainers[0]
        if tr.params:
            torch.save(M.trainable_state(tr.sam), out / 'last.pt')
        summary = dict(steps=tr.step, best_val=tr.best, hours=round(tr.hours, 3), resumes=tr.resumes,
                       stopped='no training' if not tr.params else 'early' if tr.bad >= t['patience'] else 'max_steps',
                       trainable_params=tr.info['trainable_params'])
    else:  # local-only: one model per site
        per = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((out / 'sites_runs').glob('*/summary.json'))]
        summary = dict(steps=sum(s['steps'] for s in per), best_val=float(np.mean([s['best_val'] for s in per])),
                       hours=round(sum(s['hours'] for s in per), 3), resumes=max(s['resumes'] for s in per),
                       trainable_params=per[0]['trainable_params'], per_site={s['site']: s for s in per})
    summary.update(select_metric=t['select_metric'], peak_gpu_gb=round(mem, 2), lora=cfg['model']['lora'],
                   rank=cfg['model']['rank'], mode=a.mode)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(summary, flush=True)


if __name__ == '__main__':
    main()
