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
import copy
import csv
import fnmatch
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
import yaml

from fedmed_lora import data
from fedmed_lora import model as M
from fedmed_lora.utils import JsonlLog, amp_dtype, env_info, load_config


def seg_loss(logits, target, w_ce, w_dice, weights=None):
    """lambda_CE * BCE + lambda_Dice * soft Dice. Each box prompt is one binary task; both terms average over prompts.
    Targets may be soft (distillation). weights: one weight per prompt (annotation-frequency reweighting)."""
    t = target.float()
    p = logits.sigmoid()
    if weights is None:  # the original expressions, bit for bit: Phase 1 runs resume with this code
        ce = F.binary_cross_entropy_with_logits(logits, t)
        dice = 1 - ((2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)).mean()
    else:
        ce = (weights * F.binary_cross_entropy_with_logits(logits, t, reduction='none').mean((1, 2))).mean()
        dice = (weights * (1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1))).mean()
    return w_ce * ce + w_dice * dice, ce, dice


def pool_sums(sums):
    """One validation score from per-site (Dice sum, count) arrays per class, as if all sites' pairs were pooled."""
    dsum, cnt = sum(s[0] for s in sums), sum(s[1] for s in sums)
    seen = cnt > 0
    return dict(dice_pairs=float(dsum.sum() / cnt.sum()), dice_macro=float((dsum[seen] / cnt[seen]).mean()),
                per_class={int(c): round(float(dsum[c] / cnt[c]), 4) for c in np.flatnonzero(seen)},
                per_site=[round(float(s[0].sum() / max(s[1].sum(), 1)), 4) for s in sums])


def annotation_weights(label_sets, samples, ncls):
    """Loss weight per class id (0..ncls) that makes federated training with partial labels an unbiased estimate of
    training with every label: class c's loss is scaled by 1 / pi_c, pi_c = share of the training data (labelled
    slices) whose site annotates c. Sum over sites k of p_k * sum_{c in L_k} w_c * grad E_k[l_c] = sum_c grad E[l_c] when
    a class's expected gradient is the same at every site that annotates it (the assumption to state in the paper).
    Normalised so the mean weight over annotated (class, data) pairs is 1; classes annotated nowhere get 0."""
    total = sum(samples.values())
    pi = np.zeros(ncls + 1)
    for site, labels in label_sets.items():
        pi[sorted(labels)] += samples.get(site, 0) / total
    w = np.where(pi > 0, 1 / np.maximum(pi, 1e-12), 0.0)
    return torch.tensor(w * pi.sum() / (pi > 0).sum(), dtype=torch.float32)


def label_aware_rows(rows, old, label_sets, sites, weights):
    """Class tokens averaged per class over the sites that annotate it (weighted by their samples): a site without
    a class never trained its token, so averaging it in would shrink the update of every class by the share of sites
    that lack it. Classes annotated nowhere keep their previous token."""
    out = old.clone()
    for c in range(1, old.shape[0]):
        k = [i for i, s in enumerate(sites) if c in label_sets[s]]
        if k:
            w = torch.tensor([weights[i] for i in k], dtype=old.dtype, device=old.device)
            out[c] = (w[:, None] * torch.stack([rows[i][c] for i in k])).sum(0) / w.sum()
    return out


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
        self.class_w, self.teacher = None, None  # partial labels: annotation weights; distillation teacher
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

    def stream(self, items, seed, allowed=None):
        nw = self.cfg['train']['num_workers']
        ds = data.TrainStream(items, self.cfg['data'], self.cfg['prompt'], seed, allowed)
        return iter(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=nw, persistent_workers=nw > 0))

    def set_teacher(self, state):
        """The round's global model, frozen, for distillation on the classes a site does not annotate."""
        if self.teacher is None:
            self.teacher = copy.deepcopy(self.sam).eval()
        M.load_trainable(self.teacher, state)

    def distill_loss(self, image, emb, unannotated):
        """Prompt-space distillation: the teacher decodes up to federated.distill_pool of the classes this site does not
        annotate from their class tokens alone; the student matches its soft 256x256 masks for at most
        federated.distill_max classes the teacher finds on the slice and as many it finds absent. One extra encoder pass
        (the teacher's) per step, and no per-class teacher models."""
        f = self.cfg['federated']
        pool = torch.tensor(unannotated, device=self.dev)
        pool = pool[torch.randperm(len(pool), device=self.dev)[:f.get('distill_pool', 48)]]
        nan = torch.full((len(pool), 4), float('nan'), device=self.dev)
        with torch.no_grad(), self.amp():
            temb = M.embed(self.teacher, image[None].to(self.dev))
            prob = torch.cat([M.decode(self.teacher, temb, b, c) for b, c in zip(nan.split(32), pool.split(32))])
            prob = prob.float().sigmoid()
        present = (prob > 0.5).sum((1, 2)) >= f.get('distill_min_px', 16)
        pick = torch.cat([idx[torch.randperm(len(idx), device=self.dev)[:f.get('distill_max', 4)]]
                          for idx in (present.nonzero().flatten(), (~present).nonzero().flatten())])
        if not len(pick):
            return None
        with self.amp():
            student = M.decode(self.sam, emb, nan[pick], pool[pick])
        return seg_loss(student.float(), prob[pick], 1.0, 1.0)[0]

    def optimizer(self):
        t = self.cfg['train']
        return torch.optim.AdamW(self.params, lr=t['lr'], weight_decay=t['weight_decay'])

    def train_steps(self, stream, n, opt, prox=None, unannotated=None, distill=0.0):
        """n optimiser steps, or fewer when the deadline passes (then self.paused is set). unannotated + distill: the
        classes this site does not annotate, distilled from self.teacher with that weight."""
        t = self.cfg['train']
        self.sam.train()
        for _ in range(n):
            if time.time() > self.deadline:
                self.paused = True
                return
            s = next(stream)
            with self.amp():
                emb = M.embed(self.sam, s['image'][None].to(self.dev))
                logits = M.decode(self.sam, emb, s['boxes'].to(self.dev), s['classes'].to(self.dev))
            logits = M.to_original(logits, s['hw'], s['orig'])
            w = self.class_w[s['classes']].to(self.dev) if self.class_w is not None else None
            loss, ce, dice = seg_loss(logits, s['masks'].to(self.dev), t['lambda_ce'], t['lambda_dice'], w)
            if distill and unannotated:
                kd = self.distill_loss(s['image'], emb, unannotated)
                if kd is not None:
                    loss = loss + distill * kd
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
    def validate(self, cache, allowed=None, parts=None):
        """Mean Dice over (slice, structure) pairs with oracle boxes; also the macro mean over structures. allowed: only
        these classes count (a site validates what it annotates). parts: [(cache, allowed)] pooled into one score, as
        every site validates its own scans on its own labels."""
        if parts is not None:
            return pool_sums([self.validate(c, a, None)['_sums'] for c, a in parts if c])
        self.sam.eval()
        dsum, cnt = np.zeros(self.ncls + 1), np.zeros(self.ncls + 1)
        for i, (hu, lab, sp) in enumerate(cache):
            rng = np.random.default_rng([self.cfg['train']['seed'], i])  # same prompts at every validation
            s = data.make_sample(hu, lab, sp, self.cfg['data'], self.cfg['prompt'], rng, train=False, allowed=allowed)
            if s is None:
                continue
            with self.amp():
                logits = M.predict(self.sam, s['image'].to(self.dev), s['boxes'].to(self.dev), s['hw'], s['orig'],
                                   classes=s['classes'].to(self.dev))
            pred, gt = logits > 0, s['masks'].to(self.dev)
            dice = 2 * (pred & gt).sum((1, 2)).float() / (pred.sum((1, 2)) + gt.sum((1, 2))).float()
            np.add.at(dsum, s['classes'].numpy(), dice.cpu().numpy())
            np.add.at(cnt, s['classes'].numpy(), 1)
        seen = cnt > 0
        return dict(dice_pairs=float(dsum.sum() / cnt.sum()), dice_macro=float((dsum[seen] / cnt[seen]).mean()),
                    per_class={int(c): round(float(dsum[c] / cnt[c]), 4) for c in np.flatnonzero(seen)}, _sums=(dsum, cnt))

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


def run_central(tr, items, cache, allowed=None, parts=None):
    """Train to early stopping or max_steps. Returns False when paused at the deadline (state saved), else True.
    allowed: annotated classes (one set, or one per item); parts: per-site validation (see Trainer.validate)."""
    t, state = tr.cfg['train'], tr.out / 'state.pt'
    val = lambda: tr.validate(cache, None if isinstance(allowed, list) else allowed, parts)
    if not tr.params:  # E0 frozen SAM: nothing to train, one validation for the record
        tr.select(val())
        return True
    tr.restore(state)
    stream = tr.stream(items, t['seed'] + 1000 * tr.resumes, allowed)  # fresh sample order after a resume
    while tr.step < t['max_steps'] and tr.bad < t['patience']:
        tr.train_steps(stream, min(t['val_every'] - tr.step % t['val_every'], t['max_steps'] - tr.step), tr.opt)
        if tr.paused:
            tr.save_state(state)
            return False
        tr.select(val())
        tr.save_state(state)
    return True


def resolve_label_sets(spec, sites, names):
    """{site: set of class ids} from federated.label_sets: a mapping, or a YAML file holding one, of site -> class-name
    patterns (fnmatch: 'rib_*'; '*' = everything; '@group' = a list under the file's `groups:`). With `sites:` in the
    file, that key holds the mapping; `groups:` may also name a YAML file of groups, relative to the label-set file.
    Every site must be listed, and each must annotate at least one class."""
    here = Path('.')
    if isinstance(spec, str):
        here = Path(spec).parent
        spec = yaml.safe_load(Path(spec).read_text(encoding='utf-8'))
    groups, sites_spec = spec.get('groups', {}), spec.get('sites', spec)
    if isinstance(groups, str):
        groups = yaml.safe_load((here / groups).read_text(encoding='utf-8'))
    missing = [s for s in sites if s not in sites_spec]
    assert not missing, f'label_sets lists no labels for sites {missing}'
    expand = lambda pats: [q for p in pats for q in (expand(groups[p[1:]]) if p.startswith('@') else [p])]
    out = {}
    for s in sites:
        pats = expand(sites_spec[s])
        out[s] = {i for i, n in enumerate(names) if i and any(fnmatch.fnmatchcase(n, p) for p in pats)}
        assert out[s], f'site {s}: no class matches {pats}'
    return out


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


def run_fedavg(tr, ids, items, site, weights, cache, label_sets=None, parts=None):
    """FedAvg / FedProx rounds: every site trains federated.local_steps from the global model, then the factors are
    averaged. Validation of the global model every train.val_every steps (summed over sites), early stopping as
    centralised. state.pt is saved after every round; a pause discards the unfinished round.
    With label_sets (partial labels), each site trains only on the classes it annotates and validates on them (parts);
    federated.aggregate = label_aware averages each class token over the sites that annotate that class,
    federated.reweight scales each class's loss by 1 / its annotated share, and federated.distill > 0 adds
    prompt-space distillation of the unannotated classes from the round's global model (from round distill_after + 1).
    federated.local: parameter-name patterns kept at each site and never averaged (FedSA-LoRA, IAT): each site then has
    its own model, validated on its own scans (parts) and saved as sites/<site>.pt at the best validation."""
    f, t, state = tr.cfg['federated'], tr.cfg['train'], tr.out / 'state.pt'
    sites = sorted(weights)
    s = tr.restore(state)
    rnd = s['round'] if s else 0
    g = M.trainable_state(tr.sam)
    own = [n for n in g if any(fnmatch.fnmatchcase(n, p) for p in f.get('local') or [])]
    mine = (s or {}).get('local') or {c: {n: g[n].clone() for n in own} for c in sites}
    allowed = {c: (label_sets or {}).get(c) for c in sites}
    streams = {c: tr.stream([it for i, it in zip(ids, items) if site[i] == c], t['seed'] + k + 1000 * tr.resumes,
                            allowed[c]) for k, c in enumerate(sites)}
    payload = sum(v.numel() * v.element_size() for n, v in g.items() if n not in own)  # bytes per site per direction
    label_aware = bool(label_sets) and f.get('aggregate', 'fedavg') == 'label_aware' and 'class_tokens' in g
    if label_sets and f.get('reweight'):
        tr.class_w = annotation_weights(label_sets, weights, tr.ncls)
    distill = f.get('distill', 0.0) if label_sets else 0.0
    every = set(range(1, tr.ncls + 1))
    while tr.step < t['max_steps'] and tr.bad < t['patience']:
        rnd += 1
        start, states = tr.step, []
        teach = distill > 0 and rnd > f.get('distill_after', 1)  # from round 2: the tokens have been trained once
        if teach:
            tr.set_teacher(g)
        for c in sites:
            begin = {n: mine[c].get(n, v) for n, v in g.items()}  # the global model, with this site's own parameters
            M.load_trainable(tr.sam, begin)
            prox = (f['mu'], list(begin.values())) if f['mu'] > 0 else None
            todo = sorted(every - allowed[c]) if teach and allowed[c] is not None else None
            tr.train_steps(streams[c], f['local_steps'], tr.optimizer(), prox, todo, distill if teach else 0.0)
            if tr.paused:
                return False
            states.append(M.trainable_state(tr.sam))
            mine[c] = {n: states[-1][n] for n in own}
        old, g = g, fedavg(states, [weights[c] for c in sites])
        if label_aware:
            g['class_tokens'] = label_aware_rows([x['class_tokens'] for x in states], old['class_tokens'], label_sets,
                                                 sites, [weights[c] for c in sites])
        M.load_trainable(tr.sam, g)
        if tr.step // t['val_every'] > start // t['val_every'] or tr.step >= t['max_steps']:
            if own:  # personalised: every site's own model on its own scans
                done = []
                for c, (v, a) in zip(sites, parts):
                    if v:
                        M.load_trainable(tr.sam, {n: mine[c].get(n, x) for n, x in g.items()})
                        done.append((c, tr.validate(v, a)['_sums']))
                val, scored = pool_sums([x for _, x in done]), [c for c, _ in done]
                M.load_trainable(tr.sam, g)
            else:
                val = tr.validate(cache, parts=parts)
                scored = [c for c, (v, _) in zip(sites, parts) if v] if parts else []
            extra = dict(val_per_site=dict(zip(scored, val['per_site']))) if parts else {}
            before = tr.best
            tr.select(val, round=rnd, comm_mb_round=round(2 * payload * len(sites) / 1e6, 2), **extra)
            if own and tr.best > before:
                for c in sites:
                    torch.save({n: mine[c].get(n, x) for n, x in g.items()}, tr.out / 'sites' / site_file(c))
        tr.save_state(state, round=rnd, local=mine)
    return True


def run_local(cfg, out, ncls, ids, items, site, val, label_sets=None):
    """Local-only: every site trains its own model from the same initialisation to early stopping on its own
    validation scans, one site after another (sites/<site>.pt). Returns False when paused at the deadline.
    label_sets: each site trains and validates on the classes it annotates only."""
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
                           data.load_val_slices(mine, t['val_slices'], t['val_slices_per_volume'], t['seed']),
                           (label_sets or {}).get(c))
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
    classes = json.loads((prep / 'classes.json').read_text(encoding='utf-8'))
    ncls = len(classes) - 1
    names = [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]  # names[class id]
    with open(prep / 'subjects.csv', encoding='utf-8') as fh:
        subjects = {r['id']: r for r in csv.DictReader(fh)}
    ids, items = data.split_items(d['root'], prep, 'train')
    if d.get('max_train_subjects'):  # quick runs only
        keep = sorted(np.random.default_rng(t['seed']).permutation(len(ids))[:d['max_train_subjects']])
        ids, items = [ids[k] for k in keep], [items[k] for k in keep]
    val_ids, val_items = data.split_items(d['root'], prep, 'val')
    print(f'{len(ids)} training subjects, {len(val_ids)} validation subjects', flush=True)
    load_val = lambda its: data.load_val_slices(its, t['val_slices'], t['val_slices_per_volume'], t['seed'])
    f = cfg['federated']
    cfg['prompt']['num_classes'] = ncls  # for the naive partial-label baseline (prompt.absent_per_slice)
    label_sets, parts = None, None
    if f.get('label_sets') or (a.mode == 'federated' and f.get('local')):  # partial labels, or personalised models
        site, note = assign_sites(subjects, f['client_key'], f['num_clients'], f['min_test'], t['seed'])
        sites_all = sorted({site[i] for i in ids})
        if f.get('label_sets'):  # every site annotates only its own subset of the classes
            label_sets = resolve_label_sets(f['label_sets'], sites_all, names)
            print('annotated classes per site:', {c: len(v) for c, v in label_sets.items()}, flush=True)
        parts = [(load_val([it for i, it in zip(val_ids, val_items) if site.get(i) == c]), (label_sets or {}).get(c))
                 for c in sites_all]
    if a.mode == 'central':
        tr = Trainer(cfg, out, ncls)
        if label_sets:  # pooled data, each scan with its own site's labels: the centralised reference
            done = run_central(tr, items, None, [label_sets[site[i]] for i in ids], parts)
        else:
            done = run_central(tr, items, load_val(val_items))
        trainers = [tr]
    else:
        site, note = assign_sites(subjects, f['client_key'], f['num_clients'], f['min_test'], t['seed'])
        n = Counter()
        for i in ids:
            n[site[i]] += int(subjects[i]['labelled_slices'])  # FedAvg weights: labelled slices per site
        (out / 'sites').mkdir(exist_ok=True)
        (out / 'sites.json').write_text(json.dumps(dict(note=note, key=f['client_key'], aggregate=a.mode == 'federated',
                                                        local_steps=f['local_steps'] if a.mode == 'federated' else None,
                                                        samples=dict(n), files={c: site_file(c) for c in sorted(n)},
                                                        site_of=site, personal=a.mode == 'federated' and bool(f.get('local')),
                                                        **({'label_sets': {c: sorted(v) for c, v in label_sets.items()}}
                                                           if label_sets else {})), indent=1),
                                          encoding='utf-8')
        print(f'{len(n)} sites ({note}); labelled slices {dict(n)}', flush=True)
        if a.mode == 'federated':
            tr = Trainer(cfg, out, ncls)
            done = run_fedavg(tr, ids, items, site, dict(n), None if parts else load_val(val_items), label_sets, parts)
            trainers = [tr]
        else:
            done = run_local(cfg, out, ncls, ids, items, site, dict(zip(val_ids, val_items)), label_sets)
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
