"""Train SAM + LoRA on TotalSegmentator: centralised (default), federated FedAvg / FedProx, or local-only per site.

    python train.py --out runs/E3_dual                              # Dual-LoRA, the paper's method
    python train.py --out runs/E1_attn --set model.lora=attn        # model.lora = none | attn | mlp | dual | full
    python train.py --out runs/E4_r16 --set model.rank=16 model.alpha=16
    python train.py --out runs/S1_fedavg --mode federated           # FedAvg over sites (federated.mu>0 for FedProx)
    python train.py --out runs/S1_local --mode local                # local-only: every site trains its own model

Every model trains until the validation `train.select_metric` has not gained `train.min_delta` for `train.patience`
validations (every `train.val_every` steps), or until `train.max_steps`. The best checkpoint is kept as best.pt
(`train.keep=last`: the final model, after exactly max_steps); the test split is never touched here. Runs resume: state.pt (weights, optimiser, counters) is saved at every validation and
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


def presence_seg_loss(logits, plog, target, ptarget, w_ce, w_dice, w_presence, weights=None, class_w=None):
    """model.presence: seg_loss over the prompts whose target is not empty, plus w_presence * BCE of the presence logits
    (classes 1..N) over every class whose presence is known on the slice (ptarget 1 or 0, from data.presence_target;
    -1 = unknown: no loss). Empty targets get no mask loss: soft Dice on them is ~1 unless the whole mask is ~0, and
    with them in the mask loss a class token alone learned to predict nothing at all (15 Nov pilots). weights: per
    prompt, as in seg_loss; class_w: per class id (annotation reweighting). Returns (loss, ce, dice, presence BCE)."""
    pos, known = target.flatten(1).any(1), ptarget >= 0
    zero = logits.sum() * 0
    loss, ce, dice = (seg_loss(logits[pos], target[pos], w_ce, w_dice, None if weights is None else weights[pos])
                      if pos.any() else (zero, zero, zero))
    pres = (F.binary_cross_entropy_with_logits(plog[known].float(), ptarget[known].float(),
                                               weight=None if class_w is None else class_w[1:][known]) if known.any() else zero)
    return loss + w_presence * pres, ce, dice, pres


def locate_loss(coarse, target, ptarget, class_w=None):
    """model.locate: coarse mask logits (N, 64, 64) against each class's share of every grid cell (target, N x h x w:
    the slice's part of the grid, data.coarse_target), over the classes whose presence is known on the slice
    (ptarget >= 0): 10 x BCE over the cells (most are empty; x10 brings it to the other terms' scale) plus soft Dice
    over the classes on it. class_w: per class id (annotation reweighting)."""
    known, on = ptarget >= 0, ptarget > 0
    c, t = coarse[:, :target.shape[1], :target.shape[2]].float(), target.float()
    w = torch.ones(len(c), device=c.device) if class_w is None else class_w[1:]
    if not known.any():
        return c.sum() * 0
    bce = (w[known] * F.binary_cross_entropy_with_logits(c[known], t[known], reduction='none').mean((1, 2))).mean()
    p, g = c[on].sigmoid(), t[on]
    dice = (w[on] * (1 - (2 * (p * g).sum((1, 2)) + 1) / (p.sum((1, 2)) + g.sum((1, 2)) + 1))).mean() if on.any() else 0
    return 10 * bce + dice


class SOR:
    """IAT's subspace orthogonality regulariser (Zhao et al., ICML 2026, Eqs. 7-8) for one site's local round. Per LoRA
    layer, an r x r proxy of how the shared factor moved since the round began is kept orthogonal (squared normalised
    Frobenius inner product) to one of how the local factor drifted (an EMA, detached). Image-encoder layers share the
    output-side factor A and keep B local; mask-decoder layers the reverse, as federated.local must also say. The
    gradient reaches only the shared factor. rho and eps are not given in the paper: our choice, to be reported."""

    def __init__(self, sam, rho=0.9, eps=1e-8):
        self.rho, self.eps, self.layers = rho, eps, []
        for part, enc in (('vision_encoder', True), ('mask_decoder', False)):
            for m in getattr(sam, part).modules():
                if isinstance(m, M.LoRA):
                    self.layers.append(dict(m=m, enc=enc, A0=m.A.detach().clone(), B0=m.B.detach().clone(),
                                            drift=torch.zeros_like(m.B if enc else m.A)))

    def __call__(self):
        total = 0.0
        for L in self.layers:
            m, A0, B0 = L['m'], L['A0'], L['B0']
            local, local0 = (m.B, B0) if L['enc'] else (m.A, A0)
            L['drift'] = self.rho * L['drift'] + (1 - self.rho) * (local.detach() - local0)
            if L['enc']:
                shared, own = (m.A - A0).T @ A0, B0 @ L['drift'].T
            else:
                shared, own = (m.B - B0) @ B0.T, A0.T @ L['drift']
            norms = torch.linalg.vector_norm(shared) * torch.linalg.vector_norm(own) + self.eps  # safe at zero
            total = total + ((shared * own).sum() / norms) ** 2
        return total


def pool_sums(sums):
    """One validation score from per-site (Dice sum, count) arrays per class, as if all sites' pairs were pooled."""
    dsum, cnt = sum(s[0] for s in sums), sum(s[1] for s in sums)
    seen = cnt > 0
    return dict(dice_pairs=float(dsum.sum() / cnt.sum()), dice_macro=float((dsum[seen] / cnt[seen]).mean()),
                per_class={int(c): round(float(dsum[c] / cnt[c]), 4) for c in np.flatnonzero(seen)},
                per_site=[round(float(s[0].sum() / max(s[1].sum(), 1)), 4) for s in sums])


def annotation_weights(label_sets, samples, ncls, power=1.0):
    """Loss weight per class id (0..ncls) that makes federated training with partial labels an unbiased estimate of
    training with every label: class c's loss is scaled by 1 / pi_c, pi_c = share of the training data (labelled
    slices) whose site annotates c. Sum over sites k of p_k * sum_{c in L_k} w_c * grad E_k[l_c] = sum_c grad E[l_c] when
    a class's expected gradient is the same at every site that annotates it (the assumption to state in the paper).
    Normalised so the mean weight over annotated (class, data) pairs is 1; classes annotated nowhere get 0.
    power (federated.reweight_power, gamma): w_c = (pi_bar / pi_c) ** gamma; 1 is the full reweighting, 0 none."""
    total = sum(samples.values())
    pi = np.zeros(ncls + 1)
    for site, labels in label_sets.items():
        pi[sorted(labels)] += samples.get(site, 0) / total
    w = np.where(pi > 0, 1 / np.maximum(pi, 1e-12), 0.0) * pi.sum() / (pi > 0).sum()
    if power != 1:
        w = np.where(pi > 0, w ** power, 0.0)
    return torch.tensor(w, dtype=torch.float32)


def _cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


class AggregationAgent:
    """Server-side agent (federated.agent): each round it observes how well sites' updates agree and decides each
    class's loss weight for the next round. Why: the 1/pi_c weights (annotation_weights) assume that sites annotating a
    class push it the same way; in the real federation they did not, and reweighting cost Dice. Observation: for a class
    annotated at >= 2 sites, the mean pairwise cosine of those sites' class-token updates; for every class, also the
    mean pairwise cosine of all sites' updates to the shared tensors (A). Memory: an exponential moving average per
    class (rate beta). Action: w_c = 1 + gate_c * (w_c^full - 1), gate_c = clip(agreement_c, 0, 1), where classes
    annotated at one site use A. It starts at gate 0 (no reweighting) and earns reweighting where sites agree."""

    def __init__(self, full_w, label_sets, sites, beta=0.9, state=None):
        self.full_w, self.beta, self.sites = full_w.clone(), float(beta), list(sites)
        self.by_class = {c: [i for i, s in enumerate(self.sites) if c in label_sets[s]] for c in range(1, len(full_w))}
        st = state or {}
        self.agree = st.get('agree', torch.zeros(len(full_w)))
        self.shared = st.get('shared', 0.0)

    def observe(self, old, states, tokens='class_tokens'):
        """Update the memory from one round: old = global state before the round, states = the sites' states after it."""
        names = [n for n in old if n != tokens and n != 'presence_head.query']
        deltas = [torch.cat([(s[n] - old[n]).float().flatten() for n in names]) for s in states]
        pairs = [(i, j) for i in range(len(deltas)) for j in range(i + 1, len(deltas))]
        a = sum(_cos(deltas[i], deltas[j]) for i, j in pairs) / max(len(pairs), 1)
        self.shared = self.beta * self.shared + (1 - self.beta) * a
        for c, k in self.by_class.items():
            if len(k) >= 2 and tokens in old:
                d = [(states[i][tokens][c] - old[tokens][c]).float() for i in k]
                p = [(x, y) for x in range(len(d)) for y in range(x + 1, len(d))]
                obs = sum(_cos(d[x], d[y]) for x, y in p) / len(p)
            else:
                obs = a
            self.agree[c] = self.beta * self.agree[c] + (1 - self.beta) * obs
        return self

    def gates(self):
        return self.agree.clamp(0, 1)

    def weights(self):
        w = 1 + self.gates() * (self.full_w - 1)
        w[self.full_w == 0] = 0  # classes annotated nowhere stay unweighted
        return w.float()

    def state(self):
        return dict(agree=self.agree.clone(), shared=self.shared)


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
        self.sor = None  # IAT's regulariser for the current site's round (federated.sor > 0)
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
        (the teacher's) per step, and no per-class teacher models.
        With model.presence it is positive-only: the classes the teacher finds with presence probability above
        federated.distill_conf (0.9) give their presence (and coarse mask, model.locate), and up to distill_max of them
        their soft mask; an unannotated
        class is never taught as absent (its absence is unknown here), and an unsure teacher teaches nothing. Distilling
        the teacher's absent and uncertain side as well held presence at 0.5 for every class (15 Nov pilots)."""
        f = self.cfg['federated']
        if getattr(self.sam, 'presence', False):
            return self.distill_present(image, emb, unannotated)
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

    def distill_present(self, image, emb, unannotated):
        """distill_loss with model.presence (see there)."""
        f = self.cfg['federated']
        cls = torch.tensor(unannotated, device=self.dev)
        with torch.no_grad(), self.amp():
            temb = M.embed(self.teacher, image[None].to(self.dev))
            tlog, tcoarse = M.presence(self.teacher, temb, coarse=True)
            tp = tlog.float().sigmoid()[cls - 1]
        sure = tp > float(f.get('distill_conf', 0.9))
        if not sure.any():
            return None
        with self.amp():  # presence (and coarse mask) of every class the teacher is sure of; masks of up to distill_max
            slog, scoarse = M.presence(self.sam, emb, coarse=True)
            kd = F.binary_cross_entropy_with_logits(slog.float()[cls[sure] - 1], tp[sure])
            if scoarse is not None:
                kd = kd + 10 * F.binary_cross_entropy_with_logits(scoarse.float()[cls[sure] - 1],
                                                                  tcoarse.float()[cls[sure] - 1].sigmoid())
        pick = cls[sure][torch.randperm(int(sure.sum()), device=self.dev)[:f.get('distill_max', 4)]]
        nan = torch.full((len(pick), 4), float('nan'), device=self.dev)
        with torch.no_grad(), self.amp():
            prob = M.decode(self.teacher, temb, nan, pick).float().sigmoid()
        ok = (prob > 0.5).sum((1, 2)) >= f.get('distill_min_px', 16)
        if not ok.any():
            return kd
        with self.amp():
            student = M.decode(self.sam, emb, nan[ok], pick[ok])
        return kd + seg_loss(student.float(), prob[ok], 1.0, 1.0)[0]

    def optimizer(self):
        """AdamW over every trainable parameter; train.head_lr_mult scales the learning rate of the presence head, which
        starts from random weights (the LoRA factors start at the pretrained model)."""
        t = self.cfg['train']
        mult, groups = float(t.get('head_lr_mult', 1)), self.params
        if mult != 1:  # one group otherwise, so optimiser states saved before this option still load
            head = {id(p) for n, p in self.sam.named_parameters() if n.startswith('presence_head.')}
            groups = [g for g in ({'params': [p for p in self.params if id(p) not in head]},
                                  {'params': [p for p in self.params if id(p) in head], 'lr': t['lr'] * mult}) if g['params']]
        return torch.optim.AdamW(groups, lr=t['lr'], weight_decay=t['weight_decay'])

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
            presence = getattr(self.sam, 'presence', False)
            with self.amp():
                emb = M.embed(self.sam, s['image'][None].to(self.dev))
                logits = M.decode(self.sam, emb, s['boxes'].to(self.dev), s['classes'].to(self.dev))
                plog, coarse = M.presence(self.sam, emb, coarse=True) if presence else (None, None)
            logits = M.to_original(logits, s['hw'], s['orig'])
            w = self.class_w[s['classes']].to(self.dev) if self.class_w is not None else None
            if presence:
                cw = None if self.class_w is None else self.class_w.to(self.dev)
                loss, ce, dice, pres = presence_seg_loss(
                    logits, plog, s['masks'].to(self.dev), s['presence'].to(self.dev), t['lambda_ce'], t['lambda_dice'],
                    t.get('lambda_presence', 1.0), w, cw)
                if coarse is not None:
                    loc = locate_loss(coarse, s['coarse'].to(self.dev), s['presence'].to(self.dev), cw)
                    loss = loss + t.get('lambda_locate', 1.0) * loc
            else:
                loss, ce, dice = seg_loss(logits, s['masks'].to(self.dev), t['lambda_ce'], t['lambda_dice'], w)
            if distill and unannotated:
                kd = self.distill_loss(s['image'], emb, unannotated)
                if kd is not None:
                    loss = loss + distill * kd
            if prox is not None:  # FedProx: + mu/2 * ||w - w_global||^2
                loss = loss + prox[0] / 2 * sum(((p - g) ** 2).sum() for p, g in zip(self.params, prox[1]))
            if self.sor is not None:  # IAT: computed in fp32, outside autocast
                loss = loss + float(self.cfg['federated']['sor']) * self.sor()  # float(): YAML reads 1e-4 as a string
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
                           hours=round(self.hours, 3), **({'presence_bce': pres.item()} if presence else {}),
                           **({'locate': float(loc)} if presence and coarse is not None else {}))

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
        as progress when it beats the last reference point by min_delta, so slow gains still add up.
        train.keep=last: best.pt is the latest validated model instead, and no early stopping (a fixed budget to
        max_steps): automatic mode's presence head kept improving long after box-prompted Dice stopped (pilots).
        self.saved: whether this validation wrote best.pt."""
        t = self.cfg['train']
        score, last = val[t['select_metric']], t.get('keep') == 'last'
        self.saved = last or score > self.best
        self.best = max(self.best, score)
        if self.saved:
            torch.save(M.trainable_state(self.sam), self.out / 'best.pt')
        if score > self.ref + t['min_delta']:
            self.ref, self.bad = score, 0
        elif not last:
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
    patterns (fnmatch: 'rib_*'; '*' = everything; '@group' = a list under the file's `groups:`; '!pattern' removes
    matches). With `sites:` in the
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
        drop = [p[1:] for p in pats if p.startswith('!')]
        out[s] = {i for i, n in enumerate(names) if i and any(fnmatch.fnmatchcase(n, p) for p in pats if p[0] != '!')
                  and not any(fnmatch.fnmatchcase(n, p) for p in drop)}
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
        tr.class_w = annotation_weights(label_sets, weights, tr.ncls, float(f.get('reweight_power', 1.0)))
    agent = None
    if label_sets and f.get('agent'):
        agent = AggregationAgent(annotation_weights(label_sets, weights, tr.ncls), label_sets, sites,
                                 f.get('agent_beta', 0.9), (s or {}).get('agent'))
        tr.class_w = agent.weights()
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
            tr.sor = (SOR(tr.sam, float(f.get('sor_rho', 0.9)), float(f.get('sor_eps', 1e-8)))
                      if float(f.get('sor') or 0) else None)  # anchors: this site's model at the start of its round
            tr.train_steps(streams[c], f['local_steps'], tr.optimizer(), prox, todo, distill if teach else 0.0)
            if tr.paused:
                return False
            states.append(M.trainable_state(tr.sam))
            mine[c] = {n: states[-1][n] for n in own}
        old, g = g, fedavg(states, [weights[c] for c in sites])
        for n in ('class_tokens', 'presence_head.query') if label_aware else ():  # per-class rows (model.presence_queries)
            if n in g:
                g[n] = label_aware_rows([x[n] for x in states], old[n], label_sets, sites, [weights[c] for c in sites])
        if agent is not None:  # observe this round, decide next round's class weights
            tr.class_w = agent.observe(old, states).weights()
            gate = agent.gates()[1:]
            tr.write(round=rnd, step=tr.step, agent_shared=round(agent.shared, 4), agent_gate_mean=round(float(gate.mean()), 4),
                     agent_gate_min=round(float(gate.min()), 4), agent_gate_max=round(float(gate.max()), 4))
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
            tr.select(val, round=rnd, comm_mb_round=round(2 * payload * len(sites) / 1e6, 2), **extra)
            if own and tr.saved:  # the site models go with best.pt (train.keep=last: the latest)
                for c in sites:
                    torch.save({n: mine[c].get(n, x) for n, x in g.items()}, tr.out / 'sites' / site_file(c))
        tr.save_state(state, round=rnd, local=mine, agent=agent.state() if agent is not None else None)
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
    if cfg['model'].get('locate'):
        cfg['prompt']['locate'] = True  # training samples then carry coarse-mask targets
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
