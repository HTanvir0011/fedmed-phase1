"""Measure training / inference speed and peak GPU memory for the configured model on synthetic slices (no data needed).

    python benchmark.py --prompts 16 --steps 20
    python benchmark.py --set model.lora=attn model.grad_checkpointing=false
Use it to size train.max_steps and prompt.max_prompts for your GPU before a long run.
"""
import argparse
import json
import time

import numpy as np
import torch

from fedmed_lora import data
from fedmed_lora import model as M
from fedmed_lora.utils import amp_dtype, env_info, load_config
from train import seg_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', nargs='+', default=['configs/default.yaml'])
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    ap.add_argument('--prompts', type=int, default=16, help='box prompts per slice')
    ap.add_argument('--steps', type=int, default=20)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    dev = torch.device('cuda')
    sam, hits = M.build_model(cfg['model'])
    sam.to(dev)
    dtype = amp_dtype(cfg['train']['amp'])
    rng = np.random.default_rng(0)
    hu = rng.normal(40, 30, (320, 320))
    lab = np.zeros((320, 320), np.uint8)
    for c in range(1, a.prompts + 1):  # a grid of square "structures"
        y, x = 20 + (c - 1) // 6 * 50, 20 + (c - 1) % 6 * 50
        lab[y:y + 30, x:x + 30] = c
    s = data.make_sample(hu, lab, (1.5, 1.5), cfg['data'], dict(cfg['prompt'], max_prompts=a.prompts), rng, train=False)
    params = [p for p in sam.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    img, boxes = s['image'][None].to(dev), s['boxes'].to(dev)
    sam.train()
    for i in range(a.steps):
        if i == 3:  # skip warm-up
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast('cuda', dtype=dtype):
            logits = M.to_original(M.decode(sam, M.embed(sam, img), boxes), s['hw'], s['orig'])
        loss = seg_loss(logits, s['masks'].to(dev), 1.0, 1.0)[0]
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    train_s = (time.time() - t0) / (a.steps - 3)
    sam.eval()
    with torch.autocast('cuda', dtype=dtype):
        M.predict(sam, s['image'].to(dev), boxes, s['hw'], s['orig'])
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(5):
            M.predict(sam, s['image'].to(dev), boxes, s['hw'], s['orig'])
        torch.cuda.synchronize()
    res = dict(lora=cfg['model']['lora'], rank=cfg['model']['rank'], adapted_modules=len(hits),
               trainable_params=M.param_counts(sam)[1], prompts=a.prompts, amp=str(dtype),
               grad_checkpointing=cfg['model']['grad_checkpointing'], train_s_per_step=round(train_s, 3),
               infer_s_per_slice=round((time.time() - t1) / 5, 3),
               peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), env=env_info())
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
