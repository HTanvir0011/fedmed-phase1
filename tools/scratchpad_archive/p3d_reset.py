"""After the weekly quota reset: push the remaining pred3d evaluations (Phase 1 nnU-Net boxes -> SAM), each once its account
has >= 10 GPU-h left (seed 0 FedCLASP + FedAvg already on rafidasharminlubna). Polls every 10 min; prints one line per check.
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python p3d_reset.py"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

PUSH = str(Path(__file__).resolve().parent / 'dx_push.py')
COMMON = ['--prefix', 'fedmed-p3d', '--modes', 'pred3d', '--boxes', 'results/phase1/nnUNet/run/preds', '--dataset', 'fedmed-p3d-ckpt']
todo = [('central', 0, 'rashidhasina'), ('fedclasp,fedavg,central', 1, 'tipusultanprince12'),
        ('fedclasp,fedavg,central', 2, 'atikahamed55')]
toks = K.accounts()
while todo:
    for job in list(todo):
        arms, seed, user = job
        left = K.kaggle_hours_left(toks[user]) or 0.0
        if left >= 10:
            r = subprocess.run([sys.executable, PUSH, '--arms', arms, '--only', str(seed), '--plan', f'{seed}={user}', *COMMON],
                               capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
            print(r.stdout.strip(), r.stderr.strip()[-300:], flush=True)
            todo.remove(job)
        print(time.strftime('%m-%d_%H:%M'), user, f's{seed} {arms}', f'{left:.1f} h', 'pushed' if job not in todo else 'waits',
              flush=True)
    if todo:
        time.sleep(600)
print('ALL_PUSHED', flush=True)
