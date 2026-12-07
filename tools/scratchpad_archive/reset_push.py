"""After the weekly quota reset, push each prepared kernel once its account has enough GPU-h (polls every 10 min):
pred3d with Phase 1 nnU-Net boxes (dx_push.py) on accounts outside the S-B hosts, and revision plan A (S-B test scans
left out, sb_push.py --job rest) and C (gradient alignment, --job grad) on three S-B hosts the scheduler leaves alone.
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python reset_push.py"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

HERE = Path(__file__).resolve().parent
P3D = ['--prefix', 'fedmed-p3d', '--modes', 'pred3d', '--boxes', 'results/phase1/nnUNet/run/preds']


def p3d(arms, seed, user):
    return user, 8, [str(HERE / 'dx_push.py'), '--arms', arms, '--only', str(seed), '--plan', f'{seed}={user}', *P3D,
                     '--dataset', f'fedmed-p3d-s{seed}-ckpt']


def sb(user, name, job, runs, hours=25):
    return user, hours, [str(HERE / 'sb_push.py'), '--user', user, '--name', name, '--job', job, *runs]


R = lambda arms, seeds: [f'SB_{a}_s{s}' for a, s in zip(arms, seeds)]  # noqa: E731
JOBS = [p3d('central', 0, 'asirintisarsami'), p3d('fedclasp,fedavg,central', 1, 'tanvirmdmh'),
        p3d('fedclasp,fedavg,central', 2, 'asirintisarsami'),
        sb('redoyahmmed', 'fedmed-sbrest-1', 'rest', R(['fedavg', 'fedclasp'] * 2, [0, 0, 1, 1])),
        sb('mdfuadurrahmansojib', 'fedmed-sbrest-2', 'rest', R(['fedavg', 'fedclasp', 'fedclasp_norw', 'fedclasp_norw'], [2, 2, 0, 1])),
        sb('rafidasharminlubna', 'fedmed-sbrest-3', 'rest', R(['fedclasp_norw', 'local', 'local', 'local'], [2, 0, 1, 2])),
        sb('redoyahmmed', 'fedmed-sbrest-4', 'rest', R(['central'] * 3 + ['menu'], [0, 1, 2, 0]), 16),
        sb('mdfuadurrahmansojib', 'fedmed-sbrest-5', 'rest', R(['menu', 'menu', 'condist', 'condist'], [1, 2, 0, 1]), 16),
        sb('rafidasharminlubna', 'fedmed-sbrest-6', 'rest', R(['condist', 'fedsa', 'fedsa', 'fedsa'], [2, 0, 1, 2]), 16),
        sb('redoyahmmed', 'fedmed-sbrest-7', 'rest', R(['iat'] * 3, [0, 1, 2]), 8),
        sb('mdfuadurrahmansojib', 'fedmed-grad', 'grad',  # GPU 0 the S-A runs, GPU 1 the S-B runs
           [f'S{c}_{a}_s{s}' for a in ('fedavg', 'fedclasp') for s in range(3) for c in 'AB'], 8)]
for attempt in range(36):  # a network outage at start (27 Nov 20:50) must not end the job: retry for 3 h
    try:
        toks = K.accounts()
        break
    except (SystemExit, subprocess.TimeoutExpired):
        print(time.strftime('%m-%d_%H:%M'), 'tokens do not authenticate (network?), retrying', flush=True)
        time.sleep(300)
else:
    sys.exit('tokens never authenticated')
todo = list(JOBS)
while todo:
    for job in list(todo):
        user, need, cmd = job
        left = K.kaggle_hours_left(toks[user]) or 0.0
        if left >= need:  # the later kernels of an account need less: they queue behind the first, on the same quota
            r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, encoding='utf-8', errors='replace',
                               timeout=3600)
            print(r.stdout.strip(), r.stderr.strip()[-300:], flush=True)
            todo.remove(job)
        print(time.strftime('%m-%d_%H:%M'), user, Path(cmd[0]).stem, cmd[-1], f'{left:.1f} h',
              'pushed' if job not in todo else 'waits', flush=True)
    if todo:
        time.sleep(600)
print('ALL_PUSHED', flush=True)
