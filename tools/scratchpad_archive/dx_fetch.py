"""One pass: status of the three decomposition kernels; for each finished one not fetched yet, download its tables and
logs (no label maps) into results/phase2_dx/<run>/. Prints one line per kernel and ALL_DONE when every kernel has
finished. Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python dx_fetch.py"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

PLAN = {0: 'ishtiaqueahmed354', 1: 'asirintisarsami', 2: 'tanvirmdmh'}
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731  same flags as dx_push.py
ARMS = arg('--arms', 'fedclasp,fedavg,central').split(',')
PREFIX = arg('--prefix', 'fedmed-dx')
PLAN = {int(s): u for s, u in (p.split('=') for p in arg('--plan', '').split(',') if p)} or PLAN  # --plan: only these seeds
OUT = Path(arg('--out', 'results/phase2_dx'))
tmp = Path(__file__).resolve().parent / 'dx_out'
toks = K.accounts()
done = 0
for seed, user in PLAN.items():
    kernel = f'{PREFIX}-s{seed}'
    st = K.status(toks[user], user, kernel)
    runs = [f'SA_{a}_s{seed}' for a in ARMS]
    have = all((OUT / e / 'metrics_volume.csv').exists() for e in runs)
    if st in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED') and not have:
        d = tmp / kernel
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        subprocess.run(['kaggle', 'kernels', 'output', f'{user}/{kernel}', '-p', str(d), '-o', '-q', '--file-pattern',
                        r'(summary\.json|metrics_volume\.csv|metrics_pairs\.csv|results\.csv|\.log)$'],
                       env={**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'PYTHONUTF8': '1'}, check=False,
                       capture_output=True, timeout=1800)
        for e in runs:
            src = next(d.rglob(f'dx/{e}'), None)
            if src is not None:
                (OUT / e).mkdir(parents=True, exist_ok=True)
                for f in src.iterdir():
                    if f.is_file():
                        shutil.copy(f, OUT / e / f.name)
            log = next(d.rglob(f'dx_{e}.log'), None)
            if log is not None:
                (OUT / e).mkdir(parents=True, exist_ok=True)
                shutil.copy(log, OUT / e / 'dx.log')
        have = all((OUT / e / 'metrics_volume.csv').exists() for e in runs)
    done += st not in ('RUNNING', 'QUEUED', 'NEW', 'UNKNOWN')
    print(f'{user} {kernel} {st} fetched={have}', flush=True)
if done == len(PLAN):
    print('ALL_DONE', flush=True)
