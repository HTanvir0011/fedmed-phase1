"""One pass over sb_push.py kernels (user:kernel:job ...): download each finished one's tables and logs once
(rest -> results/phase2_sbrest/<run>/, grad -> results/phase2_grad/). With --build, when every rest kernel is in: write
results/phase2_sbfull/<run>/ = the main evaluation's scans + the rest (checked: disjoint, together the whole test split)
for phase2_sb_stats.py --results results/phase2_sbfull (the disjoint-label runs, *_p2_*, go to results/phase2_sbfull_p2
for sb_p2_arms.py --full, so the main tables' families stay as they are). Prints one line per kernel copy, ALL_DONE when all have finished.
A kernel listed under several accounts (a copy pushed elsewhere while one sat in Kaggle's queue): the first to end counts.
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python sb_fetch.py [--build] user:kernel:job ..."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

TMP = Path(__file__).resolve().parent / 'sb_out'
REST, GRAD, FULL = Path('results/phase2_sbrest'), Path('results/phase2_grad'), Path('results/phase2_sbfull')
END = ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED')


def pick(cs):
    """cs: (user, job, status) of one kernel's copies -> the copy to fetch, or None while pending: a COMPLETE copy at once,
    a failed one only when no other copy is still pending (UNKNOWN: no such kernel, or Kaggle did not answer)."""
    ends = sorted((c for c in cs if c[2] in END), key=lambda c: c[2] != 'COMPLETE')
    return ends[0] if ends and (ends[0][2] == 'COMPLETE' or len(ends) == len(cs)) else None


assert pick([('a', 'rest', 'QUEUED'), ('b', 'rest', 'COMPLETE')])[0] == 'b'
assert pick([('a', 'rest', 'ERROR'), ('b', 'rest', 'RUNNING')]) is None
assert pick([('a', 'rest', 'ERROR'), ('b', 'rest', 'COMPLETE')])[0] == 'b'
assert pick([('a', 'rest', 'ERROR')])[0] == 'a' and pick([('a', 'rest', 'UNKNOWN')]) is None
toks = K.accounts()
copies = {}  # kernel -> its copies: one pushed to a second account while it sat in Kaggle's queue, whichever ends first
for u, k, j in (a.split(':') for a in sys.argv[1:] if not a.startswith('--')):
    copies.setdefault(k, []).append((u, j, K.status(toks[u], u, k)))
finished = 0
for kernel, cs in copies.items():
    use, flag = pick(cs), TMP / kernel / 'fetched'
    if use and not flag.exists():
        user, job, st = use
        d = TMP / kernel
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        subprocess.run(['kaggle', 'kernels', 'output', f'{user}/{kernel}', '-p', str(d), '-o', '-q', '--file-pattern',
                        r'(summary\.json|metrics_volume\.csv|metrics_pairs\.csv|results\.csv|grad_.*\.csv|\.log)$'],
                       env={**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'PYTHONUTF8': '1'}, capture_output=True,
                       timeout=1800, check=False)
        for log in d.rglob('log_*.log'):
            run = log.stem[4:]
            dst = REST / run if job == 'rest' else GRAD / 'logs'
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(log, dst / ('eval.log' if job == 'rest' else log.name))
            src = next(d.rglob(f'out/{run}'), None) if job == 'rest' else None
            for f in (src.iterdir() if src else []):
                if f.is_file():
                    shutil.copy(f, dst / f.name)
        for f in d.rglob('grad_*.csv'):
            GRAD.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, GRAD / f.name)
        flag.write_text(f'{user} {st}')
    finished += use is not None
    for u, _, s in cs:
        print(f'{u} {kernel} {s} fetched={flag.exists()}', flush=True)
if '--build' in sys.argv and finished == len(copies):
    for rest in sorted(p.parent for p in REST.glob('*/metrics_volume.csv')):
        e, main = rest.name, Path('results/phase1') / rest.name
        a, b = (pd.read_csv(p / 'metrics_volume.csv') for p in (main / 'eval', rest))
        assert not set(a.subject) & set(b.subject), f'{e}: the rest overlaps the main evaluation'
        out = (FULL.with_name(FULL.name + '_p2') if '_p2_' in e else FULL) / e
        for sub in ('eval', 'run'):
            (out / sub).mkdir(parents=True, exist_ok=True)
        pd.concat([a, b]).to_csv(out / 'eval' / 'metrics_volume.csv', index=False)
        shutil.copy(main / 'eval' / 'summary.json', out / 'eval' / 'summary.json')
        for f in ('run/config.json', 'run/summary.json', 'status.json'):
            if (main / f).exists():
                shutil.copy(main / f, out / f)
        n = pd.concat([a, b]).groupby('site').subject.nunique().to_dict()
        print(f'{e}: {a.subject.nunique()} + {b.subject.nunique()} scans {n}', flush=True)
if finished == len(copies):
    print('ALL_DONE', flush=True)
