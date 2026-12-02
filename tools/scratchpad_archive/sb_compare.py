"""Compare the S-B package index files (splits.json, subjects.csv, classes.json) of hosts with a reference host, byte for
byte. Read-only on Kaggle; downloads only those small files into scratchpad/sb_compare/. Tokens only via env var.
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python sb_compare.py <reference host> <host,host,...>"""
import filecmp
import os
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

ref, hosts = sys.argv[1], sys.argv[2].split(',')
out = Path(__file__).resolve().parent / 'sb_compare'
toks = K.accounts()


def fetch(user, kernel):
    d = out / user / kernel
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(['kaggle', 'kernels', 'output', f'{user}/{kernel}', '-p', str(d), '-o', '-q',
                    '--file-pattern', r'(splits\.json|subjects\.csv|classes\.json)$'],
                   env={**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'PYTHONUTF8': '1'}, check=True,
                   capture_output=True, timeout=900)
    return {p.name: p for p in d.rglob('*') if p.name in ('splits.json', 'subjects.csv', 'classes.json')}  # not the log


bad = 0
for k in K.SB_KERNELS:
    r = fetch(ref, k)
    for u in hosts:
        h = fetch(u, k)
        same = len(r) == 3 and sorted(r) == sorted(h) and all(filecmp.cmp(r[n], h[n], shallow=False) for n in r)
        bad += not same
        print(f'{k:17s} {u:22s} {"identical" if same else "DIFFERENT"} ({", ".join(sorted(h)) or "no files"})', flush=True)
print('all identical' if not bad else f'{bad} differ')
