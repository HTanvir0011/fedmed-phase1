"""Status and last progress lines of the S-B conversion kernels (read-only). Usage (repo dir): python sb_progress.py"""
import json
import os
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

JOBS = [('parveztohin', 'fedmed-sb-kits23')] + [(u, f'fedmed-sb-ped-{k}') for k, u in enumerate(
    ['shadmanshahriarmahi', 'sabikunnaharshorna', 'jahidhashan10', 'atikahamed55', 'rashidhasina'])]
toks = K.accounts()
for u, k in JOBS:
    s = K.status(toks[u], u, k)
    out = subprocess.run(['kaggle', '-W', 'kernels', 'logs', f'{u}/{k}'], capture_output=True, text=True, encoding='utf-8',
                         errors='replace', env={**os.environ, 'KAGGLE_API_TOKEN': toks[u], 'PYTHONUTF8': '1'},
                         timeout=300).stdout
    text = []
    for line in out.splitlines():
        try:
            text += json.loads(line.strip().lstrip('[,').rstrip(',]')).get('data', '').splitlines()
        except ValueError:
            pass
    prog = [t.strip() for t in text if re.search(r'^\d+/\d+|GB$|cases|patients|Error|error|Traceback|retry', t.strip())]
    print(f'{k:18s} {u:22s} {s:9s} | ' + ' || '.join(prog[-3:])[-260:], flush=True)
