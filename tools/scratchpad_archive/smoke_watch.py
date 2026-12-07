"""Poll a running Kaggle notebook's log (kaggle kernels logs -f, 60 s at a time) every 4 min; print the lines that matter
(round timings, nnU-Net epoch lines, errors) and stop once each 3D run has 3 rounds, or the kernel is no longer running.
Tokens only via env var. Usage (repo dir): python smoke_watch.py <user> <kernel>"""
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

user, kernel = sys.argv[1:3]
tok = K.accounts()[user]
seen = set()
for _ in range(60):
    try:
        out = subprocess.run(['kaggle', '-W', 'kernels', 'logs', '-f', f'{user}/{kernel}'], capture_output=True, text=True,
                             encoding='utf-8', errors='replace', timeout=90,
                             env={**os.environ, 'KAGGLE_API_TOKEN': tok, 'PYTHONUTF8': '1'}).stdout
    except subprocess.TimeoutExpired as ex:
        out = ex.stdout.decode('utf-8', 'replace') if isinstance(ex.stdout, bytes) else (ex.stdout or '')
    lines = []
    for line in out.splitlines():
        try:
            lines += json.loads(line.rstrip(',')).get('data', '').splitlines()
        except (ValueError, AttributeError):
            pass
    keep = [l for l in lines if re.search(r'round \d+:|train steps|Traceback|Error|error:|assembled|\] GPU|waits|killed', l)]
    new = [l for l in keep if l not in seen]
    seen.update(new)
    for l in new:
        print(time.strftime('%H:%M'), l[:240], flush=True)
    rounds = {e: sum(1 for l in seen if f'[{e}]' in l and 'round ' in l) for e in ('SA3D_fedavg_s0', 'SA3D_condist_s0')}
    st = K.status(tok, user, kernel)
    if min(rounds.values()) >= 4 or st not in ('RUNNING', 'QUEUED'):
        print('STOP', st, rounds, flush=True)
        break
    time.sleep(240)
