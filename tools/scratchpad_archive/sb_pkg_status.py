"""Status (and the last progress lines) of the S-B package kernels on the hosting accounts. Read-only.
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python sb_pkg_status.py [--wait MINUTES]"""
import json
import os
import re
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

HOSTS = (sys.argv[sys.argv.index('--hosts') + 1].split(',') if '--hosts' in sys.argv else
         ['redoyahmmed', 'mdfuadurrahmansojib', 'rafidasharminlubna', 'tipusultanprince12'])
JOBS = [(u, k) for u in HOSTS for k in ('fedmed-sb-kits23', 'fedmed-sb-amos', 'fedmed-sb-ped-0', 'fedmed-sb-ped-1')]
wait = float(sys.argv[sys.argv.index('--wait') + 1]) if '--wait' in sys.argv else 0
t0 = time.time()
while True:
    try:
        toks = K.accounts()
    except SystemExit:  # a login hiccup: try again
        time.sleep(120)
        continue
    st = {(u, k): K.status(toks[u], u, k) for u, k in JOBS}
    if not wait or time.time() - t0 > wait * 60 or all(s not in ('QUEUED', 'RUNNING', 'NEW', 'UNKNOWN') for s in st.values()):
        break
    time.sleep(300)
for (u, k), s in st.items():
    line = ''
    if s not in ('RUNNING', 'QUEUED'):
        out = subprocess.run(['kaggle', '-W', 'kernels', 'logs', f'{u}/{k}'], capture_output=True, text=True, encoding='utf-8',
                             errors='replace', env={**os.environ, 'KAGGLE_API_TOKEN': toks[u], 'PYTHONUTF8': '1'},
                             timeout=300).stdout
        text = []
        for row in out.splitlines():
            try:
                text += json.loads(row.strip().lstrip('[,').rstrip(',]')).get('data', '').splitlines()
            except ValueError:
                pass
        keep = [t.strip() for t in text if re.search(r"^\d+/\d+|GB$|failed|FAILED|Error|differ|train'|Traceback", t.strip())]
        line = ' || '.join(keep[-3:])[-300:]
    print(f'{u:22s} {k:17s} {s:9s} {line}', flush=True)
