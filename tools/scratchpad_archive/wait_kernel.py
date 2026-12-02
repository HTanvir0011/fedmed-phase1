"""Wait until a Kaggle kernel finishes, then print its log lines (progress bars and notebook noise dropped).
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python wait_kernel.py <account> <kernel slug> [max minutes] [last N lines]"""
import json
import os
import re
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

user, slug = sys.argv[1:3]
minutes, last = int(sys.argv[3]) if len(sys.argv) > 3 else 120, int(sys.argv[4]) if len(sys.argv) > 4 else 40
token, t0, s = K.accounts()[user], time.time(), 'UNKNOWN'
while time.time() - t0 < minutes * 60:
    s = K.status(token, user, slug)
    if s not in ('QUEUED', 'RUNNING', 'NEW', 'UNKNOWN'):
        break
    time.sleep(60)
print(f'{user}/{slug}: {s} after {(time.time() - t0) / 60:.0f} min', flush=True)
out = subprocess.run(['kaggle', '-W', 'kernels', 'logs', f'{user}/{slug}'], capture_output=True, text=True, encoding='utf-8',
                     errors='replace', env={**os.environ, 'KAGGLE_API_TOKEN': token, 'PYTHONUTF8': '1'}, timeout=300).stdout
text = []
for line in out.splitlines():
    try:
        text += json.loads(line.rstrip(',')).get('data', '').splitlines()
    except ValueError:
        text.append(line)
drop = re.compile(r'Warning|warn|NbConvert|re\.sub|%\||it/s|^\s*$|━')
print('\n'.join([x[-200:] for x in text if not drop.search(x)][-last:]))
