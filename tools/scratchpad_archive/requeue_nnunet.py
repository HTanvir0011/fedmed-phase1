"""Requeue the failed nnU-Net run (status active, errors 0) in scheduler.json, after a timestamped backup.
Run from the repo dir only while the scheduler is stopped."""
import json
import shutil
import time
from pathlib import Path

p = Path('results/phase1/scheduler.json')
bak = p.with_name(f'scheduler.json.bak-{time.strftime("%Y%m%d-%H%M")}')
shutil.copy(p, bak)
st = json.loads(p.read_text(encoding='utf-8'))
x = st['exps']['nnUNet']
print('before:', x['status'], 'errors', x['errors'], 'account', x['account'], 'kernel', x['kernel'])
x['status'], x['errors'] = 'active', 0
tmp = p.with_suffix('.json.tmp')
tmp.write_text(json.dumps(st, indent=1), encoding='utf-8')
tmp.replace(p)
print('after:', json.loads(p.read_text(encoding='utf-8'))['exps']['nnUNet']['status'], '| backup', bak.name)
