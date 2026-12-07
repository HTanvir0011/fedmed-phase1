"""One pass over the revision's evaluation kernels (rv_push.py): status of each; for a finished one not fetched yet,
download its tables, CSVs and logs (no label maps) into <out>/<kernel>/. Prints one line per kernel and ALL_DONE once
every kernel has finished. Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set):
    python tools/scratchpad_archive/rv_fetch.py --out results/revision user=kernel ..."""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

args = sys.argv[1:]
out = Path(args[args.index('--out') + 1]) if '--out' in args else Path('results/revision')
items = [x for x in args if '=' in x]
toks = K.accounts()
finished = 0
for item in items:
    user, kernel = item.split('=')
    st = K.status(toks[user], user, kernel)
    d = out / kernel
    if st in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED') and not (d / '.fetched').exists():
        d.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(['kaggle', 'kernels', 'output', f'{user}/{kernel}', '-p', str(d), '-o', '-q', '--file-pattern',
                            r'\.(csv|json|log|txt)$'], env={**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'PYTHONUTF8': '1'},
                           capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=1800)
        if r.returncode == 0:
            (d / '.fetched').write_text(st, encoding='utf-8')
    finished += st not in ('RUNNING', 'QUEUED', 'NEW', 'UNKNOWN')
    print(f'{user} {kernel} {st} fetched={(d / ".fetched").exists()}', flush=True)
if finished == len(items):
    print('ALL_DONE', flush=True)
