"""phase2_confusion.py collect run here, on label maps downloaded one kernel at a time (only the files matching a pattern)
and deleted right after, for kernels Kaggle will not attach as inputs (cut at the 12-h limit). Tokens only via env var.
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python conf_local.py user=kernel=regex ..."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402
import phase2_confusion as C  # noqa: E402

toks = K.accounts()
BASE = Path(__file__).resolve().parent / 'conf_dl'  # one folder per kernel, so several of these can run at once
for item in sys.argv[1:]:
    user, kernel, pattern = item.split('=', 2)
    DL = BASE / kernel
    shutil.rmtree(DL, ignore_errors=True)
    (DL / kernel).mkdir(parents=True)
    r = subprocess.run(['kaggle', 'kernels', 'output', f'{user}/{kernel}', '-p', str(DL / kernel), '-o', '-q',
                        '--file-pattern', pattern], env={**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'PYTHONUTF8': '1'},
                       capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
    n = len(list(DL.rglob('*.nii.gz')))
    print(kernel, 'downloaded', n, 'label maps', r.stderr.strip()[-200:], flush=True)
    if n:
        C.collect(SimpleNamespace(prepared='data/prepared', inputs=DL, out='results/phase2_conf'))
    shutil.rmtree(DL, ignore_errors=True)
