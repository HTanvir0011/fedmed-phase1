"""For each given account: status of its most recently run fedmed-* kernels (only those; other kernels are not printed),
to see whether a queued GPU session sits next to another of our kernels that is still running.
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python queue_check.py user1 user2 ..."""
import csv
import io
import os
import subprocess
import sys

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

toks = K.accounts()
for user in sys.argv[1:]:
    env = {**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'PYTHONUTF8': '1'}
    out = subprocess.run(['kaggle', 'kernels', 'list', '--mine', '--sort-by', 'dateRun', '--page-size', '15', '--csv'],
                         env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300).stdout
    rows = list(csv.DictReader(io.StringIO(out[out.find('ref,'):])))
    mine = [r for r in rows if '/fedmed-' in r.get('ref', '')][:6]
    for r in mine:
        slug = r['ref'].split('/')[-1]
        print(user, slug, K.status(toks[user], user, slug), r.get('lastRunTime', ''), flush=True)
