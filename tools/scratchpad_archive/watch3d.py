"""Waits (up to 20 h) for the next 3D run the scheduler logs as done or failed, or for one of the side kernels given as
user/kernel to end; prints what happened. Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set):
python watch3d.py tanvirmdmh/fedmed-b3c-s0"""
import re
import sys
import time

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

LOG = 'results/phase1/scheduler.log'
lines = lambda: open(LOG, encoding='utf-8', errors='replace').read().splitlines()  # noqa: E731
END = re.compile(r'SA3D_\w+_s\d (done|failed)$')
assert END.search('11-30 03:57 jahidhashan10 fedmed-s015 COMPLETE SA3D_condist_s0 done') and not END.search('x SA3D_fedavg_s1 active')

side, toks, n = [a.split('/') for a in sys.argv[1:]], K.accounts(), len(lines())
for i in range(240):
    hits = [x for x in lines()[n:] if END.search(x)]
    sts = [(u, k, K.status(toks[u], u, k)) for u, k in side] if i % 2 == 0 else []
    ended = [x for x in sts if x[2] in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED')]
    stuck = [x for x in sts if x[2] == 'QUEUED'] if i == 12 else []  # still queued an hour after the watch began
    if hits or ended or stuck:
        print(*hits, *ended, *stuck, sep='\n')
        break
    time.sleep(300)
print(time.strftime('%m-%d %H:%M'))
