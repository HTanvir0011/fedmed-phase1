"""Wait until the S-B conversion kernels (KiTS23 and the five Pediatric-CT-SEG parts) have all finished, polling every
5 min (at most 10 h), then print each one's state. Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python wait_sb.py"""
import sys
import time

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

JOBS = [('parveztohin', 'fedmed-sb-kits23')] + [(u, f'fedmed-sb-ped-{k}') for k, u in enumerate(
    ['shadmanshahriarmahi', 'sabikunnaharshorna', 'jahidhashan10', 'atikahamed55', 'rashidhasina'])]
t0, done = time.time(), {}
while time.time() - t0 < 10 * 3600 and len(done) < len(JOBS):
    try:
        toks = K.accounts()
    except SystemExit:  # a login hiccup: ask again next round
        time.sleep(300)
        continue
    for u, k in JOBS:
        if (u, k) not in done:
            s = K.status(toks[u], u, k)
            if s not in ('QUEUED', 'RUNNING', 'NEW', 'UNKNOWN'):
                done[(u, k)] = (s, time.strftime('%H:%M'))
    if len(done) < len(JOBS):
        time.sleep(300)
for u, k in JOBS:
    print(f'{u}/{k}: {done.get((u, k), ("still running", ""))}', flush=True)
