"""Push the kernels Kaggle refused on 28 Nov ('Maximum batch GPU session count of 2 reached': an account runs at most two
batch GPU kernels, a third is refused, not queued) once the account's other kernels have finished (checked twice, a flaky
status reads UNKNOWN) and it has the GPU hours the kernel needs: no overlap, so the shared weekly quota cannot run out
mid-run. fedmed-sbrest-7 moved from redoyahmmed (both its kernels QUEUED 6 h+ on 28 Nov) to rafidasharminlubna, where
sb_push.py creates its checkpoint dataset. A push counts only when Kaggle then knows the kernel. Polls every 10 min; drops
a job with INSUFFICIENT_QUOTA when its account is free but short of hours. Tokens only via env var.
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python slot_push.py [--dry]"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

HERE = Path(__file__).resolve().parent
DONE = ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'UNKNOWN')  # UNKNOWN: no such kernel (or Kaggle did not answer)
# (account, kernel, the account's other batch GPU kernels, GPU-h it needs, sb_push.py arguments). Hours: the S-B main
# evaluations took 3.7-4.2 h per run for 160 scans (eval.log), so ~4.3 h for 179; two runs on one GPU + merge ~9 h.
JOBS = [('rafidasharminlubna', 'fedmed-sbrest-7', ['fedmed-sbrest-3', 'fedmed-sbrest-6'], 9.5,
         ['--job', 'rest', 'SB_iat_s0', 'SB_iat_s1', 'SB_iat_s2']),
        ('mdfuadurrahmansojib', 'fedmed-grad', ['fedmed-sbrest-2', 'fedmed-sbrest-5'], 8.0,
         ['--job', 'grad', *[f'S{c}_{a}_s{s}' for a in ('fedavg', 'fedclasp') for s in range(3) for c in 'AB']])]


def active(tok, user, others):
    return [k for k in others if K.status(tok, user, k) not in DONE]


def log(*a):
    print(time.strftime('%m-%d_%H:%M'), *a, flush=True)


if __name__ == '__main__':
    for attempt in range(36):  # a network outage at start must not end the job: retry for 3 h
        try:
            toks = K.accounts()
            break
        except (SystemExit, subprocess.TimeoutExpired):
            time.sleep(300)
    else:
        sys.exit('tokens never authenticated')
    todo, outcome = list(JOBS), {}
    while todo:
        for job in list(todo):
            user, kernel, others, need, args = job
            tok = toks[user]
            if K.status(tok, user, kernel) != 'UNKNOWN':  # already pushed (e.g. by an earlier run of this script)
                todo.remove(job)
                outcome[kernel] = 'already on Kaggle'
                log(user, kernel, 'already on Kaggle')
                continue
            busy = active(tok, user, others)
            if not busy:
                time.sleep(30)
                busy = active(tok, user, others)
            if busy:
                log(user, kernel, f'waits ({", ".join(busy)} active)')
                continue
            left = K.kaggle_hours_left(tok)
            if left is None:
                log(user, kernel, 'free, quota API did not answer: asks again')
                continue
            if left < need:
                todo.remove(job)
                outcome[kernel] = f'INSUFFICIENT_QUOTA {left:.1f} h < {need} h'
                log(user, kernel, outcome[kernel])
                continue
            log(user, kernel, f'free, {left:.1f} h left (needs {need} h): pushing')
            if '--dry' in sys.argv:
                continue
            r = subprocess.run([sys.executable, str(HERE / 'sb_push.py'), '--user', user, '--name', kernel, *args],
                               capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
            print(r.stdout.strip()[-400:], r.stderr.strip()[-300:], flush=True)
            time.sleep(60)
            st = K.status(tok, user, kernel)
            log(user, kernel, 'pushed:', st)
            if st != 'UNKNOWN' or 'successfully pushed' in r.stdout:  # never push a running kernel a second version
                todo.remove(job)
                outcome[kernel] = f'pushed ({st})'
        if '--dry' in sys.argv:
            break
        if todo:
            time.sleep(600)
    print('FINISHED', outcome, flush=True)
