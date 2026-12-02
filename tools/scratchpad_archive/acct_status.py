"""Live status of every Kaggle account: GPU hours left (Kaggle's quota API; a running session's time already counts),
the scheduler's session and the side kernels pushed by sb_push.py. Tokens only via env var, never printed.
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python acct_status.py"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

SIDE = {'asirintisarsami': ['fedmed-b3f-s1']}
st, toks, now = K.load_state(), K.accounts(), time.time()


def one(u):
    tok, run = toks[u], st['accounts'].get(u, {}).get('running')
    sched = (f"{run['kernel']} {'+'.join(run['exps'])} {K.status(tok, u, run['kernel'])}, pushed {(now - run['pushed']) / 3600:.1f} h ago"
             f" (limit {run['hours']:.1f} h)") if run else ''
    side = ', '.join(f'{k} {K.status(tok, u, k)}' for k in SIDE.get(u, []))
    return u, K.kaggle_hours_left(tok), sched, side


with ThreadPoolExecutor(3) as ex:  # 8 at once got '?' / UNKNOWN for most accounts on 29 Nov (API refusals)
    rows = list(ex.map(one, toks))
for u, left, sched, side in rows:
    print(f"{u:22s} {'   ?' if left is None else f'{left:5.1f}'} h | scheduler: {sched or '-'} | side: {side or '-'}", flush=True)
