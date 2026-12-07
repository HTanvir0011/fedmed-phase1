"""Read-only: every account's live Kaggle GPU quota left this week, its current session and that session's state.
Prints usernames, hours and states only. Usage (from the repo, FEDMED_ACCOUNTS_FILE set): python status_now.py"""
import sys
import time

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

st = K.load_state()
total = 0.0
for user, token in K.accounts().items():
    run = (st['accounts'].get(user) or {}).get('running')
    left = K.kaggle_hours_left(token)
    total += left or 0.0
    state = K.status(token, user, run['kernel']) if run else '-'
    since = time.strftime('%H:%M', time.localtime(run['pushed'])) if run else ''
    print(f"{user:24s} {'%.1f' % left if left is not None else '?':>5s} h | {run['kernel'] if run else 'idle':11s} "
          f"{state:9s} {since:5s} {', '.join(run['exps']) if run else ''}", flush=True)
print(f'total left this week: {total:.1f} h')
